#!/usr/bin/env python3
"""Step 1 - build the sampling frame: candidate company job boards on Greenhouse, Lever, Ashby.

Sources
  * Wayback Machine CDX index: board-root URLs (e.g. https://jobs.ashbyhq.com/<slug>) archived
    since --from-year. A server-side regex filter keeps only board roots, so one request per
    host returns roughly one row per company.
  * SimplifyJobs GitHub job lists (new-grad / internship READMEs link straight to ATS postings).
  * Optional hand-curated seeds: data/companies/seeds_manual.csv with columns ats,slug.

Output
  data/companies/candidates.csv   one row per (ats, slug) and the sources that listed it
  data/companies/raw/             raw responses, kept so the frame is documented and rebuildable
                                  (they are reused on re-runs unless --refresh is given)

Candidates are not validated here: 02_fetch_boards.py drops slugs whose API call returns 404.

Usage
  python3 code/01_build_company_list.py [--from-year 2025] [--refresh] [--skip-github]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urlencode, urlparse

from ats_common import ATS_LIST, DEFAULT_DATA_DIR, http_get, normalize_slug

CDX_ENDPOINT = "https://web.archive.org/cdx/search/cdx"
CDX_LIMIT = 100_000
WAYBACK_HOSTS = {  # archived host -> ATS (EU-hosted boards use other API hosts and are skipped)
    "job-boards.greenhouse.io": "greenhouse",
    "boards.greenhouse.io": "greenhouse",
    "jobs.lever.co": "lever",
    "jobs.ashbyhq.com": "ashby",
}
GITHUB_LISTS = [
    "https://raw.githubusercontent.com/SimplifyJobs/New-Grad-Positions/dev/README.md",
    "https://raw.githubusercontent.com/SimplifyJobs/Summer2026-Internships/dev/README.md",
    "https://raw.githubusercontent.com/SimplifyJobs/Summer2027-Internships/dev/README.md",
]
LINK_PATTERNS = {
    "greenhouse": re.compile(r"(?<![\w.])(?:job-boards|boards)\.greenhouse\.io/"
                             r"(?:embed/job_board\?for=)?([A-Za-z0-9_-]+)"),
    "lever": re.compile(r"(?<![\w.])jobs\.lever\.co/([A-Za-z0-9_.-]+)"),
    "ashby": re.compile(r"(?<![\w.])jobs\.ashbyhq\.com/([A-Za-z0-9_.%-]+)"),
}
NOT_A_COMPANY = {"embed", "robots.txt", "favicon.ico", "sitemap.xml", "v1", "api"}
# Ashby internal paths such as root.0051f538_3f9c_...: archived in bulk, but not job boards (404).
JUNK_SLUG_RE = re.compile(r"^root(?:\.[0-9a-f_]+)+$", re.I)


def is_company_slug(slug: str | None) -> bool:
    return bool(slug) and slug.lower() not in NOT_A_COMPANY and not JUNK_SLUG_RE.match(slug)


def _fetch_cached(url: str, cache: Path, refresh: bool, timeout: float, accept: str) -> bytes | None:
    if cache.exists() and not refresh:
        return cache.read_bytes()
    status, body, err = http_get(url, timeout=timeout, max_tries=3, accept=accept)
    if status != 200 or body is None:
        print(f"  !! request failed ({status or err}) - re-run later to include this source",
              file=sys.stderr)
        return None
    cache.write_bytes(body)
    return body


def wayback_slugs(host: str, ats: str, from_year: int, raw_dir: Path, refresh: bool) -> set[str]:
    params = {
        "url": f"{host}/*",
        # board roots only: https://<host>/<slug> or https://<host>/<slug>/
        "filter": "original:https?://" + host.replace(".", r"\.") + r"/[^/?]+/?$",
        "collapse": "urlkey",
        "fl": "original",
        "output": "json",
        "from": str(from_year),
        "limit": str(CDX_LIMIT),
    }
    print(f"Wayback CDX: {host} (can take a few minutes)...", flush=True)
    body = _fetch_cached(f"{CDX_ENDPOINT}?{urlencode(params)}",
                         raw_dir / f"wayback_{host}_from{from_year}.json", refresh, 300,
                         "application/json")
    if body is None:
        return set()
    try:
        rows = json.loads(body)
    except ValueError:
        print("  !! response was not JSON", file=sys.stderr)
        return set()
    slugs = set()
    for row in rows[1:]:  # first row is the header ["original"]
        if not row:
            continue
        url = row[0] if "://" in row[0] else "https://" + row[0]
        first = unquote(urlparse(url).path.strip("/").split("/")[0])
        slug = normalize_slug(ats, first)
        if is_company_slug(slug):
            slugs.add(slug)
    print(f"  {len(rows) - 1:,} archived board URLs -> {len(slugs):,} slugs", flush=True)
    if len(rows) - 1 >= CDX_LIMIT:
        print("  !! hit the CDX row limit; raise CDX_LIMIT or use a later --from-year", file=sys.stderr)
    return slugs


def github_slugs(raw_dir: Path, refresh: bool) -> dict[tuple[str, str], set[str]]:
    found: dict[tuple[str, str], set[str]] = defaultdict(set)
    for url in GITHUB_LISTS:
        repo = url.split("githubusercontent.com/")[1].split("/")[1]
        print(f"GitHub list: {repo}", flush=True)
        body = _fetch_cached(url, raw_dir / f"github_{repo}.md", refresh, 60, "text/plain")
        if body is None:
            continue
        text = body.decode("utf-8", errors="ignore")
        here = set()
        for ats, pattern in LINK_PATTERNS.items():
            for match in pattern.findall(text):
                slug = normalize_slug(ats, unquote(match))
                if is_company_slug(slug):
                    here.add((ats, slug))
        for key in here:
            found[key].add(f"github:{repo}")
        print(f"  {len(here):,} slugs", flush=True)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--from-year", type=int, default=2025,
                    help="only boards archived since this year (default: 2025)")
    ap.add_argument("--refresh", action="store_true", help="re-download sources instead of reusing raw/")
    ap.add_argument("--skip-wayback", action="store_true")
    ap.add_argument("--skip-github", action="store_true")
    args = ap.parse_args()

    out_dir = args.data_dir / "companies"
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    if not args.skip_wayback:
        for host, ats in WAYBACK_HOSTS.items():
            for slug in wayback_slugs(host, ats, args.from_year, raw_dir, args.refresh):
                sources[(ats, slug)].add(f"wayback:{host}")
    if not args.skip_github:
        for key, srcs in github_slugs(raw_dir, args.refresh).items():
            sources[key] |= srcs

    seeds = out_dir / "seeds_manual.csv"
    if seeds.exists():
        with open(seeds, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ats = (row.get("ats") or "").strip().lower()
                slug = normalize_slug(ats, row.get("slug")) if ats in ATS_LIST else None
                if slug:
                    sources[(ats, slug)].add("manual")

    if not sources:
        sys.exit("No candidates found - check the connection and try again.")

    out = out_dir / "candidates.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ats", "slug", "sources", "built_on"])
        for ats, slug in sorted(sources):
            w.writerow([ats, slug, ";".join(sorted(sources[(ats, slug)])), date.today().isoformat()])

    print(f"\nWrote {len(sources):,} candidate boards to {out}")
    for ats in ATS_LIST:
        print(f"  {ats:<10} {sum(1 for a, _ in sources if a == ats):>7,}")


if __name__ == "__main__":
    main()
