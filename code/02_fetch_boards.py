#!/usr/bin/env python3
"""Step 2 - download one snapshot of every candidate job board.

For each (ats, slug) in data/companies/candidates.csv this makes ONE request to that ATS's public
job-board API, which returns all of the company's open postings (with structured pay fields), and
stores the raw response untouched, gzip-compressed:

  data/raw/<snapshot>/<ats>/<slug>.json.gz
  data/raw/<snapshot>/manifest.csv       one row per request: status 200 / 404 / error, job count

Politeness: one worker per ATS host, at most one request per --rate seconds to each host, and
429/5xx responses are retried with backoff.
Resumable: re-running the same command skips boards already saved (or already 404) for that
snapshot and retries only the failures, so it is safe to stop with Ctrl-C.

Usage
  python3 code/02_fetch_boards.py --limit 5                        # quick smoke test
  python3 code/02_fetch_boards.py                                  # full snapshot dated today
  python3 code/02_fetch_boards.py --only-active-from 2026-11-08    # re-snapshot boards live then
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from ats_common import (ATS_LIST, DEFAULT_DATA_DIR, CsvAppender, board_url, http_get, job_count,
                        normalize_slug, utc_now_iso, write_gz_bytes)

MANIFEST_FIELDS = ["ats", "slug", "status", "n_jobs", "bytes", "fetched_at_utc", "error", "url"]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_targets(args) -> list[tuple[str, str]]:
    if args.only_active_from:
        prev = args.data_dir / "raw" / args.only_active_from / "manifest.csv"
        if not prev.exists():
            sys.exit(f"No manifest at {prev}")
        pairs = [(r["ats"], r["slug"]) for r in read_csv(prev)
                 if r["status"] == "200" and not r["error"] and int(r["n_jobs"] or 0) > 0]
    else:
        if not args.companies.exists():
            sys.exit(f"{args.companies} not found - run 01_build_company_list.py first")
        pairs = [(r["ats"], r["slug"]) for r in read_csv(args.companies)]
    wanted = set(args.ats.split(",")) if args.ats else set(ATS_LIST)
    out, seen = [], set()
    for ats, slug in pairs:
        slug = normalize_slug(ats, slug)
        if ats in wanted and slug and (ats, slug) not in seen:
            seen.add((ats, slug))
            out.append((ats, slug))
    return out


def already_done(manifest: Path) -> set[tuple[str, str]]:
    """Boards with a final answer for this snapshot (saved, or the board does not exist)."""
    if not manifest.exists():
        return set()
    return {(r["ats"], r["slug"]) for r in read_csv(manifest)
            if r["status"] == "404" or (r["status"] == "200" and not r["error"])}


def fetch_worker(ats, slugs, snap_dir, rate, manifest, stop, progress_every) -> dict:
    ok = not_found = errors = jobs = 0
    t0 = time.monotonic()
    last = 0.0
    for k, slug in enumerate(slugs, 1):
        if stop.is_set():
            break
        wait = rate - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        last = time.monotonic()

        url = board_url(ats, slug)
        status, body, err = http_get(url)
        n_jobs = ""
        if status == 200 and body is not None:
            try:
                n_jobs = job_count(ats, json.loads(body))
                write_gz_bytes(snap_dir / ats / f"{slug}.json.gz", body)
                ok += 1
                jobs += n_jobs
            except ValueError as e:  # not JSON (e.g. an HTML error page)
                err = f"bad JSON: {e}"[:200]
                errors += 1
        elif status == 404:
            not_found += 1
        else:
            errors += 1
        manifest.write({"ats": ats, "slug": slug, "status": status or "", "n_jobs": n_jobs,
                        "bytes": len(body) if body else 0, "fetched_at_utc": utc_now_iso(),
                        "error": err or "", "url": url})

        if k % progress_every == 0 or k == len(slugs):
            eta_min = (time.monotonic() - t0) / k * (len(slugs) - k) / 60
            print(f"[{ats}] {k:,}/{len(slugs):,}  ok={ok:,} 404={not_found:,} err={errors:,} "
                  f"postings={jobs:,}  ETA {eta_min:.0f} min", flush=True)
    return {"ats": ats, "ok": ok, "not_found": not_found, "errors": errors, "postings": jobs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--companies", type=Path, default=None,
                    help="candidate list (default: <data-dir>/companies/candidates.csv)")
    ap.add_argument("--snapshot", default=date.today().isoformat(),
                    help="snapshot name, normally the date (default: today)")
    ap.add_argument("--ats", default=None, help="comma-separated subset, e.g. greenhouse,ashby")
    ap.add_argument("--limit", type=int, default=None, help="fetch at most N boards per ATS (testing)")
    ap.add_argument("--rate", type=float, default=1.0, help="seconds between requests to one host")
    ap.add_argument("--only-active-from", default=None, metavar="SNAPSHOT",
                    help="only boards that returned >=1 posting in that earlier snapshot")
    ap.add_argument("--progress-every", type=int, default=200)
    args = ap.parse_args()
    if args.companies is None:
        args.companies = args.data_dir / "companies" / "candidates.csv"

    snap_dir = args.data_dir / "raw" / args.snapshot
    manifest_path = snap_dir / "manifest.csv"
    done = already_done(manifest_path)

    queues: dict[str, list[str]] = {}
    for ats, slug in load_targets(args):
        if (ats, slug) in done or (snap_dir / ats / f"{slug}.json.gz").exists():
            continue
        queues.setdefault(ats, []).append(slug)
    if args.limit:
        queues = {ats: slugs[:args.limit] for ats, slugs in queues.items()}
    if not queues:
        print(f"Nothing to fetch for snapshot {args.snapshot} - it is complete "
              f"({len(done):,} boards already done).")
        return

    longest = max(len(s) for s in queues.values())
    print(f"Snapshot {args.snapshot} -> {snap_dir}")
    for ats, slugs in queues.items():
        print(f"  {ats:<10} {len(slugs):>7,} boards to fetch")
    print(f"  ({len(done):,} already done; about {longest * (args.rate + 0.3) / 60:.0f} min "
          f"at {args.rate:g}s/request per host. Ctrl-C is safe; re-run to resume.)\n", flush=True)

    manifest = CsvAppender(manifest_path, MANIFEST_FIELDS)
    stop = threading.Event()
    results = []
    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        futures = [pool.submit(fetch_worker, ats, slugs, snap_dir, args.rate, manifest, stop,
                               args.progress_every) for ats, slugs in queues.items()]
        try:
            while not all(f.done() for f in futures):
                time.sleep(0.5)
        except KeyboardInterrupt:
            stop.set()
            print("\nStopping after the requests in flight... re-run the same command to resume.",
                  flush=True)
        results = [f.result() for f in futures]
    manifest.close()

    print("\nDone." if not stop.is_set() else "\nInterrupted.")
    for r in results:
        print(f"  {r['ats']:<10} saved={r['ok']:,}  not found={r['not_found']:,}  "
              f"errors={r['errors']:,}  postings={r['postings']:,}")
    if any(r["errors"] for r in results):
        print("Re-run the same command to retry the errors.")


if __name__ == "__main__":
    main()
