#!/usr/bin/env python3
"""Step 5 - download data-role postings from Workday career sites (extra source).

Workday career sites (https://<tenant>.<dc>.myworkdayjobs.com/<site>) load their job list from a
public JSON endpoint, the same one the page itself calls:

  POST /wday/cxs/<tenant>/<site>/jobs      {"appliedFacets":{}, "limit":20, "offset":N, "searchText":Q}
  GET  /wday/cxs/<tenant>/<site><externalPath>      full posting, including the description

Unlike Greenhouse/Lever/Ashby, the list has no description and a large employer has thousands of
postings, so we do NOT download whole boards. For each site we
  1. ask for the first page with no search text (gives the site's total number of postings);
  2. run a few data-role searches (SEARCHES) and page through the results while a page still
     contains a title that passes the same inclusive title filter as the other sources
     (ats_common.DATA_ROLE_RE), up to --max-offset results per search;
  3. download the full posting for every matching title (at most --max-details per site).
Consequence: Workday rows are a keyword-search sample of data-role postings, not a census of each
board. Keep `ats == "workday"` as a variable and report results with and without it.

Output
  data/raw_workday/<snapshot>/<tenant>__<site>.json.gz   site info, search hits, full postings
  data/raw_workday/<snapshot>/manifest.csv               one row per site

Politeness: Workday rate-limits by client address across ALL career sites, and the limit is not
published. On 2026-12-09 about an hour of testing at ~1 request/s (sometimes from 2-3 parallel
clients) ended with every request answered HTTP 429 for more than six minutes. So this script uses
ONE sequential client for everything, waits --rate seconds between requests (default 4), retries a
429 a few times with growing pauses, and STOPS the whole run after --max-throttled consecutive 429
responses instead of pushing on. Re-run later to resume. Sites are fetched in list order, so use
--limit to take the first N sites of data/companies/workday_sites.csv. Resumable: sites already in the manifest with status ok/empty/not_found
are skipped.

Usage
  python3 code/05_fetch_workday.py --limit 5
  python3 code/05_fetch_workday.py
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import threading
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from ats_common import DEFAULT_DATA_DIR, USER_AGENT, is_data_role, utc_now_iso, write_gz_bytes

SEARCHES = ["data scientist", "machine learning", "data analyst", "analytics"]
PAGE = 20  # Workday rejects larger pages
MANIFEST_COLS = ["tenant", "dc", "site", "status", "total_postings", "n_hits", "n_data_titles",
                 "n_details", "n_requests", "error", "fetched_at"]
DONE = {"ok", "empty", "not_found"}


class Throttled(Exception):
    """Too many consecutive HTTP 429 responses: stop the run rather than keep asking."""


class Client:
    """Sequential JSON client for one tenant host, with a minimum delay between requests."""

    def __init__(self, rate: float, max_throttled: int = 12):
        self.rate, self.last, self.n = rate, 0.0, 0
        self.max_throttled, self.throttled_run = max_throttled, 0

    def call(self, url: str, body: dict | None = None, tries: int = 4):
        err = None
        for attempt in range(1, tries + 1):
            wait = self.rate - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last, self.n = time.time(), self.n + 1
            headers = {"User-Agent": USER_AGENT, "Accept": "application/json", "Accept-Encoding": "gzip"}
            data = None
            if body is not None:
                data = json.dumps(body).encode()
                headers["Content-Type"] = "application/json"
            try:
                with urlopen(Request(url, data=data, headers=headers), timeout=45) as r:
                    raw = r.read()
                    if r.headers.get("Content-Encoding", "").lower() == "gzip":
                        raw = gzip.decompress(raw)
                    self.throttled_run = 0
                    return r.status, json.loads(raw), None
            except HTTPError as e:
                if e.code == 429:
                    self.throttled_run += 1
                    if self.throttled_run >= self.max_throttled:
                        raise Throttled(f"{self.throttled_run} consecutive HTTP 429 responses")
                else:
                    self.throttled_run = 0
                if e.code in (429, 500, 502, 503, 504) and attempt < tries:
                    time.sleep(10 * attempt)
                    continue
                return e.code, None, f"HTTP {e.code}"
            except (URLError, OSError, ValueError) as e:
                err = f"{type(e).__name__}: {e}"[:200]
                if attempt < tries:
                    time.sleep(3 * attempt)
        return None, None, err


def fetch_site(cl: Client, tenant: str, dc: str, site: str, max_offset: int, max_details: int) -> tuple[dict, dict]:
    base = f"https://{tenant}.{dc}.myworkdayjobs.com/wday/cxs/{tenant}/{site}"
    row = {"tenant": tenant, "dc": dc, "site": site, "n_requests": 0}
    n0 = cl.n
    out = {"tenant": tenant, "dc": dc, "site": site, "fetched_at": utc_now_iso(), "hits": [], "details": []}

    def finish(status, error=""):
        row.update(status=status, error=error or "", n_requests=cl.n - n0, fetched_at=out["fetched_at"],
                   total_postings=out.get("total_postings", ""), n_hits=len(out["hits"]),
                   n_data_titles=sum(1 for h in out["hits"] if h["is_data_title"]), n_details=len(out["details"]))
        return row, out

    status, js, err = cl.call(base + "/jobs", {"appliedFacets": {}, "limit": PAGE, "offset": 0, "searchText": ""})
    if status in (404, 422, 400, 403, 401, 406, 410):
        return finish("not_found", err)
    if js is None:
        return finish("error", err)
    out["total_postings"] = js.get("total", 0)
    if not out["total_postings"]:
        return finish("empty")

    seen: dict[str, dict] = {}

    def take(postings, query):
        any_data = False
        for p in postings or []:
            path = p.get("externalPath")
            if not path:
                continue
            ok = is_data_role(p.get("title"))
            any_data |= ok
            if path not in seen:
                seen[path] = {**p, "query": query, "is_data_title": ok}
        return any_data

    take(js.get("jobPostings"), "")
    for q in SEARCHES:
        offset = 0
        while offset < max_offset:
            status, js, err = cl.call(base + "/jobs", {"appliedFacets": {}, "limit": PAGE, "offset": offset, "searchText": q})
            if js is None:
                break
            posts = js.get("jobPostings") or []
            if not take(posts, q) or len(posts) < PAGE:
                break  # results are relevance-ranked: stop at the first page with no data-role title
            offset += PAGE
    out["hits"] = list(seen.values())

    wanted = [h for h in out["hits"] if h["is_data_title"]][:max_details]
    failed, last_err = [], ""
    for attempt in (1, 2):  # second pass retries postings whose first request failed
        todo, failed = (wanted if attempt == 1 else failed), []
        if attempt == 2 and todo:
            time.sleep(10)
        for h in todo:
            status, js, err = cl.call(base + quote(h["externalPath"], safe="/%"))
            if js and js.get("jobPostingInfo"):
                out["details"].append({"externalPath": h["externalPath"], "jobPostingInfo": js["jobPostingInfo"],
                                       "hiringOrganization": js.get("hiringOrganization")})
            else:
                failed.append(h)
                last_err = err or f"HTTP {status} without jobPostingInfo"
    return finish("ok", f"{len(failed)} detail requests failed ({last_err})" if failed else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--sites", type=Path, help="default: <data-dir>/companies/workday_sites.csv")
    ap.add_argument("--snapshot", default=date.today().isoformat())
    ap.add_argument("--limit", type=int, help="fetch at most N sites (testing)")
    ap.add_argument("--rate", type=float, default=4.0, help="seconds between requests")
    ap.add_argument("--max-throttled", type=int, default=12, help="stop after N consecutive HTTP 429")
    ap.add_argument("--max-offset", type=int, default=100, help="max results paged per search")
    ap.add_argument("--max-details", type=int, default=40, help="max full postings per site")
    args = ap.parse_args()

    sites_path = args.sites or args.data_dir / "companies" / "workday_sites.csv"
    sites = list(csv.DictReader(open(sites_path, encoding="utf-8")))
    out_dir = args.data_dir / "raw_workday" / args.snapshot
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "manifest.csv"
    done = set()
    if man_path.exists():
        for r in csv.DictReader(open(man_path, encoding="utf-8")):
            if r["status"] in DONE:
                done.add((r["tenant"], r["dc"], r["site"]))
    todo = [s for s in sites if (s["tenant"], s["dc"], s["site"]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    by_dc = defaultdict(list)
    by_dc["all"] = todo  # one sequential client for everything
    print(f"Workday snapshot {args.snapshot}: {len(todo):,} sites to fetch, one request every {args.rate:g}s "
          f"({len(done):,} already done)", flush=True)

    lock = threading.Lock()
    new_file = not man_path.exists()
    mf = open(man_path, "a", newline="", encoding="utf-8")
    mw = csv.DictWriter(mf, fieldnames=MANIFEST_COLS)
    if new_file:
        mw.writeheader()
    counts = defaultdict(int)
    t0 = time.time()

    def work(item):
        _, group = item
        cl = Client(args.rate, args.max_throttled)
        for s in group:
            tenant, dc = s["tenant"], s["dc"]
            try:
                row, out = fetch_site(cl, tenant, dc, s["site"], args.max_offset, args.max_details)
            except Throttled as e:
                print(f"\nSTOPPED: Workday is rate-limiting this computer ({e}). Nothing was saved for "
                      f"{tenant}/{s['site']}. Wait a few hours, then re-run the same command to resume.", flush=True)
                return
            except Exception as e:  # any other problem: record it and go on
                row, out = {"tenant": tenant, "dc": dc, "site": s["site"], "status": "error",
                            "error": f"{type(e).__name__}: {e}"[:200], "fetched_at": utc_now_iso()}, None
            if out is not None and row["status"] == "ok":
                write_gz_bytes(out_dir / f"{tenant}__{s['site']}.json.gz",
                               json.dumps(out, ensure_ascii=False).encode("utf-8"))
            with lock:
                mw.writerow({c: row.get(c, "") for c in MANIFEST_COLS})
                mf.flush()
                counts[row["status"]] += 1
                counts["_details"] += int(row.get("n_details") or 0)
                n = sum(v for k, v in counts.items() if not k.startswith("_"))
                if n % 50 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(f"  {n:,}/{len(todo):,} sites  " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())
                          if not k.startswith("_")) + f"  postings={counts['_details']:,}  "
                          f"ETA {el / n * (len(todo) - n) / 60:.0f} min", flush=True)

    try:
        for item in by_dc.items():
            work(item)
    except KeyboardInterrupt:
        print("Interrupted - re-run the same command to resume.")
    finally:
        mf.close()
    print("Done. " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())), flush=True)


if __name__ == "__main__":
    main()
