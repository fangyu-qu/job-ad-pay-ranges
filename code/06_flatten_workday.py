#!/usr/bin/env python3
"""Step 6 - flatten a Workday snapshot into the same columns as data_postings.csv.gz.

Reads   data/raw_workday/<snapshot>/<tenant>__<site>.json.gz   (from 05_fetch_workday.py)
Writes  data/processed/<snapshot>/workday_data_postings.csv.gz  one row per data-role posting
        data/processed/<snapshot>/workday_boards.csv            one row per career site

The columns are those of data_postings.csv.gz, so the two files can be stacked with
pandas.concat. Differences to keep in mind:
  * ats = "workday", slug = "<tenant>/<site>", job_id = the requisition id (e.g. JR2015085).
  * Workday has no structured pay fields: has_struct_pay is always FALSE and pay must be
    extracted from description_text / salary_snippets.
  * published_at is Workday's startDate (the day the posting went live).
  * One requisition is often posted on several sites of the same tenant; duplicates within a
    tenant are dropped here (first site wins). Only data-role titles were downloaded at all.

Usage
  python3 code/06_flatten_workday.py [--snapshot 2026-12-09]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import sys
from collections import Counter
from pathlib import Path

from ats_common import DEFAULT_DATA_DIR, MONEY_RE, html_to_text, is_data_role, read_gz_json, salary_snippets

_spec = importlib.util.spec_from_file_location("flatten3", Path(__file__).with_name("03_flatten_snapshot.py"))
_f3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_f3)
DATA_POSTING_COLS, clean, tf, join_unique = _f3.DATA_POSTING_COLS, _f3.clean, _f3.tf, _f3.join_unique
BOARD_COLS = ["snapshot", "ats", "slug", "company_name", "total_postings_on_site", "n_search_hits",
              "n_data_postings", "n_data_money_in_text"]


def descriptor(x) -> str:
    return (x or {}).get("descriptor", "") if isinstance(x, dict) else (x or "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--snapshot", default=None, help="default: the latest folder in data/raw_workday")
    args = ap.parse_args()
    root = args.data_dir / "raw_workday"
    snaps = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []
    snap = args.snapshot or (snaps[-1] if snaps else None)
    if not snap or not (root / snap).is_dir():
        sys.exit(f"No Workday snapshot under {root}")
    files = sorted((root / snap).glob("*.json.gz"))
    out_dir = args.data_dir / "processed" / snap
    out_dir.mkdir(parents=True, exist_ok=True)

    seen, boards, tot = set(), [], Counter()
    with gzip.open(out_dir / "workday_data_postings.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DATA_POSTING_COLS, extrasaction="ignore")
        w.writeheader()
        for path in files:
            d = read_gz_json(path)
            tenant, site = d["tenant"], d["site"]
            slug = f"{tenant}/{site}"
            hits = {h["externalPath"]: h for h in d.get("hits", [])}
            b, company = Counter(), ""
            for det in d.get("details", []):
                info = det["jobPostingInfo"]
                title = info.get("title") or ""
                if not is_data_role(title):
                    continue
                job_id = info.get("jobReqId") or info.get("id") or det["externalPath"]
                if (tenant, job_id) in seen:
                    tot["dup_across_sites"] += 1
                    continue
                seen.add((tenant, job_id))
                text = clean(html_to_text(info.get("jobDescription") or ""))
                extra = [x.get("descriptor") for x in info.get("additionalLocations") or [] if isinstance(x, dict)] \
                    if isinstance(info.get("additionalLocations"), list) and info["additionalLocations"] \
                    and isinstance(info["additionalLocations"][0], dict) else (info.get("additionalLocations") or [])
                loc = info.get("location") or hits.get(det["externalPath"], {}).get("locationsText") or ""
                remote = info.get("remoteType") or ""
                company = company or (det.get("hiringOrganization") or {}).get("name") or ""
                money = bool(MONEY_RE.search(text))
                w.writerow({
                    "snapshot": snap, "ats": "workday", "slug": slug, "job_id": job_id, "title": title,
                    "is_data_role": "TRUE", "company_name": (det.get("hiringOrganization") or {}).get("name") or tenant,
                    "location_raw": loc, "locations_all": join_unique([loc, *extra]),
                    "country_raw": descriptor(info.get("country")), "region_raw": "", "city_raw": "",
                    "workplace_type": remote, "is_remote": tf("remote" in remote.lower()) if remote else "",
                    "employment_type": info.get("timeType") or "", "published_at": info.get("startDate") or "",
                    "url": info.get("externalUrl") or "", "apply_url": info.get("externalUrl") or "",
                    "has_struct_pay": "FALSE", "n_pay_ranges": 0, "pay_struct_summary": "",
                    "has_money_in_text": tf(money), "description_chars": len(text),
                    "pay_text": "", "salary_snippets": salary_snippets(text), "description_text": text,
                })
                b["n_data_postings"] += 1
                b["n_data_money_in_text"] += money
            boards.append({"snapshot": snap, "ats": "workday", "slug": slug, "company_name": company or tenant,
                           "total_postings_on_site": d.get("total_postings", ""), "n_search_hits": len(hits),
                           "n_data_postings": b["n_data_postings"], "n_data_money_in_text": b["n_data_money_in_text"]})
            tot.update(b)
    with open(out_dir / "workday_boards.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BOARD_COLS)
        w.writeheader()
        w.writerows(boards)
    n = tot["n_data_postings"]
    print(f"Workday snapshot {snap}: {len(files):,} sites, {n:,} data-role postings on "
          f"{sum(1 for x in boards if x['n_data_postings']):,} sites, "
          f"{tot['n_data_money_in_text'] / n:.0%} with money in text" if n else "no postings",
          f"| {tot['dup_across_sites']:,} duplicates across sites dropped")
    print(f"Wrote workday_data_postings.csv.gz and workday_boards.csv to {out_dir}")


if __name__ == "__main__":
    main()
