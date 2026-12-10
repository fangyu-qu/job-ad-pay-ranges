#!/usr/bin/env python3
"""Step 3 - flatten one raw snapshot into analysis-ready tables (no cleaning decisions yet).

Reads   data/raw/<snapshot>/<ats>/<slug>.json.gz
Writes  data/processed/<snapshot>/
  postings.csv.gz       one row per posting, all roles, light columns (no description text)
  data_postings.csv.gz  postings whose title passes the inclusive data-role filter, plus
                        description_text, pay_text and salary_snippets
  target_postings.csv.gz  the same columns for every title in the four target groups (data,
                        computer science, quantitative finance, consulting / business analysis;
                        ats_common.role_family). A superset of data_postings; 04_build_jobs.py
                        starts from this file
  pay_ranges.csv.gz     one row per STRUCTURED pay range / tier / component from the ATS
  boards.csv            one row per company board with posting and structured-pay counts

Field names are harmonised across the three ATS but values stay raw (titles, locations, pay
labels, intervals...): cleaning them is part of the analysis. Money in pay_ranges is in currency
units (Greenhouse cents are divided by 100). Booleans are TRUE/FALSE so pandas and R both read
them as logicals.

  description_text  the posting body as written (HTML converted to text, line breaks kept)
  pay_text          text from the ATS's own pay module: Greenhouse range labels and blurbs,
                    Lever salaryDescription, Ashby tier summaries
  salary_snippets   lines of description_text and pay_text that mention pay, each with a short
                    label line before it (" || "-joined); company-scale and benefit amounts are
                    skipped. A compact input for regex/LLM extraction - not a parsed salary

Usage
  python3 code/03_flatten_snapshot.py                       # latest snapshot in data/raw
  python3 code/03_flatten_snapshot.py --snapshot 2026-11-08
"""
from __future__ import annotations

import argparse
import csv
import gzip
import html
import sys
from collections import Counter
from pathlib import Path

from ats_common import (ATS_LIST, DEFAULT_DATA_DIR, MONEY_RE, html_to_text, is_data_role,
                        is_target_role, ms_to_iso, read_gz_json, salary_snippets)

POSTING_COLS = [
    "snapshot", "ats", "slug", "job_id", "title", "is_data_role", "company_name",
    "location_raw", "locations_all", "country_raw", "region_raw", "city_raw",
    "workplace_type", "is_remote", "department", "team", "employment_type",
    "published_at", "updated_at", "url", "apply_url",
    "has_struct_pay", "n_pay_ranges", "pay_struct_summary", "has_money_in_text",
    "description_chars", "gh_internal_job_id", "gh_requisition_id",
    "ashby_display_comp", "ashby_is_listed",
]
DATA_POSTING_COLS = POSTING_COLS + ["pay_text", "salary_snippets", "description_text"]
RANGE_COLS = ["snapshot", "ats", "slug", "job_id", "is_data_role", "range_idx", "tier_label",
              "comp_type", "min_value", "max_value", "currency", "interval_raw", "summary", "source"]
BOARD_COLS = ["snapshot", "ats", "slug", "company_name", "n_postings", "n_data_postings",
              "n_struct_pay", "n_data_struct_pay", "n_data_money_in_text"]
BOOL_COLS = ("is_remote", "ashby_display_comp", "ashby_is_listed")


# --------------------------------------------------------------------------- helpers
def join_unique(values, sep: str = " | ") -> str:
    out, seen = [], set()
    for v in values:
        v = "" if v is None else str(v).strip()
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return sep.join(out)


def num(x):
    if x is None or x == "":
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return int(x) if x.is_integer() else round(x, 2)


def tf(x) -> str:
    return "" if x is None else ("TRUE" if x else "FALSE")


def clean(s) -> str:
    return (s or "").replace("\x00", "")


def pay_range(idx, label, comp_type, lo, hi, currency, interval, summary, source) -> dict:
    return {"range_idx": idx, "tier_label": label, "comp_type": comp_type, "min_value": num(lo),
            "max_value": num(hi), "currency": currency, "interval_raw": interval,
            "summary": summary, "source": source}


def pay_summary(ranges: list[dict], max_items: int = 4) -> str:
    parts = []
    for r in ranges[:max_items]:
        lo = "" if r["min_value"] is None else f"{r['min_value']:,}"
        hi = "" if r["max_value"] is None else f"{r['max_value']:,}"
        s = f"{r['currency'] or ''} {lo}-{hi}".strip()
        if r["interval_raw"]:
            s += f" {r['interval_raw']}"
        if r["comp_type"] and r["comp_type"] != "Salary":
            s += f" ({r['comp_type']})"
        parts.append(f"{r['tier_label']}: {s}" if r["tier_label"] else s)
    if len(ranges) > max_items:
        parts.append(f"... +{len(ranges) - max_items} more")
    return " ; ".join(parts)


# --------------------------------------------------------------------------- parsers
# Each parser yields (record, description_text, structured_ranges) per posting.
def parse_greenhouse(data):
    for j in (data or {}).get("jobs") or []:
        pay = j.get("pay_input_ranges") or []
        ranges = [pay_range(i, r.get("title"), None,
                            None if r.get("min_cents") is None else r["min_cents"] / 100,
                            None if r.get("max_cents") is None else r["max_cents"] / 100,
                            r.get("currency_type"), None, None, "greenhouse.pay_input_ranges")
                  for i, r in enumerate(pay)]
        loc = (j.get("location") or {}).get("name")
        rec = {
            "job_id": j.get("id"), "title": j.get("title"), "company_name": j.get("company_name"),
            "location_raw": loc,
            "locations_all": join_unique([loc] + [o.get("name") for o in j.get("offices") or []]),
            "department": join_unique(d.get("name") for d in j.get("departments") or []),
            "published_at": j.get("first_published"), "updated_at": j.get("updated_at"),
            "url": j.get("absolute_url"),
            "gh_internal_job_id": j.get("internal_job_id"),
            "gh_requisition_id": j.get("requisition_id"),
            "pay_text": join_unique([r.get("title") for r in pay] +
                                    [html_to_text(r.get("blurb")) for r in pay], sep="\n"),
        }
        # `content` is HTML-escaped once ("&lt;p&gt;..."): unescape it, then parse the HTML.
        yield rec, html_to_text(html.unescape(j.get("content") or "")), ranges


def parse_lever(data):
    for j in data if isinstance(data, list) else []:
        cats = j.get("categories") or {}
        sr = j.get("salaryRange") or {}
        ranges = [pay_range(0, None, None, sr.get("min"), sr.get("max"), sr.get("currency"),
                            sr.get("interval"), None, "lever.salaryRange")] if sr else []
        lists = "\n\n".join(join_unique([lst.get("text"), html_to_text(lst.get("content"))], sep="\n")
                            for lst in j.get("lists") or [])
        # descriptionPlain does not include the opening paragraph, so add it explicitly.
        text = "\n\n".join(p.strip() for p in [j.get("openingPlain"), j.get("descriptionPlain"),
                                               lists, j.get("additionalPlain")] if p and p.strip())
        rec = {
            "job_id": j.get("id"), "title": j.get("text"),
            "location_raw": cats.get("location"),
            "locations_all": join_unique([cats.get("location")] + list(cats.get("allLocations") or [])),
            "country_raw": j.get("country"), "workplace_type": j.get("workplaceType"),
            "department": cats.get("department"), "team": cats.get("team"),
            "employment_type": cats.get("commitment"),
            "published_at": ms_to_iso(j.get("createdAt")),
            "url": j.get("hostedUrl"), "apply_url": j.get("applyUrl"),
            "pay_text": (j.get("salaryDescriptionPlain") or "").strip(),
        }
        yield rec, text, ranges


def parse_ashby(data):
    for j in (data or {}).get("jobs") or []:
        comp = j.get("compensation") or {}
        tiers = comp.get("compensationTiers") or []
        ranges = []
        # Tiers are the granular version (e.g. "NY/SF" vs "Nationwide"); fall back to the summary.
        components = ([(t.get("title"), c, "ashby.compensationTiers")
                       for t in tiers for c in t.get("components") or []] if tiers else
                      [(None, c, "ashby.summaryComponents") for c in comp.get("summaryComponents") or []])
        for label, c, source in components:
            if c.get("minValue") is None and c.get("maxValue") is None:
                continue  # e.g. "Offers Equity" with no amount
            ranges.append(pay_range(len(ranges), label, c.get("compensationType"), c.get("minValue"),
                                    c.get("maxValue"), c.get("currencyCode"), c.get("interval"),
                                    c.get("summary"), source))
        addr = (j.get("address") or {}).get("postalAddress") or {}
        secondary = [s.get("location") if isinstance(s, dict) else s for s in j.get("secondaryLocations") or []]
        rec = {
            "job_id": j.get("id"), "title": j.get("title"),
            "location_raw": j.get("location"),
            "locations_all": join_unique([j.get("location")] + secondary),
            "country_raw": addr.get("addressCountry"), "region_raw": addr.get("addressRegion"),
            "city_raw": addr.get("addressLocality"),
            "workplace_type": j.get("workplaceType"), "is_remote": j.get("isRemote"),
            "department": j.get("department"), "team": j.get("team"),
            "employment_type": j.get("employmentType"), "published_at": j.get("publishedAt"),
            "url": j.get("jobUrl"), "apply_url": j.get("applyUrl"),
            "ashby_display_comp": j.get("shouldDisplayCompensationOnJobPostings"),
            "ashby_is_listed": j.get("isListed"),
            "pay_text": join_unique([comp.get("compensationTierSummary")] +
                                    [f"{t.get('title')}: {t.get('tierSummary')}" if t.get("title")
                                     else t.get("tierSummary") for t in tiers] +
                                    [t.get("additionalInformation") for t in tiers], sep="\n"),
        }
        text = html_to_text(j.get("descriptionHtml")) or (j.get("descriptionPlain") or "")
        yield rec, text, ranges


PARSERS = {"greenhouse": parse_greenhouse, "lever": parse_lever, "ashby": parse_ashby}


# --------------------------------------------------------------------------- main
def latest_snapshot(raw_root: Path) -> str | None:
    snaps = sorted(p.name for p in raw_root.iterdir() if p.is_dir()) if raw_root.exists() else []
    return snaps[-1] if snaps else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--snapshot", default=None, help="default: the latest folder in data/raw")
    args = ap.parse_args()

    raw_root = args.data_dir / "raw"
    snap = args.snapshot or latest_snapshot(raw_root)
    if not snap or not (raw_root / snap).is_dir():
        sys.exit(f"No snapshot found under {raw_root}")
    snap_dir = raw_root / snap
    files = [(ats, p) for ats in ATS_LIST for p in sorted((snap_dir / ats).glob("*.json.gz"))]
    if not files:
        sys.exit(f"No raw boards in {snap_dir}")
    out_dir = args.data_dir / "processed" / snap
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Flattening {len(files):,} boards from {snap_dir}", flush=True)

    handles = []

    def open_writer(name: str, cols: list[str]) -> csv.DictWriter:
        f = gzip.open(out_dir / name, "wt", encoding="utf-8", newline="")
        handles.append(f)
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        return w

    w_post = open_writer("postings.csv.gz", POSTING_COLS)
    w_data = open_writer("data_postings.csv.gz", DATA_POSTING_COLS)
    w_target = open_writer("target_postings.csv.gz", DATA_POSTING_COLS)
    w_rng = open_writer("pay_ranges.csv.gz", RANGE_COLS)
    boards, totals = [], Counter()
    try:
        for n, (ats, path) in enumerate(files, 1):
            slug = path.name[: -len(".json.gz")]
            try:
                data = read_gz_json(path)
            except (OSError, ValueError) as e:
                print(f"  !! skipping unreadable {ats}/{slug}: {e}", file=sys.stderr)
                totals["unreadable_files"] += 1
                continue
            b, company = Counter(), None
            for rec, text, ranges in PARSERS[ats](data):
                text = clean(text)
                data_role = is_data_role(rec.get("title"))
                money = bool(MONEY_RE.search(text))
                rec.update({
                    "snapshot": snap, "ats": ats, "slug": slug, "job_id": str(rec.get("job_id") or ""),
                    "is_data_role": tf(data_role), "has_struct_pay": tf(bool(ranges)),
                    "n_pay_ranges": len(ranges), "pay_struct_summary": pay_summary(ranges),
                    "has_money_in_text": tf(money), "description_chars": len(text),
                })
                for key in BOOL_COLS:
                    if key in rec:
                        rec[key] = tf(rec[key])
                company = company or rec.get("company_name")
                w_post.writerow(rec)
                for r in ranges:
                    w_rng.writerow({**r, "snapshot": snap, "ats": ats, "slug": slug,
                                    "job_id": rec["job_id"], "is_data_role": rec["is_data_role"]})
                b["n_postings"] += 1
                b["n_struct_pay"] += bool(ranges)
                if data_role or is_target_role(rec.get("title")):
                    pay_text = clean(rec.get("pay_text"))
                    full = {**rec, "pay_text": pay_text, "description_text": text,
                            "salary_snippets": salary_snippets(text, pay_text)}
                    w_target.writerow(full)
                    b["n_target_postings"] += 1
                if data_role:
                    w_data.writerow(full)
                    b["n_data_postings"] += 1
                    b["n_data_struct_pay"] += bool(ranges)
                    b["n_data_money_in_text"] += money
                    b["n_data_any_pay"] += bool(ranges) or money
                b["n_ranges"] += len(ranges)
            boards.append({"snapshot": snap, "ats": ats, "slug": slug, "company_name": company,
                           **{c: b[c] for c in BOARD_COLS[4:]}})
            totals.update(b)
            totals[f"boards_{ats}"] += 1
            if n % 1000 == 0:
                print(f"  {n:,}/{len(files):,} boards", flush=True)
    finally:
        for f in handles:
            f.close()

    with open(out_dir / "boards.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BOARD_COLS)
        w.writeheader()
        w.writerows(boards)

    def pct(a: int, b: int) -> str:
        return f"{a / b:.0%}" if b else "n/a"

    dp = totals["n_data_postings"]
    print(f"\nSnapshot {snap}: {len(boards):,} boards "
          f"({', '.join(f'{a} {totals[f'boards_{a}']:,}' for a in ATS_LIST)}), "
          f"{totals['n_postings']:,} postings, {totals['n_ranges']:,} structured pay rows")
    print(f"Data-role postings: {dp:,} on {sum(1 for x in boards if x['n_data_postings']):,} boards | "
          f"structured pay {pct(totals['n_data_struct_pay'], dp)} | money in text "
          f"{pct(totals['n_data_money_in_text'], dp)} | either {pct(totals['n_data_any_pay'], dp)}")
    if totals["unreadable_files"]:
        print(f"!! {totals['unreadable_files']} unreadable raw files were skipped")
    print(f"Target-role postings (four groups): {totals['n_target_postings']:,}")
    print(f"Wrote postings.csv.gz, data_postings.csv.gz, target_postings.csv.gz, pay_ranges.csv.gz, boards.csv to {out_dir}")


if __name__ == "__main__":
    main()
