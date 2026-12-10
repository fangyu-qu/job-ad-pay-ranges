#!/usr/bin/env python3
"""Step 7 - one analysis-ready dataset: jobs + structured pay ranges + title/text features.

Reads   data/processed/<snapshot>/jobs.csv.gz and pay_ranges.csv.gz
Writes  data/analysis/<snapshot>/
  analysis_jobs.csv.gz     one row per job in jobs.csv.gz, with pay columns, features and text
  analysis_jobs_preview.csv  the same without the long text columns (opens in Excel)
  analysis_ranges.csv.gz   one row per cleaned pay range (several per job when pay differs by
                           zone or level); use this for the location-tier question

IMPORTANT - what the pay columns are today
  They come ONLY from the platforms' structured pay fields. Jobs whose pay is written only in
  the description (pay_status == "text_only_not_extracted") have no numbers yet; they are filled
  in when the text extraction is done. Do not read pay_status == "none"/"text_only..." as "no pay".

Pay cleaning (every decision is a column, nothing is deleted from analysis_ranges)
  pay_type      base | total_comp | bonus_equity   (from Ashby's component type and the range label)
  period        year | hour | month | week | day | unknown; hourly x 2080, monthly x 12, weekly x 52,
                daily x 260 give min_annual / max_annual, and annualized = True marks them
  usable        base pay, USD, 20,000 <= min_annual <= max_annual <= 1,500,000
  Per job, the PRIMARY range is the usable range with the highest midpoint (the top pay zone);
  pay_min / pay_max / pay_mid / width_ratio / log_pay_mid describe it. n_usable_ranges and
  lowest_zone_mid describe the rest.

Features (simple regular expressions - a starting point, check them before relying on them)
  level         from the title: intern, junior, mid (no marker), senior, staff, principal, lead,
                manager, director_plus
  yoe_min       smallest "N+ years" found in the description (1-20), else empty
  state, metro  first US state named in the locations; metro in {sf_bay, nyc, seattle, other, none}
  skill_*       1 if the description mentions the skill (dictionary SKILLS below). The dictionary
                was written for data roles first; the last six entries were added for the
                computer-science, quant-finance and consulting groups
  edu_phd, edu_masters

Usage
  python3 code/07_build_analysis_dataset.py [--snapshot 2026-12-09]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ats_common import DEFAULT_DATA_DIR

PERIOD_MULT = {"year": 1, "hour": 2080, "month": 12, "week": 52, "day": 260}
SKILLS = {
    "python": r"\bpython\b", "sql": r"\bsql\b", "r": r"(?<![\w&])R(?:,|\s+(?:and|or|programming)\b|/)|\bRStudio\b|\btidyverse\b",
    "spark": r"\b(?:py)?spark\b|\bdatabricks\b", "pytorch": r"\bpytorch\b|\btorch\b", "tensorflow": r"\btensorflow\b|\bkeras\b|\bjax\b",
    "sklearn": r"scikit[- ]?learn|\bsklearn\b|\bxgboost\b|\blightgbm\b",
    "llm_genai": r"\bllms?\b|large language model|generative ai|\bgen\s?ai\b|\brag\b|prompt engineering|fine[- ]tun",
    "deep_learning": r"deep learning|neural network|\btransformers?\b", "nlp": r"\bnlp\b|natural language processing",
    "computer_vision": r"computer vision|image (?:recognition|segmentation)|\bopencv\b",
    "reinforcement_learning": r"reinforcement learning|\bRL\b",
    "causal_inference": r"causal inference|causal (?:model|analysis|ml)|difference[- ]in[- ]differences|instrumental variable",
    "experimentation": r"a/b test|ab test|experimentation|experimental design|experiment design",
    "statistics": r"\bstatistic(?:s|al)\b|regression|hypothesis test|bayesian",
    "forecasting": r"forecasting|time[- ]series", "recsys": r"recommendation system|recommender|\branking\b",
    "bi_tools": r"\btableau\b|\blooker\b|power\s?bi\b|\bmode\b analytics|\bsuperset\b",
    "dbt_airflow": r"\bdbt\b|\bairflow\b|\bdagster\b", "warehouse": r"\bsnowflake\b|\bbigquery\b|\bredshift\b",
    "cloud": r"\baws\b|\bgcp\b|google cloud|\bazure\b|\bsagemaker\b", "mlops": r"\bmlops\b|\bkubernetes\b|\bdocker\b|\bmlflow\b|model deployment",
    "cpp_java": r"c\+\+|\bjava\b|\bscala\b|\brust\b|\bgolang\b", "excel": r"\bexcel\b|spreadsheet",
    # added with the computer-science, quant-finance and consulting groups
    "javascript": r"\bjavascript\b|\btypescript\b|\breact\b|\bnode\.?js\b",
    "distributed_systems": r"distributed systems?|microservices|\bkafka\b|high[- ]availability|low[- ]latency",
    "security": r"\bsecurity\b|\bvulnerabilit|\bthreat\b|penetration test|\bsoc 2\b",
    "financial_modeling": r"financial model|\bvaluation\b|\bdcf\b|\bgaap\b|\bfp&a\b|budgeting",
    "markets_derivatives": r"derivatives?|options? pricing|fixed income|\bequities\b|stochastic|market making|\balpha\b",
    "presentation": r"powerpoint|slide decks?|\bdecks?\b|google slides",
}
SKILLS = {k: re.compile(v, re.I if k not in ("r", "reinforcement_learning") else 0) for k, v in SKILLS.items()}
SKILLS["reinforcement_learning"] = re.compile(r"(?i:reinforcement learning)|\bRL\b")
LEVELS = [  # first match wins
    ("intern", r"\bintern(?:ship)?\b|\bco-?op\b|working student"),
    ("director_plus", r"\bdirector\b|\bhead of\b|\bvp\b|vice president|\bchief\b"),
    ("manager", r"\bmanager\b|\bmgr\b"),
    ("principal", r"\bprincipal\b|\bdistinguished\b|\bfellow\b"),
    ("staff", r"\bstaff\b"),
    ("lead", r"\blead\b|\btech lead\b"),
    ("senior", r"\bsenior\b|\bsr\.?\b|\biii\b|\biv\b|\b[3-5]\b(?=\s*$)"),
    ("junior", r"\bjunior\b|\bjr\.?\b|\bassociate\b|\bentry\b|new grad|early career|\bgraduate\b|\bi\b(?=\s*$)|\b1\b(?=\s*$)"),
]
LEVELS = [(n, re.compile(rx, re.I)) for n, rx in LEVELS]
STATE_CODES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND "
               "OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()
STATE_NAMES = dict(zip(
    ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware", "Florida",
     "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine",
     "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
     "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma",
     "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah",
     "Vermont", "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming", "District of Columbia"], STATE_CODES))
STATE_RE = re.compile(r",\s*(" + "|".join(STATE_CODES) + r")\b|\b(" + "|".join(sorted(STATE_NAMES, key=len, reverse=True)) + r")\b")
CITY_STATE = {"san francisco": "CA", "bay area": "CA", "palo alto": "CA", "mountain view": "CA", "menlo park": "CA",
              "sunnyvale": "CA", "san jose": "CA", "san mateo": "CA", "redwood city": "CA", "los angeles": "CA",
              "san diego": "CA", "santa clara": "CA", "foster city": "CA", "nyc": "NY", "brooklyn": "NY",
              "seattle": "WA", "bellevue": "WA", "austin": "TX", "dallas": "TX", "houston": "TX", "boston": "MA",
              "chicago": "IL", "denver": "CO", "boulder": "CO", "atlanta": "GA", "miami": "FL", "pittsburgh": "PA",
              "philadelphia": "PA", "washington, d": "DC"}
METROS = [("sf_bay", r"san francisco|\bsf\b|bay area|palo alto|mountain view|menlo park|sunnyvale|san jose|san mateo|"
                     r"redwood city|santa clara|foster city|oakland|berkeley|cupertino|south san francisco|san bruno|burlingame"),
          ("nyc", r"new york|\bnyc\b|brooklyn|manhattan|jersey city"),
          ("seattle", r"seattle|bellevue|redmond|kirkland")]
METROS = [(n, re.compile(rx, re.I)) for n, rx in METROS]
YOE_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:-|–|to)?\s*(?:\d{1,2}\s*)?\+?\s*(?:years?|yrs?)", re.I)
ZONE_LOC_RE = re.compile(r"zone|tier|geo|metro|remote|based|area|state|\bUS\b|U\.S\.|united states|national|nyc|"
                         r"new york|california|colorado|washington|san francisco|seattle|boston|" + "|".join(
                             fr"\b{c}\b" for c in ("CA", "NY", "WA", "CO", "TX", "MA", "IL")), re.I)


def level_of(title: str) -> str:
    for name, rx in LEVELS:
        if rx.search(title):
            return name
    return "mid"


def state_of(loc: str) -> str:
    m = STATE_RE.search(loc)
    if m:
        return m.group(1) or STATE_NAMES[m.group(2)]
    low = loc.lower()
    for city, st in CITY_STATE.items():
        if city in low:
            return st
    return ""


def metro_of(loc: str) -> str:
    if not loc.strip():
        return "none"
    for name, rx in METROS:
        if rx.search(loc):
            return name
    return "other"


def yoe_min(text: str):
    vals = [int(m.group(1)) for m in YOE_RE.finditer(text)]
    vals = [v for v in vals if 1 <= v <= 20]
    return min(vals) if vals else np.nan


def clean_ranges(r: pd.DataFrame) -> pd.DataFrame:
    label = r.tier_label.fillna("")
    iv = r.interval_raw.fillna("").str.lower()
    r["period"] = np.select(
        [iv.str.contains("year"), iv.str.contains("hour"), iv.str.contains("month"), iv.str.contains("week"),
         iv.str.contains("day"), label.str.contains(r"hour", case=False) | (r.max_value < 1000),
         r.max_value >= 20000],
        ["year", "hour", "month", "week", "day", "hour", "year"], default="unknown")
    comp = r.comp_type.fillna("Salary")
    r["pay_type"] = np.select(
        [comp.ne("Salary") | label.str.contains(r"bonus|equity|commission|variable|sign[- ]on", case=False),
         label.str.contains(r"total (?:comp|cash|target|rewards)|\bOTE\b|on[- ]target", case=False)],
        ["bonus_equity", "total_comp"], default="base")
    mult = r.period.map(PERIOD_MULT)
    r["min_annual"] = r.min_value * mult
    r["max_annual"] = r.max_value * mult
    r["annualized"] = r.period.isin(["hour", "month", "week", "day"])
    r["usable"] = ((r.pay_type == "base") & (r.currency == "USD") & r.min_annual.between(20000, 1_500_000)
                   & r.max_annual.between(20000, 1_500_000) & (r.max_annual >= r.min_annual))
    r["mid_annual"] = (r.min_annual + r.max_annual) / 2
    r["width_ratio"] = r.max_annual / r.min_annual
    r["is_point"] = r.min_annual == r.max_annual
    r["zone_label"] = label
    r["zone_label_looks_like_location"] = label.str.contains(ZONE_LOC_RE)
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--snapshot", default=None)
    args = ap.parse_args()
    proc = args.data_dir / "processed"
    snap = args.snapshot or sorted(p.name for p in proc.iterdir() if (p / "jobs.csv.gz").exists())[-1]
    jobs = pd.read_csv(proc / snap / "jobs.csv.gz", dtype={"ats_job_id": str}, keep_default_na=False)
    r = pd.read_csv(proc / snap / "pay_ranges.csv.gz", dtype={"job_id": str})
    r["job_id"] = r.ats + ":" + r.slug + ":" + r.job_id
    r = clean_ranges(r[r.job_id.isin(jobs.job_id)].copy())
    # identical usable ranges repeated under different labels count once
    r["dup_range"] = r.usable & r.duplicated(["job_id", "min_annual", "max_annual", "usable"])

    u = r[r.usable & ~r.dup_range].sort_values(["job_id", "mid_annual"], ascending=[True, False])
    g = u.groupby("job_id")
    top = g.first()
    pay = pd.DataFrame({
        "pay_min": top.min_annual, "pay_max": top.max_annual, "pay_mid": top.mid_annual,
        "width_ratio": top.width_ratio, "pay_is_point": top.is_point, "pay_annualized": top.annualized,
        "top_zone_label": top.zone_label, "n_usable_ranges": g.size(), "lowest_zone_mid": g.mid_annual.min(),
    })
    pay["log_pay_mid"] = np.log(pay.pay_mid)
    pay["log_width_ratio"] = np.log(pay.width_ratio)
    pay["wide_1_5"] = pay.width_ratio >= 1.5
    pay["zone_gap"] = 1 - pay.lowest_zone_mid / pay.pay_mid  # 0 when there is one range
    a = jobs.merge(pay, left_on="job_id", right_index=True, how="left")
    a["n_usable_ranges"] = a.n_usable_ranges.fillna(0).astype(int)
    a["has_pay_numbers"] = a.n_usable_ranges > 0
    a["pay_status"] = np.select(
        [a.has_pay_numbers, a.pay_source == "structured", a.pay_source == "text_only"],
        ["structured_usable", "structured_not_usable", "text_only_not_extracted"], default="none")

    # features
    a["company_id"] = a.ats + ":" + a.slug
    a["company"] = a.company_name.where(a.company_name != "", a.slug)
    a["level"] = a.title.map(level_of)
    a.loc[a.is_intern, "level"] = "intern"
    a["state"] = a.locations_all.map(state_of)
    a["metro"] = a.locations_all.map(metro_of)
    a["n_locations"] = a.locations_all.str.count(r"\|") + 1
    a["yoe_min"] = a.description_text.map(yoe_min)
    for name, rx in SKILLS.items():
        a[f"skill_{name}"] = a.description_text.str.contains(rx).astype(int)
    a["n_skills"] = a[[c for c in a.columns if c.startswith("skill_")]].sum(axis=1)
    a["edu_phd"] = a.description_text.str.contains(r"\bph\.?d\b|doctorate", case=False).astype(int)
    a["edu_masters"] = a.description_text.str.contains(r"\bmaster'?s\b|\bM\.?S\.?\b(?= (?:degree|in|or))|\bMBA\b").astype(int)

    front = ["job_id", "company_id", "company", "ats", "title", "role_group", "role_family", "role_scope", "level",
             "is_manager", "is_intern", "in_main_sample", "in_data_sample", "in_broad_sample", "us_class", "state", "metro", "is_remote_any",
             "n_locations", "location_raw", "locations_all", "pay_status", "has_pay_numbers", "pay_min", "pay_max",
             "pay_mid", "log_pay_mid", "width_ratio", "log_width_ratio", "wide_1_5", "pay_is_point", "pay_annualized",
             "n_usable_ranges", "lowest_zone_mid", "zone_gap", "top_zone_label", "yoe_min", "edu_phd", "edu_masters",
             "n_skills"] + [c for c in a.columns if c.startswith("skill_")]
    text = ["pay_text", "salary_snippets", "description_text"]
    rest = [c for c in a.columns if c not in front and c not in text]
    a = a[front + rest + text]
    out = args.data_dir / "analysis" / snap
    out.mkdir(parents=True, exist_ok=True)
    a.to_csv(out / "analysis_jobs.csv.gz", index=False, encoding="utf-8-sig")
    a.drop(columns=text).to_csv(out / "analysis_jobs_preview.csv", index=False, encoding="utf-8-sig")
    rcols = ["job_id", "range_idx", "zone_label", "zone_label_looks_like_location", "comp_type", "pay_type", "period",
             "currency", "min_value", "max_value", "min_annual", "max_annual", "mid_annual", "width_ratio",
             "annualized", "is_point", "usable", "dup_range", "source"]
    r.merge(jobs[["job_id", "role_group", "in_main_sample", "in_data_sample", "in_broad_sample"]], on="job_id")[
        rcols + ["role_group", "in_main_sample", "in_data_sample", "in_broad_sample"]] \
        .sort_values(["job_id", "range_idx"]).to_csv(out / "analysis_ranges.csv.gz", index=False, encoding="utf-8-sig")

    m = a[a.in_main_sample]
    print(f"analysis_jobs: {len(a):,} jobs, {a.company_id.nunique():,} companies; main sample {len(m):,}")
    print(m.pay_status.value_counts().to_string())
    mp = m[m.has_pay_numbers]
    print(f"main sample with pay numbers: {len(mp):,} jobs, {mp.company_id.nunique():,} companies | median midpoint "
          f"${mp.pay_mid.median():,.0f} | median max/min {mp.width_ratio.median():.2f} | >=1.5x {mp.wide_1_5.mean():.0%}"
          f" | jobs with 2+ ranges {(mp.n_usable_ranges >= 2).sum():,}")
    by = m.groupby("role_group").agg(jobs=("job_id", "size"), with_pay=("has_pay_numbers", "sum"),
                                     text_only=("pay_status", lambda x: (x == "text_only_not_extracted").sum()),
                                     companies=("company_id", "nunique"), median_mid=("pay_mid", "median"),
                                     median_ratio=("width_ratio", "median"), wide=("wide_1_5", "mean"))
    print(by.round(2).to_string())
    print(f"Wrote analysis_jobs.csv.gz, analysis_jobs_preview.csv, analysis_ranges.csv.gz to {out}")


if __name__ == "__main__":
    main()
