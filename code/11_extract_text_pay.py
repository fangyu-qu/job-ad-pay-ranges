"""Read pay ranges from the ad text with rules (regular expressions), no language model.

Input   data/analysis/<snapshot>/analysis_jobs.csv.gz   (from 07)
Output  data/analysis/<snapshot>/text_pay_ranges.csv.gz  one row per amount or range found in the text
        data/analysis/<snapshot>/text_pay_jobs.csv       one row per job with pay only in the text
        output/text_pay/<snapshot>/check_against_structured.csv   rule result vs. the structured field
        output/text_pay/<snapshot>/handcheck_sample.csv           100 random jobs to check by hand

How it works
  1. Each job has `salary_snippets`: the lines of the ad that mention pay (built in 03), joined by " || ".
  2. In every line we look for ranges ("$120,000 - $150,000", "$150k-170k", "$45.50 to $60 per hour",
     "from $174,000/year in our lowest market to $299,000/year") and for single amounts.
  3. Each hit gets a pay period (year, hour, ...), a currency and a pay type. The pay type comes from the
     nearest cue word before the amount (base/salary vs. bonus/equity/... vs. OTE/total compensation), from
     the words right after it ("$20,000 sign-on bonus"), or from the label line above.
  4. The same cleaning as for structured pay (07): base pay, US dollars, yearly amount between 20,000 and
     1,500,000, max >= min. A single amount is used only when a base-pay word stands before it, and never
     when it is one-sided ("up to $200,000", "starting at $90,000").
  5. Per job: the usable range with the highest midpoint (the rule 07 uses for structured ranges), the
     lowest minimum and highest maximum over all usable ranges, and a flag that says whether several
     ranges look like location zones or like levels. Ranges with max/min above 4 are not used.

Check: the same rules are run on the description text of jobs that also have a structured pay field, and
the result is compared with that field. For Greenhouse the description often shows the structured range
itself, so that test is easier than the real task; read the per-platform rows.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ats_common import DEFAULT_DATA_DIR, salary_snippets

PERIOD_MULT = {"year": 1, "hour": 2080, "month": 12, "week": 52, "day": 260}
LOW, HIGH = 20_000, 1_500_000
MAX_RATIO = 4  # max/min above this is treated as a reading error (99.9% of structured ranges are below 3.9)

_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_CUR = r"(?<![A-Za-z])(?:USD\s?|US\s?|CAD\s?|CA|C|AUD\s?|AU|A|NZ|SGD\s?|S|HK)?\$|£|€"
_NOT_SCALE = r"(?!\s?(?:[mMbB]\b|MM\b|mn\b|bn\b|million|billion|trillion|%|\+?\s?(?:years|yrs)))"
_PER = (r"(?:\s?(?:/|per|a|an)\s?(?:year|yr|annum|hour|hr|h|month|mo|week|wk|day)\b\.?"
        r"|\s?(?:annually|hourly|yearly|monthly))?")


def _amt(i: int) -> str:
    return (rf"(?P<cur{i}>{_CUR})?\s?(?P<num{i}>{_NUM})(?![\d,]*\d)(?P<k{i}>[kK](?![A-Za-z]))?{_NOT_SCALE}"
            rf"(?:\s?(?P<code{i}>USD|CAD|AUD|GBP|EUR|SGD)\b)?")


_SEP = r"\s*(?:[-–—−‑~]+|\bto\b|\bthrough\b)\s*(?:up to\s*)?"
_SEP_AND = r"\s*\band\b\s*"  # only after "between": "between $150,000 and $300,000"
RANGE_RE = re.compile(_amt(1) + r"(?P<per1>" + _PER + r")" + _SEP + _amt(2), re.I)
BETWEEN_RE = re.compile(r"between\s+" + _amt(1) + _PER + _SEP_AND + _amt(2), re.I)
# "from $174,000/year in our lowest geographic market to $299,000/year in our highest"
LONG_RANGE_RE = re.compile(_amt(1) + _PER + r"[^$\d|]{1,90}?\bto\s+" + _amt(2), re.I)
SINGLE_RE = re.compile(_amt(1), re.I)

HOUR_RE = re.compile(r"per\s?hour|/\s?h(?:ou)?r\b|/\s?h\b|hourly|an hour|\bhr\b|\bph\b", re.I)
MONTH_RE = re.compile(r"per\s?month|/\s?mo(?:nth)?\b|monthly|a month", re.I)
WEEK_RE = re.compile(r"per\s?week|/\s?w(?:ee)?k\b|weekly|a week", re.I)
DAY_RE = re.compile(r"per\s?day|/\s?day\b|daily|a day|day rate", re.I)

# Strong cues: the amount after them is not base pay. Weak cues are words that often stand next to a
# salary range without describing it ("competitive compensation and equity: $150K - $275K").
_STRONG = (r"bonus|commission|sign[- ]?on|signing|referral|stipend|allowance|reimburs|relocation|budget|retention|"
           r"subsid|tuition|home[- ]office|raised|funding|revenue|valuation|series [a-f]\b|\barr\b|prize|award|"
           r"spend|assets|portfolio|customers|transactions|contract value")
_WEAK = r"equity|stock|\brsus?\b|variable|401|incentive|\bgrant|credit|wellness|learning|education|clearance"
STRONG_BONUS_RE = re.compile(_STRONG, re.I)
BONUS_RE = re.compile(_STRONG + "|" + _WEAK, re.I)
TOTAL_RE = re.compile(r"total (?:annual |target |cash )?(?:comp|cash|target|rewards|pay|earnings)|\bOTE\b|"
                      r"on[- ]target|\bTTC\b|\bTC\b|target earnings|total package", re.I)
BASE_RE = re.compile(r"base|salary|salaries|pay range|pay scale|pay band|\bwage|hourly (?:rate|range|pay)|"
                     r"compensation range|range for|starting pay|\bpay\b|\brate\b|compensation|hiring range|"
                     r"\brange\b", re.I)
AFTER_BONUS_RE = re.compile(r"^\s*(?:(?:in|of|worth of)\s+)?(?:annual |target |performance |sign[- ]?on |signing |"
                            r"referral |retention |hiring )?(?:bonus|equity|stock|rsus?|stipend|commission|"
                            r"options|incentive)", re.I)
AFTER_TOTAL_RE = re.compile(r"^\s*\(?\s*(?:OTE|on[- ]target|total (?:comp|cash|target)|TTC\b|TC\b)", re.I)
ONE_SIDED_RE = re.compile(r"(?:up to|upto|as high as|starting (?:at|from)|starts at|from|minimum(?: of)?|"
                          r"at least|maximum(?: of)?|max(?: of)?|not to exceed|exceed|over|above|below|"
                          r"more than|less than)\s*(?:approximately\s*)?$", re.I)
FOREIGN_WORD_RE = re.compile(r"\bCAD\b|canadian dollars?|\bGBP\b|\bEUR\b|\bAUD\b|\bSGD\b|\bINR\b|\bMXN\b", re.I)
ZONE_LOC_RE = re.compile(
    r"zone|tier|geo|metro|remote|area|\bUS\b|U\.S\.|united states|national|nyc|new york|california|colorado|"
    r"washington|san francisco|\bSF\b|seattle|boston|austin|chicago|denver|los angeles|location|market|"
    + "|".join(fr"\b{c}\b" for c in ("CA", "NY", "WA", "CO", "TX", "MA", "IL", "NJ", "DC")), re.I)
ZONE_LEVEL_RE = re.compile(r"level|\bL\d\b|\bI{1,3}\b|\bIV\b|junior|senior|staff|principal|\blead\b|associate|"
                           r"\bmid\b|entry|manager|director|\bP\d\b|\bIC\d\b|\bE\d\b", re.I)
SPLIT_RE = re.compile(r"\s*\|\|\s*")


def _value(num: str, k: str | None) -> float:
    if re.fullmatch(r"\d{2,3}\.\d{3}", num):  # "$174.000" written with a point for thousands
        num = num.replace(".", "")
    v = float(num.replace(",", ""))
    return v * 1000 if k and v < 1000 else v  # "$174,000K" means 174,000


def _currency(*marks: str | None) -> str:
    for m in marks:
        m = (m or "").upper().replace(" ", "").replace("$", "")
        if m in ("£", "GBP"):
            return "GBP"
        if m in ("€", "EUR"):
            return "EUR"
        if m in ("CAD", "CA", "C"):
            return "CAD"
        if m in ("AUD", "AU", "A", "NZ", "SGD", "S", "HK"):
            return "OTHER"
    return "USD"


def _last(rx: re.Pattern, text: str) -> int:
    pos = -1
    for m in rx.finditer(text):
        pos = m.start()
    return pos


def _pay_type(before: str, after: str, label: str, is_range: bool) -> tuple[str, bool]:
    """(pay type, cue found). The nearest cue word before the amount wins; words right after the amount
    ("$20,000 sign-on bonus", "$250k OTE") win over it; the label line is used when the line has no cue."""
    if AFTER_TOTAL_RE.search(after):
        return "total_comp", True
    if AFTER_BONUS_RE.search(after):
        return "bonus_equity", True
    for text in (before, label):
        pos = {"total_comp": _last(TOTAL_RE, text),
               "bonus_equity": _last(STRONG_BONUS_RE if is_range else BONUS_RE, text),
               "base": _last(BASE_RE, text)}
        best = max(pos, key=pos.get)
        if pos[best] >= 0:
            return best, True
    return "base", False


def _period(match_text: str, before: str, after: str, label: str, hi: float) -> str:
    """Amounts of 20,000 or more are yearly. Smaller amounts need a period word next to them."""
    near = match_text + " " + after[:45]
    if hi >= LOW:
        return "year"
    if HOUR_RE.search(near) or re.search(r"hourly|per hour", before[-60:] + " " + label, re.I):
        return "hour"
    if MONTH_RE.search(near):
        return "month"
    if WEEK_RE.search(near):
        return "week"
    if DAY_RE.search(near):
        return "day"
    return "unknown"


def extract(snippets: str) -> list[dict]:
    """All amounts and ranges in one job's pay lines."""
    rows: list[dict] = []
    label = ""
    for piece in SPLIT_RE.split(snippets or ""):
        piece = piece.strip()
        if not piece:
            continue
        hits = []  # (start, end, match, kind)
        for rx, kind in ((RANGE_RE, "range"), (BETWEEN_RE, "range"), (LONG_RANGE_RE, "range")):
            for m in rx.finditer(piece):
                if any(m.start() < e and s < m.end() for s, e, _, _ in hits):
                    continue
                d = m.groupdict()
                # the first amount needs "$", "k" or a currency code, or a thousands comma next to a marked
                # second amount ("140,000 - $165,000"); this keeps "11 weeks ... up to $500" out
                has_mark = (d["cur1"] or d["k1"] or d["code1"]
                            or ("," in d["num1"] and (d["cur2"] or d["code2"])))
                if not has_mark or (d["num1"] == "401" and d["k1"]) or (d["num2"] == "401" and d["k2"]):
                    continue
                hits.append((m.start(), m.end(), m, kind))
        for m in SINGLE_RE.finditer(piece):
            d = m.groupdict()
            if not (d["cur1"] or d["code1"]) or any(m.start() < e and s < m.end() for s, e, _, _ in hits):
                continue
            hits.append((m.start(), m.end(), m, "single"))
        hits.sort(key=lambda h: h[0])
        prev_end = 0
        for start, end, m, kind in hits:
            d = m.groupdict()
            before = piece[max(prev_end, start - 110):start]
            after = piece[end:end + 60]
            lo = _value(d["num1"], d["k1"])
            if kind == "range":
                hi = _value(d["num2"], d["k2"])
                if d["k2"] and not d["k1"] and lo < 1000:      # "$150-170k"
                    lo *= 1000
                if d["k1"] and not d["k2"] and hi < 1000:      # "$150k-170"
                    hi *= 1000
                cur = _currency(d["cur1"], d["cur2"], d["code1"], d["code2"])
            else:
                hi = lo
                cur = _currency(d["cur1"], d["code1"])
            if cur == "USD" and FOREIGN_WORD_RE.search(before[-40:] + " " + after[:12]):
                cur = "OTHER"
            pay_type, cue = _pay_type(before, after, label, kind == "range")
            period = _period(m.group(0), before, after, label, max(lo, hi))
            one_sided = kind == "single" and bool(ONE_SIDED_RE.search(before))
            zone = re.sub(r"^[\s:;,.\-–—•*()]+|[\s:;,\-–—•*(]+$", "", before)[-90:] or label
            mult = PERIOD_MULT.get(period, np.nan)
            lo_a, hi_a = lo * mult, hi * mult
            usable = bool(pay_type == "base" and cur == "USD" and LOW <= lo_a <= HIGH and LOW <= hi_a <= HIGH
                          and lo_a <= hi_a <= MAX_RATIO * lo_a and not one_sided and (kind == "range" or cue))
            rows.append({"kind": kind, "matched_text": m.group(0), "zone_label": zone, "pay_type": pay_type,
                         "cue_found": cue, "one_sided": one_sided, "period": period, "currency": cur,
                         "min_value": lo, "max_value": hi, "min_annual": lo_a, "max_annual": hi_a,
                         "annualized": period in ("hour", "month", "week", "day"), "usable": usable})
            prev_end = end
        if not hits and len(piece) <= 120:
            label = piece
        elif hits:
            label = ""
    return rows


def extract_frame(ids: pd.Series, texts: pd.Series) -> pd.DataFrame:
    out = []
    for job_id, text in zip(ids, texts):
        for i, row in enumerate(extract(text)):
            out.append({"job_id": job_id, "range_idx": i, **row})
    cols = ["job_id", "range_idx", "kind", "matched_text", "zone_label", "pay_type", "cue_found", "one_sided",
            "period", "currency", "min_value", "max_value", "min_annual", "max_annual", "annualized", "usable"]
    r = pd.DataFrame(out, columns=cols)
    r["mid_annual"] = (r.min_annual + r.max_annual) / 2
    r["width_ratio"] = r.max_annual / r.min_annual
    r["is_point"] = r.min_annual == r.max_annual
    r["dup_range"] = r.usable & r.duplicated(["job_id", "min_annual", "max_annual", "usable"])
    return r


def per_job(r: pd.DataFrame) -> pd.DataFrame:
    """One row per job with at least one usable range."""
    u = r[r.usable & ~r.dup_range].sort_values(["job_id", "is_point", "mid_annual"], ascending=[True, True, False])
    # a real range is preferred over a single amount of the same job
    g = u.groupby("job_id")
    top = g.first()
    j = pd.DataFrame({
        "text_pay_min": top.min_annual, "text_pay_max": top.max_annual, "text_pay_mid": top.mid_annual,
        "text_pay_is_point": top.is_point, "text_pay_annualized": top.annualized,
        "text_top_zone_label": top.zone_label, "text_n_usable_ranges": g.size(),
        "text_env_min": g.min_annual.min(), "text_env_max": g.max_annual.max(),
    })
    labels = g.zone_label.agg(" | ".join)
    j["text_multi_kind"] = np.select(
        [j.text_n_usable_ranges == 1, labels.str.contains(ZONE_LEVEL_RE), labels.str.contains(ZONE_LOC_RE)],
        ["single", "levels", "locations"], default="unclear")
    # With several ranges we keep the one with the highest midpoint, as 07 does for structured ranges.
    # For location zones this agrees with the structured field in 94% of the check jobs. For levels
    # ("Level III: ..., Level IV: ...") no simple rule works (about half agree), so these jobs are flagged
    # in text_multi_kind and can be left out as a robustness check.
    return j


def describe(r: pd.Series) -> str:
    if r.kind == "range":
        s = f"{r.min_value:,.0f}-{r.max_value:,.0f}"
    else:
        s = f"{r.min_value:,.0f}"
    return f"{s}/{r.period} {r.pay_type}{'' if r.usable else ' (not used)'}"


def check_against_structured(a: pd.DataFrame, ranges: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the rules on the description text of jobs with a usable structured range and compare."""
    s = a[a.in_main_sample & (a.pay_status == "structured_usable")].copy()
    s["snip"] = [salary_snippets(t) for t in s.description_text.fillna("")]
    s = s[s.snip.str.len() > 0]
    r = extract_frame(s.job_id, s.snip)
    j = per_job(r)
    s = s.merge(j, left_on="job_id", right_index=True, how="left")
    truth = ranges[ranges.usable].groupby("job_id").apply(
        lambda g: set(zip(g.min_annual.round(), g.max_annual.round())), include_groups=False)
    found = r[r.usable].groupby("job_id").apply(
        lambda g: set(zip(g.min_annual.round(), g.max_annual.round())), include_groups=False)
    s["got"] = s.text_pay_mid.notna()
    s["top_exact"] = (s.text_pay_min.round() == s.pay_min.round()) & (s.text_pay_max.round() == s.pay_max.round())
    s["top_mid_within_5pct"] = (s.text_pay_mid / s.pay_mid - 1).abs() <= 0.05
    s["any_exact"] = [bool(truth.get(i, set()) & found.get(i, set())) for i in s.job_id]
    s["abs_log_err"] = (np.log(s.text_pay_mid) - np.log(s.pay_mid)).abs()
    rows = []
    for name, g in [("all", s)] + list(s.groupby("ats")):
        got = g[g.got]
        rows.append({"platform": name, "jobs_with_pay_lines_in_description": len(g),
                     "rule_found_usable_range": len(got), "share_found": len(got) / len(g),
                     "top_range_exact": got.top_exact.mean(), "some_range_exact": got.any_exact.mean(),
                     "midpoint_within_5pct": got.top_mid_within_5pct.mean(),
                     "median_abs_error_pct": 100 * (np.exp(got.abs_log_err.median()) - 1),
                     "p90_abs_error_pct": 100 * (np.exp(got.abs_log_err.quantile(0.9)) - 1)})
    for name, g in s[s.got].groupby("text_multi_kind"):
        rows.append({"platform": f"ranges in ad: {name}", "jobs_with_pay_lines_in_description": np.nan,
                     "rule_found_usable_range": len(g), "share_found": np.nan,
                     "top_range_exact": g.top_exact.mean(), "some_range_exact": g.any_exact.mean(),
                     "midpoint_within_5pct": g.top_mid_within_5pct.mean(),
                     "median_abs_error_pct": 100 * (np.exp(g.abs_log_err.median()) - 1),
                     "p90_abs_error_pct": 100 * (np.exp(g.abs_log_err.quantile(0.9)) - 1)})
    return pd.DataFrame(rows), s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--handcheck-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2047)
    args = ap.parse_args()
    ana = args.data_dir / "analysis"
    snap = args.snapshot or sorted(p.name for p in ana.iterdir() if (p / "analysis_jobs.csv.gz").exists())[-1]
    out = args.data_dir.parent / "output" / "text_pay" / snap
    out.mkdir(parents=True, exist_ok=True)

    a = pd.read_csv(ana / snap / "analysis_jobs.csv.gz", low_memory=False)
    ranges = pd.read_csv(ana / snap / "analysis_ranges.csv.gz", low_memory=False)

    # 1. check the rules on jobs where the answer is known
    summary, detail = check_against_structured(a, ranges)
    summary.to_csv(out / "check_against_structured.csv", index=False)
    bad = detail[detail.got & ~detail.top_mid_within_5pct]
    bad[["job_id", "ats", "company", "title", "pay_min", "pay_max", "text_pay_min", "text_pay_max",
         "text_multi_kind", "snip"]].to_csv(out / "check_against_structured_mismatches.csv", index=False)
    print("Check against the structured pay field (description text only):")
    print(summary.round(3).to_string(index=False))

    # 2. jobs with pay only in the text
    t = a[a.pay_status == "text_only_not_extracted"].copy()
    r = extract_frame(t.job_id, t.salary_snippets.fillna(""))
    j = per_job(r)
    r.to_csv(ana / snap / "text_pay_ranges.csv.gz", index=False)
    t = t.merge(j, left_on="job_id", right_index=True, how="left")
    n_hits = r.groupby("job_id").size()
    t["text_pay_status"] = np.select(
        [t.text_pay_mid.notna(), t.salary_snippets.fillna("").eq(""), ~t.job_id.isin(n_hits.index)],
        ["extracted", "no_pay_lines", "no_amount_found"], default="amounts_not_usable")
    summ = r.groupby("job_id").apply(lambda g: "; ".join(describe(x) for x in g.itertuples()), include_groups=False)
    t["text_amounts_found"] = t.job_id.map(summ).fillna("")
    keep = ["job_id", "company", "title", "role_group", "in_main_sample", "text_pay_status", "text_pay_min",
            "text_pay_max", "text_pay_mid", "text_pay_is_point", "text_pay_annualized", "text_n_usable_ranges",
            "text_multi_kind", "text_env_min", "text_env_max", "text_top_zone_label", "text_amounts_found"]
    t[keep].to_csv(ana / snap / "text_pay_jobs.csv", index=False)

    m = t[t.in_main_sample]
    print(f"\nJobs with pay only in the text: {len(t):,} (main sample {len(m):,})")
    print(m.text_pay_status.value_counts().to_string())
    e = m[m.text_pay_status == "extracted"]
    print(f"\nExtracted (main sample): {len(e):,} jobs at {e.company_id.nunique():,} companies")
    print(f"  median midpoint {e.text_pay_mid.median():,.0f}; median max/min "
          f"{(e.text_pay_max / e.text_pay_min).median():.2f}; single amounts {e.text_pay_is_point.mean():.1%}; "
          f"converted from hourly etc. {e.text_pay_annualized.mean():.1%}")
    print("  ranges per job:", e.text_multi_kind.value_counts().to_dict())
    print("  by role group:", e.role_group.value_counts().to_dict())

    # 3. sample for the hand check (all text-only main-sample jobs, also those with no result)
    h = m.sample(min(args.handcheck_n, len(m)), random_state=args.seed)
    h = h[["job_id", "company", "title", "url", "text_pay_status", "text_pay_min", "text_pay_max",
           "text_amounts_found", "salary_snippets"]].copy()
    for c in ("hand_base_min", "hand_base_max", "rule_correct_yes_no", "note"):
        h[c] = ""
    h.to_csv(out / "handcheck_sample.csv", index=False)
    print(f"\nWrote {ana / snap / 'text_pay_ranges.csv.gz'}, text_pay_jobs.csv and {out}/")


if __name__ == "__main__":
    main()
