#!/usr/bin/env python3
"""Step 4 - build the job master table: one row per unique US posting in the target role groups.

Reads   data/processed/<snapshot>/target_postings.csv.gz   (+ manifest for the flow counts)
Writes  data/processed/<snapshot>/
  jobs.csv.gz            one row per unique US job in the four role groups, with the screening
                         flags below and the text columns needed for pay extraction
  jobs_screening.csv.gz  every target-title posting (no text) with screen_status = why it was
                         kept or dropped, so every exclusion can be audited
  sample_flow.csv        counts at each step from candidate boards to the main sample

Rules (all are flags, so the scope can be changed later without re-running the download)
  1. Duplicates. Postings of one board with the same title and identical description are one job
     advertised in several places: keep the first, merge the locations (n_postings_merged).
     The same company + title + text on two platforms is also kept once.
  2. Posted on behalf of another employer (job aggregators such as Jobgether): dropped, because
     the board is not the employer and company-level analysis would be wrong.
  3. Location (us_class), from the location text and the platform's country field:
       us                 only US places
       us_multi_country   US and non-US places in the same posting
       non_us             only non-US places                        -> dropped
       unclear            e.g. "Remote", "Global", no place at all  -> dropped
     is_remote_any flags remote jobs.
  4. Role, from the title (rules in ats_common.ROLE_FAMILIES):
       role_group   data | cs | quant_finance | consulting_analysis
       role_family  data: data_science, ml_ai, analytics, research_scientist, data_engineering,
                          economist, other_data
                    cs: software_engineering, infra_security
                    quant_finance: quant_finance
                    consulting_analysis: finance_analysis, business_analysis, consulting,
                          strategy_operations
       role_scope   core, or borderline when the title's main function looks non-technical
                    (sales, recruiting, support, program management, ...)
     is_intern and is_manager are separate flags.
  5. Samples
       in_main_sample   US, role_scope == core, not an internship - all four groups
       in_data_sample   the part of the main sample in data science, ML/AI, analytics and
                        research scientist (the narrower scope of the original proposal)
       in_broad_sample  US, not an internship, core or borderline

job_id is "<ats>:<slug>:<ats_job_id>" and is stable across re-runs of the same snapshot.
Files are UTF-8 with a BOM so Excel shows dashes correctly; pandas reads them as usual.

Usage
  python3 code/04_build_jobs.py [--snapshot 2026-12-09]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ats_common import DEFAULT_DATA_DIR, ROLE_GROUP, role_family

# ----------------------------------------------------------------------------- location
US_STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM "
             "NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()
US_STATE_NAMES = ("Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Hawaii|Idaho|"
                  "Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|"
                  "Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|"
                  "North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|"
                  "South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming|"
                  "District of Columbia")  # "Georgia" is left out: it is also a country
US_CITIES = ("San Francisco|SF Bay|Bay Area|NYC|Seattle|Austin|Boston|Chicago|Los Angeles|Denver|Atlanta|Palo Alto|"
             "Mountain View|Menlo Park|Sunnyvale|San Jose|San Mateo|Redwood City|San Diego|Pittsburgh|Philadelphia|"
             "Dallas|Houston|Miami|Bellevue|Santa Clara|Brooklyn|Manhattan|Raleigh|Durham|Salt Lake|Phoenix|"
             "Minneapolis|Detroit|Nashville|Charlotte|Irvine|Boulder|Foster City|Santa Monica|Culver City|"
             "El Segundo|Cupertino|Oakland|Berkeley|San Bruno|Burlingame|Emeryville|Pasadena|Sacramento|Las Vegas|"
             "Orlando|Tampa|Columbus|Cincinnati|Cleveland|Indianapolis|Kansas City|St\\.? Louis|Baltimore|Arlington|"
             "McLean|Reston|Herndon|Chantilly|Plano|Frisco|Scottsdale|Tempe|Madison|Ann Arbor|Princeton|Jersey City|"
             "Hoboken|Stamford|Kirkland|Redmond|Hawthorne|Costa Mesa|Huntsville|Albuquerque|Honolulu|Silicon Valley")
US_RE = re.compile(r"\b(?:United States|USA|U\.S\.A?\.?|US)\b|\b(?:" + US_STATE_NAMES + r")\b|,\s*(?:"
                   + "|".join(US_STATES) + r")\b|\b(?:" + US_CITIES + r")\b")
NON_US_RE = re.compile(
    r"\b(?:Canada|Toronto|Vancouver|Montr[eé]al|Ottawa|Calgary|Waterloo|Ontario|Quebec|British Columbia|Alberta|"
    r"United Kingdom|UK|U\.K\.|England|Scotland|London|Manchester|Edinburgh|Oxford|Bristol|"
    r"Ireland|Dublin|Cork|India|Bangalore|Bengaluru|Hyderabad|Pune|Mumbai|Gurgaon|Gurugram|Chennai|Noida|Delhi|"
    r"Germany|Deutschland|Berlin|Munich|M[uü]nchen|Hamburg|Frankfurt|Cologne|Stuttgart|D[uü]sseldorf|Heidelberg|"
    r"France|Paris|Lyon|Toulouse|Spain|Madrid|Slovakia|Bratislava|Kuwait|Doha|Utrecht|Ramat Gan|Curitiba|"
    r"Barcelona|Portugal|Lisbon|Porto|Italy|Milan|Rome|Netherlands|Amsterdam|Rotterdam|Belgium|Brussels|"
    r"Switzerland|Zurich|Z[uü]rich|Geneva|Lausanne|Austria|Vienna|Sweden|Stockholm|Norway|Oslo|Denmark|Copenhagen|"
    r"Finland|Helsinki|Poland|Warsaw|Krak[oó]w|Wroc[lł]aw|Czech|Prague|Hungary|Budapest|Romania|Bucharest|Bulgaria|"
    r"Sofia|Serbia|Belgrade|Croatia|Greece|Athens|Estonia|Tallinn|Lithuania|Vilnius|Latvia|Ukraine|Kyiv|Turkey|"
    r"Istanbul|Israel|Tel Aviv|UAE|Dubai|Abu Dhabi|Saudi|Riyadh|Qatar|Egypt|Cairo|South Africa|Cape Town|"
    r"Johannesburg|Nigeria|Lagos|Kenya|Nairobi|Singapore|Australia|Sydney|Melbourne|Brisbane|New Zealand|Auckland|"
    r"Japan|Tokyo|Korea|Seoul|Pangyo|China|Beijing|Shanghai|Shenzhen|Hangzhou|Hong Kong|Taiwan|Taipei|Vietnam|"
    r"Hanoi|Ho Chi Minh|Thailand|Bangkok|Malaysia|Kuala Lumpur|Indonesia|Jakarta|Philippines|Manila|Pakistan|"
    r"Karachi|Lahore|Bangladesh|Sri Lanka|Mexico|M[eé]xico|Guadalajara|Brazil|Brasil|S[aã]o Paulo|Argentina|"
    r"Buenos Aires|Colombia|Bogot[aá]|Medell[ií]n|Chile|Santiago|Peru|Lima|Costa Rica|Uruguay|Montevideo|Ecuador|"
    r"EMEA|APAC|LATAM|Latin America|Europe|EU|Asia|Luxembourg|Cyprus|Malta|Armenia|Yerevan|Georgia(?!,?\s*(?:USA?|United))|Tbilisi)\b",
    re.I)
REMOTE_RE = re.compile(r"\bremote\b|work from home|\bwfh\b|\banywhere\b", re.I)
US_COUNTRY_CODES = {"us", "usa", "united states", "united states of america"}

# ----------------------------------------------------------------------------- role
DATA_CORE_FAMILIES = {"data_science", "ml_ai", "analytics", "research_scientist"}
INTERN_RE = re.compile(r"\bintern(?:ship)?s?\b|\bco-?op\b|apprentice|working student|werkstudent|\bfellow(?:ship)?\b", re.I)
MANAGER_RE = re.compile(r"\bmanager\b|\bdirector\b|\bhead of\b|\bvp\b|vice president|\bchief\b", re.I)
NONTECH_RE = re.compile(r"\bsales\b|account (?:executive|manager)|recruit|\bsourcer\b|talent (?:acquisition|partner)|"
                        r"\bcounsel\b|attorney|customer success|\bsupport (?:specialist|engineer)\b|"
                        r"marketing manager|solutions? (?:consultant|architect|engineer)|\bpartner manager\b|"
                        r"data cent(?:er|re)|data entry|program manager|project manager|\bcopywriter\b|\bdesigner\b", re.I)
ON_BEHALF_RE = re.compile(r"posted by \w+ on behalf of|on behalf of a partner company", re.I)


# ", CA" can be Canada, ", DE" Germany, ", IN" India, ... : when a posting also names a non-US place,
# a state code from this list alone does not count as US evidence.
AMBIGUOUS_CODE_RE = re.compile(r",\s*(?:CA|DE|IN|IL|CO|AR|PA|GA|MA|MT|ID|SC|NE|AL|MD|ME|LA)\b")


def us_class(loc_text: str, country: str) -> str:
    us = bool(US_RE.search(loc_text)) or country.strip().lower() in US_COUNTRY_CODES
    if us and country.strip().lower() not in US_COUNTRY_CODES and (NON_US_RE.search(loc_text) or (
            country.strip() and country.strip().lower() not in US_COUNTRY_CODES)):
        us = bool(US_RE.search(AMBIGUOUS_CODE_RE.sub(" ", loc_text)))
    non = bool(NON_US_RE.search(loc_text)) or (bool(country.strip()) and country.strip().lower() not in US_COUNTRY_CODES
                                               and not us)
    if us and non:
        return "us_multi_country"
    return "us" if us else ("non_us" if non else "unclear")


def text_hash(s: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", s.lower()).strip().encode("utf-8")).hexdigest()


def join_unique(values) -> str:
    out = []
    for v in values:
        for part in str(v).split(" | "):
            part = part.strip()
            if part and part.lower() != "nan" and part not in out:
                out.append(part)
    return " | ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--snapshot", default=None)
    args = ap.parse_args()
    proc = args.data_dir / "processed"
    snap = args.snapshot or sorted(p.name for p in proc.iterdir() if (p / "target_postings.csv.gz").exists())[-1]
    out = proc / snap
    d = pd.read_csv(out / "target_postings.csv.gz", dtype=str, keep_default_na=False)
    d = d.rename(columns={"job_id": "ats_job_id"})
    d.insert(0, "job_id", d.ats + ":" + d.slug + ":" + d.ats_job_id)
    assert d.job_id.is_unique, "platform ids are not unique within a board"
    d["has_struct_pay"] = d.has_struct_pay == "TRUE"
    d["has_money_in_text"] = d.has_money_in_text == "TRUE"
    d["_hash"] = d.description_text.map(text_hash)
    d["_company"] = d.company_name.where(d.company_name != "", d.slug).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    d["_title"] = d.title.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    d["screen_status"] = ""
    d["dup_of"] = ""

    # 1. posted on behalf of another employer
    on_behalf = d.description_text.str.contains(ON_BEHALF_RE)
    board_share = on_behalf.groupby([d.ats, d.slug]).transform("mean")
    d.loc[on_behalf | (board_share >= 0.8), "screen_status"] = "dropped_posted_on_behalf"

    # 2. duplicates: within a board, then across platforms (prefer the copy with structured pay)
    live = d.screen_status == ""
    d = d.sort_values(["has_struct_pay", "job_id"], ascending=[False, True])
    for keys, label in ((["ats", "slug", "_title", "_hash"], "dropped_duplicate_same_board"),
                        (["_company", "_title", "_hash"], "dropped_duplicate_cross_platform")):
        sub = d[live.reindex(d.index) & (d.screen_status == "")]
        first = sub.groupby(keys).job_id.transform("first")
        dup = sub.index[sub.job_id != first]
        d.loc[dup, "screen_status"] = label
        d.loc[dup, "dup_of"] = first[dup]
    # merge the locations of dropped duplicates into the kept row
    dups = d[d.dup_of != ""]
    merged_loc = (dups.location_raw + " | " + dups.locations_all).groupby(dups.dup_of).agg(join_unique)
    n_merged = dups.groupby("dup_of").size()
    d["n_postings_merged"] = d.job_id.map(n_merged).fillna(0).astype(int) + 1
    extra = d.job_id.map(merged_loc).fillna("")
    d["locations_all"] = [join_unique([a, b, c]) for a, b, c in zip(d.location_raw, d.locations_all, extra)]

    # 3. location
    loc_text = d.locations_all + " | " + d.region_raw + " | " + d.city_raw
    d["us_class"] = [us_class(t, c) for t, c in zip(loc_text, d.country_raw)]
    d["is_remote_any"] = (d.workplace_type.str.lower().str.contains("remote") | (d.is_remote == "TRUE")
                          | loc_text.str.contains(REMOTE_RE))
    keep = d.screen_status == ""
    d.loc[keep & (d.us_class == "non_us"), "screen_status"] = "dropped_non_us"
    d.loc[keep & (d.us_class == "unclear"), "screen_status"] = "dropped_location_unclear"

    # 4. role
    d["role_family"] = d.title.map(role_family)
    d["role_group"] = d.role_family.map(ROLE_GROUP)
    d["is_intern"] = d.title.str.contains(INTERN_RE) | d.employment_type.str.lower().str.contains("intern")
    d["is_manager"] = d.title.str.contains(MANAGER_RE)
    d["title_nontech_flag"] = d.title.str.contains(NONTECH_RE)
    d["role_scope"] = np.where(d.title_nontech_flag, "borderline", "core")
    d["pay_source"] = ["structured" if s else ("text_only" if m else "none")
                       for s, m in zip(d.has_struct_pay, d.has_money_in_text)]

    # data-filter titles that the scope rules reject (e.g. "Quantitative ... Sales")
    d.loc[(d.screen_status == "") & (d.role_family == ""), "screen_status"] = "dropped_out_of_scope"
    d.loc[d.screen_status == "", "screen_status"] = "kept"
    kept = d.screen_status == "kept"
    d["in_broad_sample"] = kept & ~d.is_intern
    d["in_main_sample"] = d.in_broad_sample & (d.role_scope == "core")
    d["in_data_sample"] = d.in_main_sample & d.role_family.isin(DATA_CORE_FAMILIES)
    d = d.sort_values("job_id")

    front = ["job_id", "snapshot", "ats", "slug", "ats_job_id", "company_name", "title", "role_group", "role_family", "role_scope",
             "is_intern", "is_manager", "title_nontech_flag", "us_class", "is_remote_any", "location_raw",
             "locations_all", "country_raw", "n_postings_merged", "pay_source", "in_main_sample", "in_data_sample",
             "in_broad_sample"]
    drop = ["_hash", "_company", "_title", "dup_of", "screen_status", "is_data_role"]
    rest = [c for c in d.columns if c not in front and c not in drop]
    jobs = d.loc[kept, front + rest]
    jobs.to_csv(out / "jobs.csv.gz", index=False, encoding="utf-8-sig")
    screen_cols = ["job_id", "ats", "slug", "company_name", "title", "location_raw", "locations_all", "country_raw",
                   "us_class", "role_group", "role_family", "role_scope", "is_intern", "pay_source", "screen_status", "dup_of"]
    d[screen_cols].to_csv(out / "jobs_screening.csv.gz", index=False, encoding="utf-8-sig")

    # sample flow
    def co(x):
        return x[["ats", "slug"]].drop_duplicates().shape[0]
    flow = []
    man = args.data_dir / "raw" / snap / "manifest.csv"
    if man.exists():
        m = pd.read_csv(man, dtype=str, keep_default_na=False)
        flow += [("candidate boards requested", len(m), len(m)),
                 ("boards that still exist (HTTP 200)", "", int((m.status == "200").sum())),
                 ("boards with at least one posting", int(m.n_jobs.replace("", "0").astype(int).sum()),
                  int((m.n_jobs.replace("", "0").astype(int) > 0).sum()))]
    flow.append(("postings with a title in the four target groups", len(d), co(d)))
    for status, label in (("dropped_posted_on_behalf", "  minus: posted on behalf of another employer"),
                          ("dropped_duplicate_same_board", "  minus: duplicate on the same board"),
                          ("dropped_duplicate_cross_platform", "  minus: duplicate across platforms"),
                          ("dropped_non_us", "  minus: not in the US"),
                          ("dropped_location_unclear", "  minus: location unclear"),
                          ("dropped_out_of_scope", "  minus: title rejected by the scope rules")):
        flow.append((label, int((d.screen_status == status).sum()), ""))
    flow += [("unique US jobs in the target groups (jobs.csv.gz)", len(jobs), co(jobs)),
             ("  minus: internships", int(jobs.is_intern.sum()), ""),
             ("broad sample (core + borderline roles)", int(jobs.in_broad_sample.sum()), co(jobs[jobs.in_broad_sample])),
             ("  minus: borderline (non-technical) titles", int((jobs.in_broad_sample & ~jobs.in_main_sample).sum()), ""),
             ("main sample (core roles, four groups)", int(jobs.in_main_sample.sum()), co(jobs[jobs.in_main_sample]))]
    ms = jobs[jobs.in_main_sample]
    for grp in ("data", "cs", "quant_finance", "consulting_analysis"):
        flow.append((f"  main sample, role_group = {grp}", int((ms.role_group == grp).sum()), co(ms[ms.role_group == grp])))
    flow.append(("  of which data sample (original proposal scope)", int(jobs.in_data_sample.sum()),
                 co(jobs[jobs.in_data_sample])))
    for src in ("structured", "text_only", "none"):
        flow.append((f"  main sample, pay_source = {src}", int((ms.pay_source == src).sum()), co(ms[ms.pay_source == src])))
    flow = pd.DataFrame(flow, columns=["step", "postings", "boards_or_companies"])
    flow.to_csv(out / "sample_flow.csv", index=False, encoding="utf-8-sig")
    print(flow.to_string(index=False))
    print(f"\nWrote jobs.csv.gz ({len(jobs):,} rows), jobs_screening.csv.gz ({len(d):,} rows), sample_flow.csv to {out}")


if __name__ == "__main__":
    sys.exit(main())
