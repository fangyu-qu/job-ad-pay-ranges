#!/usr/bin/env python3
"""Turn the result tables into LaTeX tables and copy the figures into report/.

Reads   data/processed/<snapshot>/sample_flow.csv
        output/q1/<snapshot>/q1_*.csv and q1_*.png
Writes  report/tables/*.tex   (booktabs tables, numbers only - \\input them from the report)
        report/figures/*.png

Re-run this after any model re-run so the report always shows the current numbers.

Usage
  python3 code/13_make_report_assets.py [--snapshot 2026-12-09]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from ats_common import DEFAULT_DATA_DIR

NICE = {
    "role_family": "Job type", "level": "Title level", "location": "Location",
    "experience_education": "Experience and education", "skills": "Skill keywords",
    "posting_format": "Posting format", "company (one effect per company)": "Company",
    "consulting_analysis": "Consulting / analysis", "cs": "Computer science", "data": "Data",
    "quant_finance": "Quantitative finance",
}
LEVELS = ["junior", "senior", "lead", "staff", "principal", "manager", "director_plus"]
LOCS = {"sf_bay": "SF Bay Area", "nyc": "New York City", "seattle": "Seattle", "ca_other": "California, other",
        "wa_other": "Washington, other", "dc_area": "DC, Virginia, Maryland", "ma": "Massachusetts", "co": "Colorado",
        "il": "Illinois", "tx": "Texas", "remote_no_state": "Remote, no state named", "us_unspecified": "US, no state named"}


def esc(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$"),
                 (">=", r"$\geq$"), ("<=", r"$\leq$")):
        s = s.replace(a, b)
    return s


def table(path: Path, header: list[str], rows: list[list], align: str) -> None:
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r is None else " & ".join(str(x) for x in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def num(x, d=0) -> str:
    if x == "" or pd.isna(x):
        return ""
    return f"{float(x):,.{d}f}"


def pct(x, d=1) -> str:
    return "" if pd.isna(x) else f"{100 * float(x):+.{d}f}"


# plain labels for the report tables (the CSV files keep the variable names)
PLAIN = [
    ("boards that still exist (HTTP 200)", "boards that still exist"),
    ("unique US jobs in the target groups (jobs.csv.gz)", "unique US jobs in the target groups"),
    ("minus: title rejected by the scope rules", "minus: misleading title match"),
    ("broad sample (core + borderline roles)", "jobs after removing internships"),
    ("minus: borderline (non-technical) titles", "minus: sales, recruiting and support titles"),
    ("main sample (core roles, four groups)", "main sample"),
    ("main sample, role_group = data", "data jobs"),
    ("main sample, role_group = cs", "computer science jobs"),
    ("main sample, role_group = quant_finance", "quantitative finance jobs"),
    ("main sample, role_group = consulting_analysis", "consulting and business analysis jobs"),
    ("main sample, pay_source = structured", "pay in a structured field"),
    ("main sample, pay_source = text_only", "pay only in the ad text"),
    ("main sample, pay_source = none", "no pay stated"),
    ("jobs in role group consulting_analysis", "consulting and business analysis jobs"),
    ("jobs in role group quant_finance", "quantitative finance jobs"),
    ("jobs in role group cs", "computer science jobs"),
    ("jobs in role group data", "data jobs"),
    ("jobs in location sf_bay", "jobs in the San Francisco Bay Area"),
    ("jobs in location nyc", "jobs in New York City"),
    ("jobs in location remote_no_state", "remote jobs with no state"),
    ("jobs in location ca_other", "jobs in the rest of California"),
    ("jobs in location dc_area", "jobs in the Washington DC area"),
    ("jobs in location other_state", "jobs in all other states"),
    ("jobs in location seattle", "jobs in Seattle"),
    ("jobs in location wa_other", "jobs in the rest of Washington state"),
    ("jobs in location us_unspecified", "U.S. jobs with no state"),
    ("jobs in location ma", "jobs in Massachusetts"),
    ("jobs in location co", "jobs in Colorado"),
    ("jobs in location il", "jobs in Illinois"),
    ("jobs in location tx", "jobs in Texas"),
]


def plain(label):
    return dict(PLAIN).get(label, label)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--snapshot", default=None)
    args = ap.parse_args()
    root = args.data_dir.parent
    q1root = root / "output" / "q1"
    snap = args.snapshot or sorted(p.name for p in q1root.iterdir() if (p / "q1_cv_models.csv").exists())[-1]
    q1 = q1root / snap
    tdir, fdir = root / "report" / "tables", root / "report" / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    # sample flow
    # an analysis folder such as "2026-12-09-team" belongs to the collection snapshot "2026-12-09"
    psnap = snap if (args.data_dir / "processed" / snap).exists() else snap[:10]
    flow = pd.read_csv(args.data_dir / "processed" / psnap / "sample_flow.csv", keep_default_na=False)
    rows = []
    for step, n, c in zip(flow.step, flow.postings, flow.boards_or_companies):
        indent = r"\quad " if step.startswith("  ") else ""
        rows.append([indent + esc(plain(step.strip())), num(n), num(c)])
    ajobs = args.data_dir / "analysis" / snap / "analysis_jobs_preview.csv"
    if psnap != snap and ajobs.exists():
        # the team table: text-only jobs that were not sent to the language model are left out
        a = pd.read_csv(ajobs, low_memory=False, usecols=["company_id", "in_main_sample", "pay_status"])
        a = a[a.in_main_sample]
        main_n = int(flow.postings[flow.step.str.startswith("main sample (core")].iloc[0])
        rows.append([r"\quad minus: pay only in the ad text, not sent to the language model", num(main_n - len(a)), ""])
        rows.append(["analysis sample", num(len(a)), num(a.company_id.nunique())])
        labels = {"structured_usable": "usable range from the structured pay field",
                  "text_usable": "usable range read from the ad text",
                  "text_no_usable_range": "pay in the ad text, no usable base range",
                  "text_validation_failed": "pay in the ad text, model answer failed the check",
                  "structured_not_usable": "structured pay field not usable", "none": "no pay stated"}
        for k, lab in labels.items():
            g = a[a.pay_status == k]
            rows.append([r"\quad " + lab, num(len(g)), num(g.company_id.nunique())])
    table(tdir / "sample_flow.tex", ["Step", "Postings", "Boards / companies"], rows, "lrr")

    # Q1 sample
    s = pd.read_csv(q1 / "q1_sample.csv")
    rows = [[esc(plain(i)), num(v, 3 if 0 < float(v) < 1 else 0)] for i, v in zip(s.item, s.value)]
    table(tdir / "q1_sample.tex", ["Item", "Value"], rows, "lr")

    # block R2
    b = pd.read_csv(q1 / "q1_block_r2.csv")
    rows = [[NICE.get(x.block, esc(x.block)), num(x.n_columns), num(x.r2_alone, 3), num(x.r2_cumulative_in_order, 3),
             num(x.r2_lost_if_dropped, 3)] for x in b.itertuples()]
    table(tdir / "q1_block_r2.tex", ["Block", "Columns", r"$R^2$ alone", r"$R^2$ cumulative", r"$R^2$ lost if dropped"],
          rows, "lrrrr")

    # CV comparison
    cv = pd.read_csv(q1 / "q1_cv_models.csv")
    rows, last = [], None
    for x in cv.itertuples():
        if last is not None and x.evaluation != last:
            rows.append(None)
        if x.evaluation != last:
            rows.append([rf"\multicolumn{{4}}{{l}}{{\emph{{{esc(x.evaluation)}}}}}"])
        last = x.evaluation
        rows.append([r"\quad " + esc(x.model), num(x.rmse_log, 3), num(x.r2, 3), num(100 * x.median_abs_pct_error, 1)])
    table(tdir / "q1_cv_models.tex", ["Model", "RMSE (log)", r"$R^2$", r"Median abs.\ error (\%)"], rows, "lrrr")

    by = pd.read_csv(q1 / "q1_cv_by_group.csv")
    wide = by.pivot(index="model", columns="role_group", values="median_abs_pct_error")
    wide = wide.loc[[m for m in cv.model.unique() if m in wide.index]]
    n = by.drop_duplicates("role_group").set_index("role_group").n
    rows = [[esc(m)] + [num(100 * v, 1) for v in wide.loc[m]] for m in wide.index]
    rows += [None, ["Postings"] + [num(n[g]) for g in wide.columns]]
    table(tdir / "q1_cv_by_group.tex", ["Model"] + [NICE.get(g, g) for g in wide.columns], rows, "l" + "r" * wide.shape[1])

    # OLS coefficients: percent difference with 95% CI, without and with company effects
    c = pd.read_csv(q1 / "q1_ols_coefficients.csv")

    def coef_rows(block, order=None, labels=None):
        sub = c[c.block == block]
        a = sub[sub.model == "no_company_effects"].set_index("term")
        w = sub[sub.model == "with_company_effects"].set_index("term")
        terms = order or list(a.pct.sort_values(ascending=False).index)
        out = []
        for t in terms:
            if t not in a.index:
                continue
            name = (labels or {}).get(t, t.split("_", 1)[-1].replace("_", " "))
            cell = lambda r: f"{pct(r.pct)} [{pct(r.pct_low)}, {pct(r.pct_high)}]"
            nj = a.loc[t, "n_jobs_with_1"]
            out.append([esc(name), num(nj) if str(nj) not in ("", "nan") else "", cell(a.loc[t]), cell(w.loc[t])])
        return out

    head = ["Variable", "Postings", r"All postings (\%)", r"Same company (\%)"]
    rows = coef_rows("level", [f"level_{l}" for l in LEVELS]) + [None] + coef_rows("role_family")
    table(tdir / "q1_coef_level_family.tex", head, rows, "lrrr")
    loc_labels = {f"loc_{k}": v for k, v in LOCS.items()} | {"remote": "Remote allowed", "multi_location": "Several locations listed"}
    rows = coef_rows("location", labels=loc_labels) + [None] + coef_rows(
        "experience_education", labels={"yoe": "Minimum years of experience (per year)", "yoe_missing": "No years stated",
                                        "edu_phd": "PhD mentioned", "edu_masters": "Master's mentioned"})
    table(tdir / "q1_coef_location_experience.tex", head, rows, "lrrr")
    table(tdir / "q1_coef_skills.tex", head, coef_rows("skills"), "lrrr")

    # lasso words
    lt = q1 / "q1_lasso_terms.csv"
    if lt.exists():
        t = pd.read_csv(lt)
        w = t[t.feature.str.startswith("word: ")].assign(word=lambda d: d.feature.str[6:])
        k = 20
        hi, lo = w.head(k), w.tail(k).iloc[::-1]
        rows = [[esc(a.word), num(a.coef_standardized, 4), esc(b.word), num(b.coef_standardized, 4)]
                for a, b in zip(hi.itertuples(), lo.itertuples())]
        table(tdir / "q1_lasso_words.tex", ["Higher-pay words", "Coef.", "Lower-pay words", "Coef."], rows, "lrlr")

    figs = sorted(q1.glob("q1_*.png"))
    for f in figs:
        shutil.copy2(f, fdir / f.name)
    print(f"Wrote {len(list(tdir.glob('*.tex')))} tables to {tdir} and {len(figs)} figures to {fdir} (snapshot {snap})")


if __name__ == "__main__":
    main()
