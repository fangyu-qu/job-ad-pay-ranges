#!/usr/bin/env python3
"""Question 1 - what decides the midpoint of a posted pay range?

Reads   data/analysis/<snapshot>/analysis_jobs.csv.gz
Writes  output/q1/<snapshot>/
  q1_sample.csv              how many jobs and companies enter the models
  q1_block_r2.csv            how much each block of variables explains (alone, added in order,
                             and lost when the block is dropped)
  q1_ols_coefficients.csv    OLS coefficients with company-clustered standard errors, for the model
                             without and with company fixed effects (pct = exp(coef) - 1)
  q1_cv_models.csv           out-of-sample comparison of all models, company-grouped 5-fold CV
  q1_cv_by_group.csv         the same CV errors split by role group
  q1_lasso_terms.csv         words and features kept by the lasso, with coefficients
  q1_*.png                   figures

Sample: main sample (US, four role groups, no internships) with a usable base-pay range.
Outcome: log of the range midpoint, so a coefficient b means about 100*(exp(b)-1) percent.

Models
  M0  mean only
  M1  OLS: level + role family + location + remote
  M2  M1 + experience, education, skill keywords
  M3  lasso      on M2 variables + TF-IDF of the description
  M4  elastic net on the same
  M5  gradient boosting (trees) on M2 variables
  FE  M2 + company fixed effects (explanatory only - see below)

Cross-validation is grouped by company: all postings of a company are in the same fold, so the
error is for a company the model has never seen. Company fixed effects cannot be evaluated that
way (a new company has no estimated effect); they are evaluated in-sample (adjusted R2) and with
an ordinary 5-fold split restricted to companies with at least 5 postings.

Leakage guards for the text model: tokens are letters only (no numbers, so the posted pay cannot
leak in), and a word must appear in postings of at least --min-companies different companies,
which removes company names and boilerplate of single large employers.

Usage
  python3 code/08_q1_midpoint_models.py [--snapshot 2026-12-09] [--sample main|data] [--no-text]
"""
from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

from ats_common import DEFAULT_DATA_DIR

SEED = 2047
LEVEL_ORDER = ["junior", "unstated", "senior", "lead", "staff", "principal", "manager", "director_plus"]
DC_STATES = {"DC", "VA", "MD"}
BIG_STATES = ["MA", "CO", "TX", "IL"]
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


# ----------------------------------------------------------------------------- data
def location_area(row) -> str:
    """One location label per job: the highest-paying named area wins when several are listed."""
    if row.metro in ("sf_bay", "nyc", "seattle"):
        return row.metro
    st = row.state if isinstance(row.state, str) else ""
    if st == "CA":
        return "ca_other"
    if st == "WA":
        return "wa_other"
    if st in DC_STATES:
        return "dc_area"
    if st in BIG_STATES:
        return st.lower()
    if st:
        return "other_state"
    return "remote_no_state" if row.is_remote_any else "us_unspecified"


def load(data_dir: Path, snapshot: str | None, sample: str) -> tuple[pd.DataFrame, str]:
    root = data_dir / "analysis"
    snap = snapshot or sorted(p.name for p in root.iterdir() if (p / "analysis_jobs.csv.gz").exists())[-1]
    a = pd.read_csv(root / snap / "analysis_jobs.csv.gz", low_memory=False)
    keep = a.in_main_sample & a.has_pay_numbers
    if sample == "data":
        keep &= a.in_data_sample
    d = a[keep].copy().reset_index(drop=True)
    d["level"] = d.level.replace({"mid": "unstated"})  # "mid" only means: no level word in the title
    d["loc_area"] = d.apply(location_area, axis=1)
    d["remote"] = d.is_remote_any.astype(int)
    d["multi_location"] = (d.n_locations > 1).astype(int)
    d["yoe_missing"] = d.yoe_min.isna().astype(int)
    d["yoe"] = d.yoe_min.fillna(d.yoe_min.median()).clip(upper=15)
    d["hourly_posted"] = d.pay_annualized.astype(int)
    # 1 when the range was read from the ad text (pay_status "text_usable" in the team table), 0 when it
    # comes from the platform's structured pay field
    d["pay_from_text"] = (d.pay_status == "text_usable").astype(int)
    d["description_text"] = d.description_text.fillna("")
    return d, snap


def family_reference(d: pd.DataFrame) -> str:
    """Software engineering when it is in the sample, else the largest family."""
    fams = d.role_family.value_counts()
    return "software_engineering" if "software_engineering" in fams.index else fams.index[0]


def design(d: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Blocks of predictors as dummy / numeric columns. Reference categories are dropped."""
    def dummies(col, ref, prefix):
        x = pd.get_dummies(d[col], prefix=prefix, dtype=float)
        return x.drop(columns=[f"{prefix}_{ref}"])
    skills = [c for c in d.columns if c.startswith("skill_")]
    return {
        "role_family": dummies("role_family", family_reference(d), "family"),
        "level": dummies("level", "unstated", "level"),
        "location": pd.concat([dummies("loc_area", "other_state", "loc"), d[["remote", "multi_location"]].astype(float)], axis=1),
        "experience_education": d[["yoe", "yoe_missing", "edu_phd", "edu_masters"]].astype(float),
        "skills": d[skills].astype(float),
        "posting_format": pd.concat([dummies("ats", "greenhouse", "ats"), d[["hourly_posted"]].astype(float)]
                                    + ([d[["pay_from_text"]].astype(float)] if d.pay_from_text.any() else []), axis=1),
    }


def r2_adj(y, X) -> tuple[float, float]:
    Xc = sm.add_constant(X, has_constant="add")
    fit = sm.OLS(y, Xc).fit()
    return fit.rsquared, fit.rsquared_adj


def within_company(y: pd.Series, X: pd.DataFrame, g: pd.Series):
    """Remove company means (equivalent to adding one dummy per company)."""
    return y - y.groupby(g).transform("mean"), X - X.groupby(g).transform("mean")


# ----------------------------------------------------------------------------- explanatory part
def block_r2(d, blocks, y) -> pd.DataFrame:
    order = ["role_family", "level", "location", "experience_education", "skills", "posting_format"]
    full = pd.concat([blocks[b] for b in order], axis=1)
    r2_full, adj_full = r2_adj(y, full)
    rows, cum = [], []
    for b in order:
        alone = r2_adj(y, blocks[b])[0]
        cum.append(blocks[b])
        added = r2_adj(y, pd.concat(cum, axis=1))[0]
        dropped = r2_adj(y, pd.concat([blocks[o] for o in order if o != b], axis=1))[0]
        rows.append({"block": b, "n_columns": blocks[b].shape[1], "r2_alone": alone, "r2_cumulative_in_order": added,
                     "r2_lost_if_dropped": r2_full - dropped})
    # company: alone, and on top of everything else
    comp = pd.get_dummies(d.company_id, dtype=float)
    r2_comp = 1 - ((y - y.groupby(d.company_id).transform("mean")) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    yw, Xw = within_company(y, full, d.company_id)
    res = sm.OLS(yw, Xw).fit()
    r2_all = 1 - (res.resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    n, k = len(y), full.shape[1] + comp.shape[1]
    rows.append({"block": "company (one effect per company)", "n_columns": comp.shape[1], "r2_alone": r2_comp,
                 "r2_cumulative_in_order": r2_all, "r2_lost_if_dropped": r2_all - r2_full})
    out = pd.DataFrame(rows)
    out.attrs["summary"] = {"r2_all_job_variables": r2_full, "adj_r2_all_job_variables": adj_full,
                            "r2_with_company": r2_all, "adj_r2_with_company": 1 - (1 - r2_all) * (n - 1) / (n - k - 1)}
    return out


def ols_tables(d, blocks, y) -> pd.DataFrame:
    X = pd.concat(blocks.values(), axis=1)
    groups = d.company_id.astype("category").cat.codes.values
    fits = {"no_company_effects": sm.OLS(y, sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": groups})}
    yw, Xw = within_company(y, X, d.company_id)
    fits["with_company_effects"] = sm.OLS(yw, Xw).fit(cov_type="cluster", cov_kwds={"groups": groups})
    block_of = {c: b for b, x in blocks.items() for c in x.columns}
    rows = []
    for name, f in fits.items():
        ci = f.conf_int()
        for term in f.params.index:
            if term == "const":
                continue
            rows.append({"model": name, "block": block_of[term], "term": term, "coef": f.params[term],
                         "se_clustered": f.bse[term], "ci_low": ci.loc[term, 0], "ci_high": ci.loc[term, 1],
                         "p_value": f.pvalues[term], "pct": np.exp(f.params[term]) - 1,
                         "pct_low": np.exp(ci.loc[term, 0]) - 1, "pct_high": np.exp(ci.loc[term, 1]) - 1,
                         "n_jobs_with_1": int(X[term].sum()) if set(np.unique(X[term])) <= {0.0, 1.0} else ""})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- predictive part
def metrics(y, pred) -> dict:
    err = y - pred
    return {"rmse_log": float(np.sqrt(np.mean(err ** 2))), "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
            "median_abs_pct_error": float(np.median(np.abs(np.exp(-err) - 1)))}


def company_vocab(texts: pd.Series, companies: pd.Series, min_companies: int, max_features: int):
    """TF-IDF vocabulary restricted to words and two-word phrases used by many different companies."""
    vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z+#]{1,}\b", ngram_range=(1, 2),
                          stop_words="english", min_df=20, max_df=0.6, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform(texts)
    terms = np.array(vec.get_feature_names_out())
    codes = companies.astype("category").cat.codes.values
    ind = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))  # company x posting
    n_comp = np.asarray(((ind @ (X > 0)) > 0).sum(axis=0)).ravel()
    keep = np.where(n_comp >= min_companies)[0]
    if len(keep) > max_features:
        df = np.asarray((X > 0).sum(axis=0)).ravel()
        keep = keep[np.argsort(-df[keep])[:max_features]]
    keep.sort()
    return X[:, keep].tocsr(), terms[keep]


def cv_compare(d, blocks, y, X_text, terms, args) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    yv = y.values
    groups = d.company_id.values
    m1 = pd.concat([blocks[b] for b in ("role_family", "level", "location")], axis=1)
    m2 = pd.concat([blocks[b] for b in ("role_family", "level", "location", "experience_education", "skills")], axis=1)
    preds = {k: np.zeros(len(yv)) for k in ["M0 mean only", "M1 OLS: family + level + location",
                                            "M2 OLS: M1 + experience, education, skills", "M5 gradient boosting on M2 variables"]}
    alphas = {"M3 lasso: M2 + description words": (1.0, args.alpha_lasso), "M4 elastic net: M2 + description words": (0.5, args.alpha_enet)}
    if X_text is not None:
        for k in alphas:
            preds[k] = np.zeros(len(yv))
    folds = list(GroupKFold(n_splits=5).split(m2, yv, groups))
    chosen = {k: [] for k in alphas}
    for i, (tr, te) in enumerate(folds):
        preds["M0 mean only"][te] = yv[tr].mean()
        preds["M1 OLS: family + level + location"][te] = LinearRegression().fit(m1.values[tr], yv[tr]).predict(m1.values[te])
        preds["M2 OLS: M1 + experience, education, skills"][te] = LinearRegression().fit(m2.values[tr], yv[tr]).predict(m2.values[te])
        hgb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=20,
                                            l2_regularization=1.0, early_stopping=False, random_state=SEED)
        preds["M5 gradient boosting on M2 variables"][te] = hgb.fit(m2.values[tr], yv[tr]).predict(m2.values[te])
        if X_text is None:
            continue
        sc = StandardScaler().fit(m2.values[tr])
        Xtr = sp.hstack([sp.csr_matrix(sc.transform(m2.values[tr])), X_text[tr] * args.text_scale]).tocsr()
        Xte = sp.hstack([sp.csr_matrix(sc.transform(m2.values[te])), X_text[te] * args.text_scale]).tocsr()
        ymean = yv[tr].mean()
        # inner company-grouped split to choose the penalty, so the outer test fold stays untouched
        inner_tr, inner_va = next(GroupKFold(n_splits=4).split(tr, groups=groups[tr]))
        for name, (l1, grid) in alphas.items():
            best, best_rmse = None, np.inf
            for a in grid:
                mdl = ElasticNet(alpha=a, l1_ratio=l1, max_iter=3000, tol=1e-3, selection="random", random_state=SEED)
                mdl.fit(Xtr[inner_tr], yv[tr][inner_tr] - ymean)
                rmse = np.sqrt(np.mean((yv[tr][inner_va] - ymean - mdl.predict(Xtr[inner_va])) ** 2))
                if rmse < best_rmse:
                    best, best_rmse = a, rmse
            chosen[name].append(best)
            mdl = ElasticNet(alpha=best, l1_ratio=l1, max_iter=5000, tol=1e-4, selection="random", random_state=SEED)
            preds[name][te] = ymean + mdl.fit(Xtr, yv[tr] - ymean).predict(Xte)
        print(f"  fold {i + 1}/5 done", flush=True)
    rows = [{"model": k, "evaluation": "company-grouped 5-fold CV (unseen companies)", **metrics(yv, p)} for k, p in preds.items()]
    for k, v in chosen.items():
        if v:
            print(f"  {k}: penalties chosen per fold {v}")

    # company effects: ordinary 5-fold among companies with >= 5 postings (the company is seen in training)
    big = d.groupby("company_id").job_id.transform("size") >= 5
    idx = np.where(big.values)[0]
    Xb = pd.concat([m2.iloc[idx].reset_index(drop=True),
                    pd.get_dummies(d.company_id.iloc[idx].reset_index(drop=True), dtype=float)], axis=1)
    pm2, pfe = np.zeros(len(idx)), np.zeros(len(idx))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(idx):
        pm2[te] = LinearRegression().fit(m2.values[idx][tr], yv[idx][tr]).predict(m2.values[idx][te])
        pfe[te] = Ridge(alpha=1e-3).fit(Xb.values[tr], yv[idx][tr]).predict(Xb.values[te])
    ev = f"ordinary 5-fold CV, companies with >= 5 postings (n = {len(idx):,})"
    rows.append({"model": "M2 OLS: M1 + experience, education, skills", "evaluation": ev, **metrics(yv[idx], pm2)})
    rows.append({"model": "FE  M2 + company effects", "evaluation": ev, **metrics(yv[idx], pfe)})
    cv = pd.DataFrame(rows)

    by = []
    for k, p in preds.items():
        for grp, ix in d.groupby("role_group").indices.items():
            mt = metrics(yv[ix], p[ix])
            by.append({"model": k, "role_group": grp, "n": len(ix), "rmse_log": mt["rmse_log"],
                       "median_abs_pct_error": mt["median_abs_pct_error"]})
    by = pd.DataFrame(by)

    lasso_terms = pd.DataFrame()
    if X_text is not None:
        a = float(np.median(chosen["M3 lasso: M2 + description words"]))
        sc = StandardScaler().fit(m2.values)
        Xall = sp.hstack([sp.csr_matrix(sc.transform(m2.values)), X_text * args.text_scale]).tocsr()
        mdl = Lasso(alpha=a, max_iter=5000, tol=1e-4, selection="random", random_state=SEED).fit(Xall, yv - yv.mean())
        names = list(m2.columns) + [f"word: {t}" for t in terms]
        nj = np.r_[m2.values.astype(bool).sum(axis=0), np.asarray((X_text > 0).sum(axis=0)).ravel()]
        lasso_terms = pd.DataFrame({"feature": names, "coef_standardized": mdl.coef_, "n_jobs_with_feature": nj})
        lasso_terms = lasso_terms[lasso_terms.coef_standardized != 0].sort_values("coef_standardized", ascending=False)
        lasso_terms.attrs["alpha"] = a
        lasso_terms.attrs["n_candidates"] = len(names)
    return cv, by, lasso_terms


# ----------------------------------------------------------------------------- figures
def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def coef_plot(coefs, block, title, note, path, label_map=None, order=None, top=None):
    c = coefs[(coefs.block == block)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10, max(3.2, 0.3 * c.term.nunique() + 1.6)), sharey=True)
    base = c[c.model == "no_company_effects"].set_index("term")
    terms = order or list(base.pct.sort_values().index)
    if top:
        terms = terms[-top:] if not order else terms
    for ax, model, sub in zip(axes, ["no_company_effects", "with_company_effects"],
                              ["Comparing all postings", "Comparing postings of the same company"]):
        m = c[c.model == model].set_index("term").reindex(terms)
        ypos = np.arange(len(terms))
        ax.hlines(ypos, m.pct_low * 100, m.pct_high * 100, color=BLUE, linewidth=2, alpha=0.45)
        ax.plot(m.pct * 100, ypos, "o", color=BLUE, markersize=6)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_title(sub, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("difference in midpoint, percent", fontsize=9, color=MUTED)
        style(ax)
    axes[0].set_yticks(np.arange(len(terms)))
    axes[0].set_yticklabels([(label_map or {}).get(t, t.split("_", 1)[-1].replace("_", " ")) for t in terms], color=INK)
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, note, fontsize=8, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def bar_plot(labels, values, title, xlabel, note, path, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(labels) + 1.6))
    ypos = np.arange(len(labels))[::-1]
    ax.barh(ypos, values, color=BLUE, height=0.55)
    for yv, v in zip(ypos, values):
        ax.text(v, yv, " " + fmt.format(v), va="center", fontsize=9, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_xlim(0, max(values) * 1.15)
    style(ax)
    ax.set_title(title, fontsize=12, color=INK, loc="left")
    fig.text(0.01, 0.005, note, fontsize=8, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--sample", choices=["main", "data"], default="main",
                    help="main = four role groups; data = the data-only scope of the proposal")
    ap.add_argument("--no-text", action="store_true", help="skip the TF-IDF models (fast run)")
    ap.add_argument("--min-companies", type=int, default=15)
    ap.add_argument("--max-features", type=int, default=8000)
    ap.add_argument("--text-scale", type=float, default=10.0,
                    help="TF-IDF values are small; scaling them puts words and dummies under a comparable penalty")
    ap.add_argument("--alpha-lasso", type=float, nargs="+", default=[0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.004])
    ap.add_argument("--alpha-enet", type=float, nargs="+", default=[0.0002, 0.0005, 0.001, 0.002, 0.004, 0.008])
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    d, snap = load(args.data_dir, args.snapshot, args.sample)
    out = args.data_dir.parent / "output" / "q1" / (snap if args.sample == "main" else f"{snap}_data_only")
    out.mkdir(parents=True, exist_ok=True)
    y = d.log_pay_mid
    blocks = design(d)
    n_note = f"n = {len(d):,} US postings from {d.company_id.nunique():,} companies, snapshot {snap}. Bars: 95% CI, clustered by company."

    sizes = d.groupby("company_id").size()
    sample = pd.DataFrame([
        ("jobs", len(d)), ("companies", d.company_id.nunique()),
        ("companies with 1 posting", int((sizes == 1).sum())), ("companies with >= 5 postings", int((sizes >= 5).sum())),
        ("jobs in companies with >= 5 postings", int(sizes[sizes >= 5].sum())),
        ("share of jobs from the 10 largest companies", round(sizes.nlargest(10).sum() / len(d), 3)),
        ("median midpoint (USD)", d.pay_mid.median()), ("jobs with no level word in the title", int((d.level == "unstated").sum())),
        ("jobs with no years of experience found", int(d.yoe_missing.sum())),
        ("jobs with pay from the structured field", int((d.pay_from_text == 0).sum())),
        ("jobs with pay read from the ad text", int(d.pay_from_text.sum())),
    ] + [(f"jobs in role group {g}", n) for g, n in d.role_group.value_counts().items()]
      + [(f"jobs in location {g}", n) for g, n in d.loc_area.value_counts().items()], columns=["item", "value"])
    sample.to_csv(out / "q1_sample.csv", index=False)
    print(sample.to_string(index=False))

    br = block_r2(d, blocks, y)
    br.to_csv(out / "q1_block_r2.csv", index=False)
    print("\n" + br.round(3).to_string(index=False))
    print({k: round(v, 3) for k, v in br.attrs["summary"].items()})

    coefs = ols_tables(d, blocks, y)
    coefs.to_csv(out / "q1_ols_coefficients.csv", index=False)

    X_text = terms = None
    if not args.no_text:
        X_text, terms = company_vocab(d.description_text, d.company_id, args.min_companies, args.max_features)
        print(f"\nTF-IDF: {X_text.shape[1]:,} words/phrases used by >= {args.min_companies} companies")
    cv, by, lasso_terms = cv_compare(d, blocks, y, X_text, terms, args)
    cv.to_csv(out / "q1_cv_models.csv", index=False)
    by.to_csv(out / "q1_cv_by_group.csv", index=False)
    print("\n" + cv.round(3).to_string(index=False))
    if len(lasso_terms):
        lasso_terms.to_csv(out / "q1_lasso_terms.csv", index=False)
        print(f"\nlasso kept {len(lasso_terms):,} of {lasso_terms.attrs['n_candidates']:,} features (alpha {lasso_terms.attrs['alpha']})")
        w = lasso_terms[lasso_terms.feature.str.startswith("word: ")]
        print("  highest-pay words:", ", ".join(w.feature.str[6:].head(25)))
        print("  lowest-pay words: ", ", ".join(w.feature.str[6:].tail(25)[::-1]))

    # figures
    coef_plot(coefs, "level", "Posted midpoint by title level, compared with titles that state no level", n_note,
              out / "q1_level.png", order=[f"level_{l}" for l in LEVEL_ORDER if l != "unstated"])
    coef_plot(coefs, "role_family", f"Posted midpoint by job type, compared with {family_reference(d).replace('_', ' ')}", n_note, out / "q1_role_family.png")
    coef_plot(coefs, "location", "Posted midpoint by location, compared with other US states", n_note, out / "q1_location.png")
    coef_plot(coefs, "skills", "Posted midpoint when the description mentions a skill, other variables held fixed", n_note,
              out / "q1_skills.png")
    g = cv[cv.evaluation.str.startswith("company-grouped")]
    bar_plot(list(g.model), list(g.median_abs_pct_error * 100), "Typical prediction error for a company the model has not seen",
             "median absolute error, percent of the posted midpoint", f"Company-grouped 5-fold cross-validation. n = {len(d):,}.",
             out / "q1_cv_models.png", fmt="{:.1f}%")
    bar_plot(list(br.block), list(br.r2_alone), "Share of the variation in log midpoint explained by each block alone",
             "R-squared (in-sample)", f"n = {len(d):,}. The company block has one effect per company ({d.company_id.nunique():,}), so it can absorb much more.",
             out / "q1_block_r2.png")
    print(f"\nWrote tables and figures to {out}")


if __name__ == "__main__":
    main()
