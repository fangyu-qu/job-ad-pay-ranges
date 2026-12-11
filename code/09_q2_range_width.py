"""Analyze posted salary range widths from the project CSV or handoff ZIP."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


def load_jobs(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive, archive.open("analysis_jobs_preview.csv") as stream:
            return pd.read_csv(stream, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def summarize(frame):
    width = frame["ratio"]
    return dict(jobs=len(frame), company_boards=frame.company_id.nunique(),
                q25=width.quantile(.25), median=width.median(), q75=width.quantile(.75),
                wide_jobs=int(frame.wide.sum()), percent_at_least_1_5=100*frame.wide.mean(),
                percent_at_least_2=100*(width >= 2).mean())


def analyze(path, output):
    output.mkdir(exist_ok=True, parents=True)
    jobs = load_jobs(path)
    d = jobs.loc[jobs.pay_status.isin(["structured_usable", "text_usable"])].copy()
    assert d.job_id.is_unique and (d.pay_min > 0).all() and (d.pay_max >= d.pay_min).all()
    d["ratio"] = d.pay_max / d.pay_min
    assert np.allclose(d.ratio, d.width_ratio)
    d["wide"] = (d.ratio >= 1.5).astype(int)
    groups = {"all": d, **dict(list(d.groupby("role_group"))),
              **dict(list(d.groupby("pay_status"))),
              "exclude_points": d[d.pay_max > d.pay_min],
              "exclude_annualized": d[d.pay_annualized.astype(str).str.lower() == "false"]}
    pd.DataFrame({k: summarize(v) for k, v in groups.items()}).T.rename_axis("group").to_csv(output/"descriptive.csv")

    references = {"role_group": "data", "level": "mid", "is_remote_any": "False",
                  "metro": "none", "pay_status": "structured_usable"}
    indicators = []
    for name, reference in references.items():
        assert d[name].notna().all() and reference in set(d[name].astype(str))
        indicators.append(pd.get_dummies(d[name].astype(str), dtype=float)
                          .drop(columns=reference).add_prefix(name+"="))
    x = sm.add_constant(pd.concat(indicators, axis=1))
    y = np.log(d.ratio)
    # The two postings coded "none" have no wide events. Pool them with "other"
    # for logistic regression, using the combined category as the reference.
    logistic_x = x.drop(columns="metro=other")
    models = {"ols_ratio_multipliers": sm.OLS(y, x),
              "logistic_odds_ratios": sm.GLM(d.wide, logistic_x, family=sm.families.Binomial())}
    for name, model in models.items():
        fit = model.fit(cov_type="cluster", cov_kwds={"groups": d.company_id}, use_t=True)
        limits = np.exp(fit.conf_int())
        pd.DataFrame({"beta": fit.params, "cluster_se": fit.bse, "exp_beta": np.exp(fit.params),
                      "lower": limits.iloc[:, 0], "upper": limits.iloc[:, 1]}).rename_axis("term").to_csv(output/(name+".csv"))

    # Absorb board fixed effects by demeaning the outcome and predictors within boards.
    predictors = x.drop(columns="const")
    within_x = predictors - predictors.groupby(d.company_id).transform("mean")
    within_y = y - y.groupby(d.company_id).transform("mean")
    within_fit = sm.OLS(within_y, within_x).fit()
    comparison = {"posting_covariates": models["ols_ratio_multipliers"].fit().rsquared,
                  "posting_covariates_plus_company": 1 - within_fit.ssr / ((y-y.mean())**2).sum()}
    pd.Series(comparison, name="in_sample_R2").rename_axis("model").to_csv(output/"company_comparison.csv")

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.ecdf(d.ratio, color="#19645c", linewidth=2)
    for threshold in [1.5, 2]:
        ax.axvline(threshold, color="#99523b", linestyle="--", linewidth=1)
    ax.set(xlim=(1, 3), ylim=(0, 1.02), xlabel="Upper salary bound / lower salary bound",
           ylabel="Cumulative share of postings", title="Distribution of posted salary range widths")
    ax.grid(axis="y", alpha=.25)
    fig.savefig(output/"width_distribution.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    analyze(args.input, args.output_directory)
