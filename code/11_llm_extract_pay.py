"""Read pay ranges from the ad text with a language model (Claude API), and compare with the rules of 10.

Needs    pip install anthropic pydantic, and the environment variable ANTHROPIC_API_KEY
Input    data/analysis/<snapshot>/analysis_jobs.csv.gz (07), text_pay_ranges.csv.gz (10)
Output   output/llm_pay/<snapshot>/<run>.jsonl          one line per job: raw model answer and token usage
         output/llm_pay/<snapshot>/<run>_test.csv       test mode: model and rules against the structured field
         data/analysis/<snapshot>/llm_pay_ranges.csv.gz one row per range the model returned (run mode)
         output/llm_pay/<snapshot>/<run>_vs_rules.csv   run mode: jobs where model and rules agree or differ

Two modes
  --test N   N jobs that ALSO have a structured pay field, from Ashby and Lever, where the ad text is
             written separately from that field. The model reads only the text, and its answer is
             compared with the structured field, so quality is measured without hand labels.
  --run      the jobs with pay only in the text (8,575 in the main sample). --limit N for a first try.

What is sent to the model: by default only the pay lines of the ad (`salary_snippets`, about 260
characters per job), not the full ad. --input full sends the whole description (about 25 times the cost).

Safety: every answer is appended to the .jsonl file at once, and a rerun skips the jobs already done.
The script stops when the spend of this call reaches --max-cost (default 5 US dollars).

The model must quote the sentence it read each range from. The script checks that the quote is in the
text that was sent; ranges with a quote that is not there are flagged (`evidence_ok` = False).
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel

from ats_common import DEFAULT_DATA_DIR, salary_snippets

PROMPT_VERSION = "v1"
MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}
PRICE_PER_MTOK = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00),
                  "claude-opus-5-5": (4.00, 20.00)}  # input, output; price list of November 2026
PERIOD_MULT = {"year": 1, "hour": 2080, "month": 12, "week": 52, "day": 260}
LOW, HIGH, MAX_RATIO = 20_000, 1_500_000, 4

SYSTEM = """You read the pay information in a US job ad and return it as structured data.

Return one entry in `ranges` for every pay amount or pay range that the text states for this job.
- `min` and `max`: the numbers as written, without conversion ("$150k" is 150000; "$45.50 per hour" is 45.5).
  A single amount ("salary is $130,000") has min = max. "Up to $180,000" has only `max`; "starting at
  $120,000" has only `min`; leave the other one empty.
- `period`: year, hour, month, week or day, as the text says. Amounts of 20,000 or more with no period
  word are yearly. Use "unknown" when you cannot tell.
- `currency`: USD, CAD, GBP, EUR or OTHER. A plain "$" in a US ad is USD.
- `pay_type`: "base" for base salary or hourly wage; "bonus_equity" for bonus, commission, equity,
  sign-on, stipend or benefit amounts; "total_comp" for on-target earnings (OTE) or total compensation;
  "other" for amounts that are not pay of this job (funding, revenue, budgets).
- `location_text`: the place or zone this range is for, copied from the text, or "" when the text names none.
- `level_text`: the job level this range is for ("Level 2", "Senior"), copied from the text, or "".
- `evidence`: the sentence or line you read the range from, copied exactly from the text.

Set `location_scope_unclear` to true when the ad names several places but does not say which range
belongs to which place.

Do not guess. If the text states no pay amount, return an empty list. Do not merge two ranges into one
and do not compute midpoints or yearly amounts."""


class PayRange(BaseModel):
    min: Optional[float]
    max: Optional[float]
    period: Literal["year", "hour", "month", "week", "day", "unknown"]
    currency: Literal["USD", "CAD", "GBP", "EUR", "OTHER"]
    pay_type: Literal["base", "bonus_equity", "total_comp", "other"]
    location_text: str
    level_text: str
    evidence: str


class PayInfo(BaseModel):
    ranges: list[PayRange]
    location_scope_unclear: bool


def norm(s: str) -> str:
    return re.sub(r"\W+", "", (s or "").lower())


def to_rows(job_id: str, answer: dict | None, source_text: str) -> list[dict]:
    """Model answer -> range rows with the same cleaning as the rules (10) and structured pay (07)."""
    rows = []
    src = norm(source_text)
    for i, r in enumerate((answer or {}).get("ranges", [])):
        lo, hi = r.get("min"), r.get("max")
        mult = PERIOD_MULT.get(r.get("period"), np.nan)
        lo_a = lo * mult if lo is not None else np.nan
        hi_a = hi * mult if hi is not None else np.nan
        ev = norm(r.get("evidence", ""))
        usable = bool(r.get("pay_type") == "base" and r.get("currency") == "USD" and lo is not None
                      and hi is not None and LOW <= lo_a <= HIGH and LOW <= hi_a <= HIGH
                      and lo_a <= hi_a <= MAX_RATIO * lo_a)
        rows.append({"job_id": job_id, "range_idx": i, "min_value": lo, "max_value": hi,
                     "period": r.get("period"), "currency": r.get("currency"), "pay_type": r.get("pay_type"),
                     "location_text": r.get("location_text", ""), "level_text": r.get("level_text", ""),
                     "evidence": r.get("evidence", ""), "evidence_ok": bool(ev) and ev in src,
                     "one_sided": (lo is None) != (hi is None), "min_annual": lo_a, "max_annual": hi_a,
                     "mid_annual": (lo_a + hi_a) / 2, "annualized": r.get("period") in ("hour", "month", "week", "day"),
                     "usable": usable})
    return rows


def top_range(rows: pd.DataFrame) -> pd.DataFrame:
    """Per job: usable range with the highest midpoint (the rule of 07 and 10)."""
    u = rows[rows.usable].sort_values(["job_id", "mid_annual"], ascending=[True, False])
    g = u.groupby("job_id")
    t = g.first()[["min_annual", "max_annual", "mid_annual"]]
    t["n_usable"] = g.size()
    return t


class Runner:
    def __init__(self, model: str, log: Path, max_cost: float, effort: str, workers: int):
        import anthropic
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model, self.log, self.max_cost, self.effort, self.workers = model, log, max_cost, effort, workers
        self.lock = threading.Lock()
        self.spent = 0.0
        self.tokens = [0, 0]
        self.done: dict[str, dict] = {}
        if log.exists():
            for line in log.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("answer") is not None:
                    self.done[rec["job_id"]] = rec

    def one(self, job_id: str, text: str) -> dict:
        rec = {"job_id": job_id, "model": self.model, "prompt_version": PROMPT_VERSION, "answer": None}
        try:
            resp = self.client.messages.parse(
                model=self.model, max_tokens=4000, system=SYSTEM,
                messages=[{"role": "user", "content": f"Pay lines of the job ad:\n\n{text}"}],
                output_format=PayInfo, output_config={"effort": self.effort})
            rec["stop_reason"] = resp.stop_reason
            rec["input_tokens"], rec["output_tokens"] = resp.usage.input_tokens, resp.usage.output_tokens
            if resp.parsed_output is not None:
                rec["answer"] = resp.parsed_output.model_dump()
        except Exception as e:  # the SDK has already retried; keep the job for a later rerun
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        return rec

    def run(self, jobs: pd.DataFrame) -> dict[str, dict]:
        """jobs: columns job_id, text. Returns job_id -> record for the jobs that have an answer."""
        todo = jobs[~jobs.job_id.isin(self.done)]
        print(f"{len(jobs) - len(todo):,} already done, {len(todo):,} to send to {self.model}")
        p_in, p_out = PRICE_PER_MTOK[self.model]
        stop = False
        with ThreadPoolExecutor(self.workers) as pool, self.log.open("a") as f:
            futures = {}
            it = iter(todo.itertuples())
            def submit():
                for t in it:
                    futures[pool.submit(self.one, t.job_id, t.text)] = t.job_id
                    return True
                return False
            for _ in range(self.workers * 2):
                submit()
            n = 0
            while futures:
                for fut in as_completed(list(futures)):
                    futures.pop(fut)
                    rec = fut.result()
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    n += 1
                    self.tokens[0] += rec.get("input_tokens", 0)
                    self.tokens[1] += rec.get("output_tokens", 0)
                    self.spent = (self.tokens[0] * p_in + self.tokens[1] * p_out) / 1e6
                    if rec.get("answer") is not None:
                        self.done[rec["job_id"]] = rec
                    if n % 200 == 0:
                        print(f"  {n:,} done, ${self.spent:.2f} spent")
                    if self.spent >= self.max_cost and not stop:
                        stop = True
                        print(f"  reached --max-cost ${self.max_cost}; finishing the requests already sent")
                    if not stop:
                        submit()
                    break
        errors = len(todo) - sum(j in self.done for j in todo.job_id)
        print(f"sent {n:,} jobs: {self.tokens[0]:,} input and {self.tokens[1]:,} output tokens, "
              f"${self.spent:.3f}; {errors:,} without an answer (rerun to retry)")
        return {j: self.done[j] for j in jobs.job_id if j in self.done}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--model", choices=list(MODELS), default="haiku")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="low")
    ap.add_argument("--input", choices=["snippets", "full"], default="snippets")
    ap.add_argument("--test", type=int, default=0, help="number of jobs with a structured pay field to test on")
    ap.add_argument("--run", action="store_true", help="extract for the jobs with pay only in the text")
    ap.add_argument("--limit", type=int, default=0, help="with --run: only the first N jobs (random order)")
    ap.add_argument("--max-cost", type=float, default=5.0, help="stop when this call has spent this many US dollars")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2047)
    ap.add_argument("--dry-run", action="store_true", help="show what would be sent and the rough cost; no API call")
    args = ap.parse_args()
    if not args.test and not args.run:
        ap.error("choose --test N or --run")
    ana = args.data_dir / "analysis"
    snap = args.snapshot or sorted(p.name for p in ana.iterdir() if (p / "analysis_jobs.csv.gz").exists())[-1]
    out = args.data_dir.parent / "output" / "llm_pay" / snap
    out.mkdir(parents=True, exist_ok=True)
    model = MODELS[args.model]
    a = pd.read_csv(ana / snap / "analysis_jobs.csv.gz", low_memory=False)
    a = a[a.in_main_sample]

    if args.test:
        tag = f"test_{args.model}_{args.input}_{PROMPT_VERSION}"
        s = a[(a.pay_status == "structured_usable") & a.ats.isin(["ashby", "lever"])].copy()
        s["snip"] = [salary_snippets(t) for t in s.description_text.fillna("")]
        s = s[s.snip.str.len() > 0].sample(frac=1, random_state=args.seed).head(args.test)
        s["text"] = s.snip if args.input == "snippets" else s.description_text
    else:
        tag = f"run_{args.model}_{args.input}_{PROMPT_VERSION}"
        s = a[a.pay_status == "text_only_not_extracted"].copy()
        s["snip"] = s.salary_snippets.fillna("")
        s["text"] = s.snip if args.input == "snippets" else s.description_text.fillna("")
        s = s[s.text.str.len() > 0].sample(frac=1, random_state=args.seed)
        if args.limit:
            s = s.head(args.limit)

    chars = s.text.str.len().sum()
    p_in, p_out = PRICE_PER_MTOK[model]
    est_in = chars / 3.2 + len(s) * 520      # text + instructions and schema, rough
    est_out = len(s) * 250                   # answer + a little thinking, rough
    print(f"{len(s):,} jobs, {chars:,} characters. Rough cost with {model}: "
          f"${(est_in * p_in + est_out * p_out) / 1e6:.2f} (a guess; the real number is printed after the run)")
    if args.dry_run:
        print("\nExample of what is sent:\n" + s.text.iloc[0][:600])
        return

    runner = Runner(model, out / f"{tag}.jsonl", args.max_cost, args.effort, args.workers)
    recs = runner.run(s[["job_id", "text"]])
    if not recs:
        last = [json.loads(x) for x in runner.log.read_text().splitlines()][-1]
        print("\nNo answers. Last error: " + last.get("error", "unknown"))
        print("Check that ANTHROPIC_API_KEY is set in this terminal (export ANTHROPIC_API_KEY=...).")
        return
    text_of = dict(zip(s.job_id, s.text))
    rows = pd.DataFrame([r for j, rec in recs.items() for r in to_rows(j, rec["answer"], text_of[j])])
    if rows.empty:
        rows = pd.DataFrame(columns=["job_id", "usable", "mid_annual", "min_annual", "max_annual", "evidence_ok"])
    llm = top_range(rows)
    n_ans = len(recs)
    print(f"\nanswers for {n_ans:,} jobs; {len(rows):,} amounts or ranges, {int(rows.usable.sum()):,} usable; "
          f"quote found in the text for {rows.evidence_ok.mean():.1%} of them")

    # the rules of 10 on the same text
    import importlib.util
    spec = importlib.util.spec_from_file_location("rules", Path(__file__).with_name("10_extract_text_pay.py"))
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    rr = rules.extract_frame(s.job_id, s.snip)
    rule = rules.per_job(rr)[["text_pay_min", "text_pay_max", "text_pay_mid"]]

    d = s[s.job_id.isin(recs)][["job_id", "ats", "company", "title", "pay_min", "pay_max", "pay_mid", "snip"]].copy()
    d = d.merge(llm.add_prefix("llm_"), left_on="job_id", right_index=True, how="left")
    d = d.merge(rule, left_on="job_id", right_index=True, how="left")
    d["llm_found"], d["rule_found"] = d.llm_mid_annual.notna(), d.text_pay_mid.notna()
    d["agree"] = np.where(d.llm_found & d.rule_found, (d.llm_mid_annual / d.text_pay_mid - 1).abs() <= 0.01,
                          d.llm_found == d.rule_found)

    if args.test:
        ranges = pd.read_csv(ana / snap / "analysis_ranges.csv.gz", low_memory=False)
        truth = ranges[ranges.usable].groupby("job_id").apply(
            lambda g: set(zip(g.min_annual.round(), g.max_annual.round())), include_groups=False)
        got = rows[rows.usable].groupby("job_id").apply(
            lambda g: set(zip(g.min_annual.round(), g.max_annual.round())), include_groups=False)
        rgot = rr[rr.usable].groupby("job_id").apply(
            lambda g: set(zip(g.min_annual.round(), g.max_annual.round())), include_groups=False)
        d["llm_exact"] = [bool(truth.get(i, set()) & got.get(i, set())) for i in d.job_id]
        d["rule_exact"] = [bool(truth.get(i, set()) & rgot.get(i, set())) for i in d.job_id]
        d["llm_mid_5pct"] = (d.llm_mid_annual / d.pay_mid - 1).abs() <= 0.05
        d["rule_mid_5pct"] = (d.text_pay_mid / d.pay_mid - 1).abs() <= 0.05
        d.to_csv(out / f"{tag}.csv", index=False)
        print(f"\nTest on {len(d):,} Ashby/Lever jobs with a structured pay field (text only was sent)")
        print(f"{'':28}{'model':>10}{'rules':>10}")
        print(f"{'found a usable base range':28}{d.llm_found.sum():>10}{d.rule_found.sum():>10}")
        print(f"{'  one range = structured':28}{d.llm_exact.sum():>10}{d.rule_exact.sum():>10}")
        print(f"{'  midpoint within 5%':28}{d.llm_mid_5pct.sum():>10}{d.rule_mid_5pct.sum():>10}")
        print(f"model and rules agree on {d.agree.mean():.1%} of the jobs")
        print("Note: many of these ads state no base pay in the text, and in some the text and the "
              "structured field really differ. Read the rows in the .csv where the two methods differ.")
        per_job = runner.spent / max(n_ans, 1) if runner.tokens[0] else np.nan
        if per_job == per_job:
            print(f"\nCost: ${per_job * 1000:.2f} per 1,000 jobs with this input; about ${per_job * 8575:.2f} "
                  f"for the 8,575 text-only jobs (their pay lines are of similar length)")
    else:
        rows.to_csv(ana / snap / "llm_pay_ranges.csv.gz", index=False)
        d.drop(columns=["pay_min", "pay_max", "pay_mid"]).to_csv(out / f"{tag}_vs_rules.csv", index=False)
        print(f"\nModel found a usable base range for {d.llm_found.sum():,} jobs, the rules for {d.rule_found.sum():,}")
        print(f"both found one: {(d.llm_found & d.rule_found).sum():,}; same midpoint (within 1%): "
              f"{(d.llm_found & d.rule_found & d.agree).sum():,}")
        print(f"only the model: {(d.llm_found & ~d.rule_found).sum():,}; only the rules: "
              f"{(~d.llm_found & d.rule_found).sum():,}; neither: {(~d.llm_found & ~d.rule_found).sum():,}")
        print(f"jobs to check by hand (the two methods differ): {(~d.agree).sum():,} -> {tag}_vs_rules.csv")
    print(f"\nFiles in {out}/")


if __name__ == "__main__":
    main()
