# Posted pay ranges in job ads

Final project for APSTA-GE 2047 (Messy Data and Machine Learning, NYU, Fall 2026). This pipeline collects job postings from the public job-board APIs of Greenhouse, Lever and Ashby, including the structured pay-range fields those systems expose, builds an analysis dataset of US jobs in four role groups, and analyzes salary midpoints, range widths, and within-posting regional pay differences.

The collection scripts (01-03, 05, 06) need Python 3.9 or newer and only the standard library. The later scripts need the packages in `requirements.txt` (`pip install -r requirements.txt`). The data are not in this repository: the scripts create the `data/` and `output/` folders.

## Layout

```
code/
  ats_common.py              shared helpers: endpoints, HTTP with retries, HTML-to-text, regexes
  01_build_company_list.py   sampling frame of candidate boards (Wayback CDX, GitHub lists, manual seeds)
  02_fetch_boards.py         one snapshot: one API request per board, raw JSON saved untouched
  03_flatten_snapshot.py     raw snapshot -> CSV tables
  04_build_jobs.py           job master table: unique US jobs in the four role groups, with screening flags
  05_fetch_workday.py        extra source: data-role postings from Workday career sites (not used in the results)
  06_flatten_workday.py      Workday snapshot -> same columns as data_postings (not used in the results)
  07_build_analysis_dataset.py  jobs + structured pay + title/text features in one table
  08_q1_midpoint_models.py   Question 1: OLS, lasso / elastic net and boosted trees on log(midpoint)
  09_q2_range_width.py       Question 2: salary range width and wide-range models
  10_q3_regional_gaps.py     Question 3: regional midpoint differences within postings and levels
  11_extract_text_pay.py     pay ranges read from the ad text with rules (no language model)
  12_llm_extract_pay.py      the same with the Claude API (not used for the results)
  13_make_report_assets.py   result CSVs -> LaTeX tables and figures for the report
data/                        created by the scripts; NOT part of the course submission
  companies/candidates.csv   ats, slug, sources, built_on
  companies/raw/             Wayback and GitHub responses the frame was built from
  companies/seeds_manual.csv optional boards added by hand (columns: ats,slug)
  raw/<snapshot>/<ats>/<slug>.json.gz   raw API responses
  raw/<snapshot>/manifest.csv           status of every request (200 / 404 / error)
  processed/<snapshot>/                 flattened tables (below)
```

## Running it

```bash
python3 code/01_build_company_list.py      # a few minutes; reuses data/companies/raw on re-runs
python3 code/02_fetch_boards.py --limit 5  # smoke test: 5 boards per ATS
python3 code/02_fetch_boards.py            # full snapshot named after today's date
python3 code/03_flatten_snapshot.py        # latest snapshot -> data/processed/<snapshot>/
python3 code/04_build_jobs.py              # needs pandas; writes jobs.csv.gz, jobs_screening.csv.gz, sample_flow.csv
python3 code/07_build_analysis_dataset.py  # writes data/analysis/<snapshot>/
python3 code/08_q1_midpoint_models.py      # writes output/q1/<snapshot>/
python3 code/11_extract_text_pay.py        # writes data/analysis/<snapshot>/text_pay_*.csv
```

For Q2 and Q3, use the shared analysis handoff ZIP containing the finalized job table and domestic regional bands. Both commands take an input path and an output directory.

```bash
python3 code/09_q2_range_width.py handoff.zip output/q2
python3 code/10_q3_regional_gaps.py handoff.zip output/q3
```

When the ZIP is extracted to `data/analysis/2026-12-09-team/` (see below), the same commands work with
`data/analysis/2026-12-09-team/analysis_jobs_preview.csv` and `data/analysis/2026-12-09-team/q3_domestic.csv`.

Q2 also accepts the extracted `analysis_jobs_preview.csv`. It measures width as the upper bound divided by the lower bound and defines a wide range as a ratio of at least 1.5. Q3 also accepts `q3_domestic.csv`. It compares annual base salary midpoints across U.S. regions within the same posting and level, averaging level-specific gaps for postings with multiple levels. Each script produces CSV tables and a PDF figure.

A full snapshot of the ~15,600 candidate boards takes about 2.5 hours and a few hundred MB, because each host gets at most 1 request/s. You can stop it with Ctrl-C at any point: re-running the same command skips the boards already saved and retries only the failures.

For later snapshots (for example one week on), fetch only the boards that had postings last time:

```bash
python3 code/02_fetch_boards.py --only-active-from 2026-11-08
python3 code/03_flatten_snapshot.py
```

## Output tables (`data/processed/<snapshot>/`)

| file | one row per | main columns |
|---|---|---|
| `postings.csv.gz` | posting, all roles | ats, slug, job_id, title, is_data_role, location_raw, locations_all, country_raw, workplace_type, published_at, has_struct_pay, n_pay_ranges, pay_struct_summary, has_money_in_text |
| `data_postings.csv.gz` | posting with a data-role title | everything above, plus pay_text, salary_snippets, description_text |
| `target_postings.csv.gz` | posting with a title in one of the four target role groups (data, computer science, quantitative finance, consulting / business analysis) | same columns as `data_postings`; a superset of it; input of `04_build_jobs.py` |
| `pay_ranges.csv.gz` | structured pay range, tier or component | tier_label, comp_type, min_value, max_value, currency, interval_raw, source |
| `boards.csv` | company board | n_postings, n_data_postings, n_struct_pay, n_data_struct_pay, n_data_money_in_text |

- **Join key:** (snapshot, ats, slug, job_id).
- **Booleans** are written as TRUE/FALSE, so both pandas and R `readr` read them as logicals.
- **Values are left raw on purpose** (titles, locations, pay labels, intervals). Cleaning them is part of the analysis.
- **`description_text`** is the posting body converted from HTML, with line breaks kept.
- **`pay_text`** is the text of the ATS's own pay module.
- **`salary_snippets`** holds candidate lines that mention pay, as compact input for regex or LLM extraction. These lines are not parsed salaries.
- **`is_data_role`** comes from a deliberately inclusive title filter (`DATA_ROLE_RE` in `ats_common.py`). Refine it during cleaning.

## API notes (checked 2026-11-07)

- **Greenhouse:** `pay_input_ranges` is returned only with `pay_transparency=true`. Amounts are in cents; `pay_ranges.csv.gz` divides them by 100. `content` is HTML-escaped. Range titles are often zone labels, such as "Zone 1 (Menlo Park, CA; New York, NY; ...)". Non-USD currencies occur.
- **Lever:** `salaryRange` has fields {min, max, currency, interval}. Intervals include `per-year-salary`, `per-hour-wage` and `bi-week-salary`. Slugs are case-sensitive.
- **Ashby:** `compensationTiers` (for example "SF/NY", "Nationwide", "Canada") contain components of type Salary, EquityCashValue, Bonus or Commission. Intervals look like "1 YEAR" or "1 HOUR".
- **All three:** an unknown slug returns 404, and 02 records these in the manifest.

## Sampling frame and known limitations

- **Coverage:** the frame is the boards whose root URL the Wayback Machine archived since 2025, plus the SimplifyJobs GitHub lists and any manual seeds. Boards that were never archived are missing, and archived boards lean toward better-known companies.
- **Which employers:** only companies that use these three ATS are covered. Large employers on Workday or in-house career sites are not, and EU-hosted boards are skipped.
- **API vs. careers site:** what the API returns can differ from what a company's own careers site shows, so spot-check a sample of pages.

## Etiquette

- **Request rate:** there is one worker per host, at most 1 request/s per host, and retries back off on 429/5xx errors. Requests carry a descriptive User-Agent.
- **Caching:** raw responses are cached, so each board is requested once per snapshot.
- **Sharing:** do not redistribute the raw data. It is excluded from the course submission.

The collection code was written with an AI coding assistant (Claude). See the technical appendix for how it was used and checked.

## Job master table (`04_build_jobs.py`)

`jobs.csv.gz` has one row per unique US posting whose title falls in one of the four target role groups (data, computer science, quantitative finance, consulting / business analysis; scope widened on 2026-12-09 from data roles only). It is the table every analysis starts from; pay ranges extracted later join to it on `job_id` (`<ats>:<slug>:<ats_job_id>`). Nothing is decided silently: `jobs_screening.csv.gz` lists every target-title posting with the reason it was kept or dropped, and `sample_flow.csv` has the counts for the sample flow chart.

| column | meaning |
|---|---|
| `us_class` | `us` or `us_multi_country` (US and non-US places in one posting). Non-US and unclear locations are dropped. |
| `role_group` | `data`, `cs`, `quant_finance` or `consulting_analysis` |
| `role_family` | title-based family inside the group (rules: `ROLE_FAMILIES` in `ats_common.py`, first match wins). data: data_science, ml_ai, analytics, research_scientist, data_engineering, economist, other_data; cs: software_engineering, infra_security; quant_finance; consulting_analysis: finance_analysis, business_analysis, consulting, strategy_operations |
| `role_scope` | `borderline` when the title's main function looks non-technical (sales, recruiting, support, program management...), else `core` |
| `is_intern`, `is_manager`, `title_nontech_flag`, `is_remote_any` | flags from the title, employment type and location |
| `n_postings_merged` | how many identical postings (same board, title and text) were merged into this row |
| `pay_source` | `structured`, `text_only` or `none`: where pay information is before extraction |
| `in_main_sample` | US, core scope, not an internship - all four groups |
| `in_broad_sample` | US, core or borderline scope, not an internship |

All rules are regular expressions at the top of the script and are deliberately simple. Known limits: postings whose only location is "Remote" are dropped as unclear; two-letter codes such as ", CA" are ambiguous and only count as US when no non-US place is named.

Snapshot 2026-12-09: 15,578 boards requested, 8,631 with postings, 268,980 postings, 53,621 titles in the four target groups, 28,163 unique US jobs, 26,339 in the main sample (3,931 companies): cs 16,022, data 5,043, consulting_analysis 4,819, quant_finance 455. In the main sample 12,646 jobs have usable structured pay numbers and 8,575 state pay only in the text.

The title rules for the cs, quant_finance and consulting_analysis groups were checked only by reading random samples of titles. Known noise: "analyst" and "consultant" titles from unrelated fields (compliance, security clearance work, SAP implementation), commercial "portfolio manager" titles in quant_finance, and hardware-adjacent "systems engineer" titles in cs.

## Workday (extra source, `05_fetch_workday.py` and `06_flatten_workday.py`)

Workday is not used in this project. It limited our requests when we tested it, and we did not get usable data. The two scripts are kept as a record of what we tried; no other script needs them.

`data/companies/workday_sites.csv` lists 2,570 Workday career sites found in public GitHub new-grad/internship job lists and in the Common Crawl index CC-MAIN-2026-47 (sources kept in `data/companies/raw/workday_*`). Workday has no bulk endpoint, so the script searches each site for data-role keywords and downloads only postings whose title passes the title filter: Workday rows are a keyword-search sample, not a census, and have no structured pay fields.

Workday rate-limits by client address and does not publish the limit. During testing on 2026-12-09 it started answering every request with HTTP 429. The script therefore uses one client, 4 seconds between requests, and stops after 12 consecutive 429 responses; re-run to resume. No full Workday snapshot was collected.

## Analysis dataset (`07_build_analysis_dataset.py`)

`data/analysis/<snapshot>/analysis_jobs.csv.gz` is one row per job of `jobs.csv.gz` with pay columns, features and the posting text; `analysis_jobs_preview.csv` is the same without the long text (opens in Excel); `analysis_ranges.csv.gz` is one row per cleaned pay range, for postings with several pay zones.

The pay columns currently come only from the platforms' structured pay fields (`pay_status == "structured_usable"`). Jobs with `pay_status == "text_only_not_extracted"` state pay in the description but have no numbers until the text extraction is done. For a job with several usable ranges, `pay_min`/`pay_max`/`pay_mid` describe the range with the highest midpoint. `level`, `state`, `metro`, `yoe_min`, `skill_*` and `edu_*` are simple regular-expression features defined at the top of the script; treat them as a first version and spot-check them.

## Question 1 models (`08_q1_midpoint_models.py`)

```
python3 code/08_q1_midpoint_models.py                 # main sample (four role groups), about 5 minutes
python3 code/08_q1_midpoint_models.py --no-text       # skip the TF-IDF models, under 1 minute
```

Outcome: log of the posted midpoint, for main-sample jobs with a usable structured base-pay range. Tables and figures go to `output/q1/<snapshot>/`. The script fits OLS with company-clustered standard errors (with and without company effects), lasso and elastic net on the same variables plus TF-IDF of the description, and gradient-boosted trees; all are compared with company-grouped 5-fold cross-validation. Details and the leakage guards are in the script's docstring.

Known limits: the pay numbers come only from structured fields until the text extraction is merged; `level`, `yoe_min` and `skill_*` are unvalidated regular-expression features; titles with no level word form their own category (`unstated`); a few company names (for example "anthropic", "openai") pass the many-companies word filter because other employers mention them, so some lasso words stand for an employer and not for a skill.

## Pay from the ad text (`11_extract_text_pay.py`)

About a third of the main-sample jobs state pay only in the ad text. This script reads those ranges with
regular expressions; no language model is used, so the result is the same on every run.

```bash
python3 code/11_extract_text_pay.py      # about 1 minute
```

It works on `salary_snippets` (the lines of the ad that mention pay). In each line it finds ranges and
single amounts, then decides the pay period, the currency and the pay type (base pay, bonus/equity, or
total compensation) from the words next to the amount. The cleaning rules are the same as for structured
pay: base pay, US dollars, yearly amount between 20,000 and 1,500,000. Ranges with max/min above 4 and
one-sided amounts ("up to $200,000") are not used. The docstring of the script lists all rules.

Outputs:

| File | Content |
|---|---|
| `data/analysis/<snapshot>/text_pay_ranges.csv.gz` | one row per amount or range found, with the matched text and why it is usable or not |
| `data/analysis/<snapshot>/text_pay_jobs.csv` | one row per job: `text_pay_status`, `text_pay_min`, `text_pay_max`, `text_multi_kind` |
| `output/text_pay/<snapshot>/check_against_structured.csv` | the rules run on the description of jobs that also have a structured pay field |
| `output/text_pay/<snapshot>/handcheck_sample.csv` | 100 random text-only jobs with empty columns for a check by hand |

Snapshot 2026-12-09, main sample: 7,295 of 8,575 text-only jobs get a usable range (85%). 745 have no pay
line, 73 have a pay line with no amount, and 462 have amounts that are not usable (bonus, other currency,
one-sided).

Check against structured pay: for ads with one range in the text, the rule result is exactly the
structured range in 98% of 6,152 jobs. Most of these are Greenhouse ads, where the description shows the
structured range itself, so this is an easy test. On Ashby and Lever, where the text is written
separately, the midpoint is within 5% for 91% and 89% of the jobs; some of the differences are ads whose
text and structured field really disagree. Ads that list ranges for several levels are the weak point
(about half agree); they are 5% of the extracted jobs and are flagged in `text_multi_kind`.

Not done yet: the hand check of `handcheck_sample.csv`. These ranges are not used in the models; they are
a second check of the language-model ranges below.

## Pay from the ad text with a language model (team table)

The [Gemini salary extraction notebook](code/14_gemini_salary_extraction.ipynb) runs the team's Colab workflow on Vertex AI. It extracts salary bands from job descriptions, compares text-only readings against hidden platform pay fields, and identifies comparable U.S. regions within multi-band postings.

**Run in Colab**

1. Open the notebook in Colab. Use a Google account with Vertex AI access and billing enabled for the configured project. The notebook uses Colab authentication with `ADC_FILE = None`. API calls are billed to `PROJECT_ID`.
2. Mount Drive and place the team snapshot `2026-12-09.zip` in `MyDrive/mdml_salary_20261209/`, or upload it when prompted. To reproduce the selected jobs, place the original `task_manifest_5915.csv` in the same folder. A copy is included in the team's `results_5915.zip`. If the manifest is missing, the full-run selection cell requires an existing `gemini_checkpoint.jsonl` to retain previously processed jobs before sampling more.
3. Set `PILOT = True` for three tasks of each type, or use `PILOT = False` for the fixed roster of 298 blind checks, 4,632 text extractions and 985 geographic classifications. Run the cells in order. Progress is saved in Drive so an interrupted run can resume.
4. The full run writes `results_5915.zip`. Use `additional_jobs.csv` for usable job-level salary additions, `q3_domestic.csv` for regional comparisons, and `band_evidence.csv`, `task_status.csv` and the blind comparison tables to check the results. Join postings by `job_id`.

The merged team table is kept locally in `data/analysis/2026-12-09-team/`.

- 4,632 of the 8,575 text-only jobs were sent to the model: 3,506 got a usable range
  (`pay_status = text_usable`), 1,006 had no usable range, 120 answers failed the checks.
- The other 3,943 text-only jobs were not sent and are left out, so the table has 22,396 jobs. The share
  sent is not the same on each platform (Ashby all, Greenhouse about half, Lever few).
- Jobs with a usable range: 16,152 (12,646 structured and 3,506 from the text).
- For 3,482 jobs both the model and the rules of script 11 found a usable range; the two ranges are
  exactly the same in 99.1% of them.

```bash
python3 code/08_q1_midpoint_models.py --snapshot 2026-12-09-team
python3 code/13_make_report_assets.py --snapshot 2026-12-09-team
```

With this table the Q1 model has one more control, `pay_from_text` (1 when the range comes from the ad
text). `12_llm_extract_pay.py` is a script for the same task with the Claude API (it needs the environment
variable `ANTHROPIC_API_KEY`). It was written and tested without real API calls and was not used for the
results.

## Report files (`report/`)

```
python3 code/13_make_report_assets.py    # result CSVs -> report/tables/*.tex, figures -> report/figures/
cd report && latexmk -pdf technical_appendix.tex executive_summary.tex
```

`report/preamble.tex` holds the shared formatting. The tables in `report/tables/` are generated: re-run the script after re-running a model and do not edit them by hand.
