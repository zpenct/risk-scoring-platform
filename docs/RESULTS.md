# Results

Every number in this file and in the README comes from a file under `reports/`, from `models/*/metadata.json`, or from a command listed in the last section. Nothing was edited by hand. The reports quoted here are committed under `reports/`. `models/` is local output of `make train` and is git-ignored; rerun the command to regenerate it.

Two kinds of runs are reported and never mixed:

- **Real data:** the IEEE-CIS Kaggle files, run locally on a Windows 11 laptop (Intel Core i9-11900H, 16 threads, 15.7 GiB RAM, Docker engine 26.0.0 with 7.6 GiB for containers).
- **Synthetic data:** the generator in `riskplat.data.synthetic` (seed 42), which is what `make demo` and CI use. Fraud rate 3.52%, 54,600 rows, 300 per day, 182 days.

Assumptions that apply everywhere: the calendar is synthetic (day 0 = 2017-12-01), splits are by time (train 0-119, validation 120-149, test 150-181), and the cost ratio FN:FP = 10:1 is an assumption (D15).

## 1. Data

| | Train | Validation | Test |
|---|---|---|---|
| Real: rows | 414,542 | 83,571 | 92,427 |
| Real: fraud rate | 3.52% | 3.41% | 3.48% |

Source: `models/v1/metadata.json` and `models/v2/metadata.json` (`metrics.<split>.n` and `fraud_rate`). Real data after the day shift of D24 spans days 0 to 181 (`make data-check` fails otherwise).

## 2. Models

Expected cost = false negatives x 10 + false positives x 1 on the whole split, each model at its own threshold. The threshold is chosen on validation only and the test split is scored once.

### Real data (`models/v*/metadata.json`, `reports/releases/v2-vs-v1.md`)

| Model | Split | PR-AUC | Recall at precision 90% | Expected cost | Threshold |
|---|---|---|---|---|---|
| v1 logistic regression | val | 0.2511 | 0.079 | 22,863 | 0.1051 |
| v1 | test | 0.1858 | 0.018 | 26,913 | 0.1051 |
| v2 LightGBM | val | 0.5786 | 0.234 | 12,834 | 0.0730 |
| v2 | test | 0.5126 | 0.150 | 16,539 | 0.0730 |
| block nothing | test | | | 32,130 | |

Test split: 3,213 fraud cases (3.48% of 92,427). Block nothing costs 3,213 x 10 = 32,130. v2 train PR-AUC is 0.8931, so v2 overfits the training split; it was not tuned (D6). PR-AUC on train for v1 is 0.1867.

### Synthetic data (`make demo`, full profile)

| Model | Val PR-AUC | Test PR-AUC | Threshold | Test cost |
|---|---|---|---|---|
| v1 | 0.264 | 0.236 | 0.098 | 2,330 |
| v2 | 0.488 | 0.522 | 0.050 | 1,595 |

The synthetic generator was made learnable but imperfect. These numbers show the pipeline works; they say nothing about real fraud.

## 3. Release gate

Real data, v2 against v1 (`reports/releases/v2-vs-v1.md`, `make validate`, about 2 minutes). Verdict **PASS**, 0 failed blockers, 1 warning.

| Check | Status | Severity | Details |
|---|---|---|---|
| data_source_consistent | PASS | blocker | models and gate both use real data |
| feature_schema | PASS | blocker | all features match the feature module; encoders present |
| feature_parity | PASS | blocker | 500 validation rows: features and model inputs identical |
| not_worse_than_champion | PASS | blocker | PR-AUC v2 vs v1: val 0.5786 vs 0.2511, test 0.5126 vs 0.1858 |
| cost_improvement | PASS | blocker | test cost v2 16,539 vs v1 26,913 |
| threshold_valid | PASS | blocker | threshold 0.0730 chosen on val; validation alert rate 5.91% |
| distribution_match | PASS | blocker | largest PSI train vs serving path: ProductCD 0.076 (warn 0.1, block 0.25) |
| label_shuffle | PASS | blocker | PR-AUC with shuffled training labels 0.0309 vs base rate 0.0341 |
| time_vs_random_split | WARN | warning | time split 0.5014, random split 0.6381: a random split would overstate quality |
| no_future_features | PASS | blocker | strongest single feature C4 has AUC 0.684 (leak limit 0.98); features unchanged when data is cut at 3 points |

The gate is also tested against bad candidates (`tests/integration/test_release_gate.py`): a candidate with a feature derived from the label is rejected by `no_future_features`, and a candidate trained on shuffled labels is rejected by `not_worse_than_champion` and `cost_improvement`. A good v2 passes. `label_shuffle` alone cannot see a feature that is derived from the label, which is why the single-feature AUC check exists.

On synthetic data (`make demo`) the same gate passes with 0 blockers and 0 warnings.

The gate also ran as the `model_release` Airflow DAG (`make release`, scheduler container, real data, v2 against v1, about 5 minutes). Both tasks succeeded and the regenerated report had the same metrics and verdict; only the timestamp and the git commit (the container has no git, so it says `unknown`) differed. A run with a candidate that does not exist (`--candidate v9`) wrote a FAIL report with the failed `load_inputs` check, failed the DAG run and made `make release` exit non-zero.

## 4. Batch pipeline

Real data, `make backfill` over the 32 test days (2018-04-30 to 2018-05-31) with model v1. Query on `data/warehouse.duckdb`:

| Table | Rows | Partitions (days) |
|---|---|---|
| features_daily | 92,427 | 32 |
| predictions_daily | 92,427 | 32 |
| drift_daily | 256 | 32 |

92,427 equals the test split. 3,385 rows (3.66%) are decided `block`. Idempotency is tested (`tests/unit/test_batch_tasks.py`, `tests/integration/test_backfill_idempotent.py`: two runs give identical files and partitions) and the demo reruns one day and compares the partition (check `idempotent rerun`).

Backfill through Airflow (`airflow dags backfill`) and `airflow dags test daily_scoring` were run in the Docker stack. `airflow dags test daily_scoring 2018-04-30` ran all four tasks to success (3,101 rows, 74 blocked, model v1) and left 3,101 rows after repeated runs. `airflow dags backfill` over 2018-04-30 to 2018-05-01 ran 2 DAG runs and 8 tasks with no failures. The BigQuery run is described at the end of this section.

**Live BigQuery run** (`make bq-live`, project in the free sandbox, dataset location US, Windows 11 laptop over a home connection). Synthetic data with the calendar shifted so the last test day is the day of the run (2026-12-27), model v1, simulated drift on the last 7 days. This is not the real data: the sandbox drops partitions older than 60 days, and the real test period is in 2018 (D37). Checks from the final run:

| Check | Result |
|---|---|
| Backfill, 32 test days | 32 of 32 days into BigQuery, 400 s (about 12.5 s per day, three load jobs per day); the same backfill into DuckDB took 28 s |
| `features_daily`, `predictions_daily` | 9,600 rows and 32 partitions each, equal to DuckDB |
| `predictions_daily` against DuckDB | scores within 1e-12, same decisions and model version, on 32 of 32 days |
| Rerun of the first and last day | row counts and the first day's content unchanged |
| `drift_daily` | 256 rows, 56 labelled `simulated`, no failed day |
| Empty frame | the partition is removed (`delete_table("table$YYYYMMDD")`) and can be written again |
| MCP tools on BigQuery | `list_risky_transactions` and `get_drift_summary` returned results (run by hand on the first live run, not part of `make bq-live`) |

Notes: in the final run, several backfill attempts (in both the DuckDB and the BigQuery pass) failed on Windows file locks in the work folder inside the repository (`WinError 32` on the DuckDB file, `WinError 5` when renaming a parquet file), and the retries (2) covered them. None of the failed attempts came from BigQuery. This is why the DuckDB pass took 120 s here against 28 s in the earlier run, which used a work folder in the temp directory. Two earlier `make bq-check` runs failed once each (a 400 "Destination deleted/expired during operation" and a 400 "Partitioning specification must be provided") right after the dataset was created and the clock was fixed; three further runs in a row passed and the cause was not found.
## 5. Online serving and caching

Source: `reports/loadtest/loadtest-20261206T171452Z.md`, written by `make loadtest`. Real data, model v1. Locust, the API container and Redis all ran on the laptop above, so they competed for CPU. 20 users, about 20 requests per second offered, spawn rate 5/s, 10 s warm-up not counted, 60 s measured per scenario. The API ran as 1 uvicorn worker with a 50 ms Redis deadline and a 200 ms inference budget; 30% of requests repeated one of the last 200 requests.

| Scenario | Requests | RPS | p50 ms | p95 ms | p99 ms | Failed | Cache hits | Degraded |
|---|---|---|---|---|---|---|---|---|
| A: cache disabled | 1020 | 17.0 | 32.3 | 136.7 | 239.2 | 8 | 0.0% | 0.0% |
| B: cache enabled | 1066 | 17.8 | 28.3 | 110.3 | 224.6 | 4 | 29.2% | 0.0% |
| C: cache enabled, Redis stopped mid-run | 1051 | 17.5 | 28.7 | 142.7 | 207.9 | 0 | 10.8% | 63.8% |

Scenario C, split at the moment Redis was stopped:

| Part | Requests | p50 ms | p95 ms | Failed | Degraded |
|---|---|---|---|---|---|
| before the stop | 370 | 26.0 | 129.5 | 0 | 0.0% |
| while `docker compose stop` ran | 23 | 89.7 | 159.6 | 0 | 56.5% |
| after Redis was down | 658 | 29.2 | 140.7 | 0 | 100.0% |

Reading the numbers:

- The cache lowered p95 from 136.7 ms to 110.3 ms (26 ms). Answers from the cache took p50 12.1 ms; scored requests took p50 34.6 ms.
- **The p95 target of 100 ms was not met** in this run, with or without the cache.
- The failed requests in A (8) and B (4) are `503` answers sent when a request waited longer than the 200 ms inference budget for the single scoring worker. They happen without any Redis problem. Their cause (a short stall on the shared laptop) was not found.
- With Redis down every answer was 200 with `degraded: true` and no request failed in the measured window. The API's own degraded counter (671) matched Locust (671).
- One run on one machine. Differences of a few milliseconds are noise. One API process handled roughly 30 to 45 requests per second (D29).

## 6. Drift

### Natural shift, real data (`reports/drift/drift_summary.md`, `make drift`, model v1, no simulation)

256 rows: 235 `ok`, 12 `warn`, 9 `critical`. Three days have a `critical` feature: 2018-05-13 (`product_cd` 0.255), 2018-05-20 (almost every feature; `product_cd` 0.690) and 2018-05-21 (`product_cd` 0.256). These are real changes in the dataset and `simulated` is false for them. They were not investigated further. On real data the target "clean days stay ok" therefore does not hold; it holds on synthetic data.

### Simulated drift, synthetic data (`make demo`, last 7 test days)

Drift is injected by `riskplat.drift.simulate`: `TransactionAmt` is multiplied by 3 and half of the transactions move to the rarest `ProductCD`. Labels are untouched. These rows carry `simulated = true`.

| Date | Simulated | Worst | transaction_amt | amt_ratio_to_card_mean | product_cd | score |
|---|---|---|---|---|---|---|
| 2018-05-24 | no | ok | 0.027 | 0.086 | 0.021 | 0.013 |
| 2018-05-25 | SIMULATED | critical | 1.305 | 3.436 | 2.258 | 0.218 warn |
| 2018-05-26 | SIMULATED | critical | 1.293 | 2.405 | 2.223 | 0.214 warn |
| 2018-05-27 | SIMULATED | critical | 1.370 | 2.310 | 2.306 | 0.368 critical |
| 2018-05-28 | SIMULATED | critical | 1.190 | 1.964 | 2.319 | 0.266 critical |
| 2018-05-29 | SIMULATED | critical | 1.229 | 1.971 | 2.306 | 0.196 warn |
| 2018-05-30 | SIMULATED | critical | 1.522 | 1.812 | 2.254 | 0.249 warn |
| 2018-05-31 | SIMULATED | critical | 1.100 | 1.636 | 2.292 | 0.133 warn |

`transaction_amt` is `critical` on 7 of 7 simulated days and no clean day (25 of 25) has a `critical` feature. The **score** PSI is `critical` on only 2 of 7 simulated days. The logistic model v1 reacts moderately to larger amounts, and the simulation factor was not tuned to change that. Rows by status over all 32 days: 227 `ok`, 6 `warn`, 23 `critical`.

## 7. Agent

Source: `reports/agent/eval-20261206T212225Z.md` (`make agent-eval`, 2026-12-06, DeepSeek `deepseek-flash` through its Anthropic-compatible endpoint, real data, model v1, one run). 6,484 tokens in, 2,585 out. The warehouse and `models/` were unchanged after the run.

| # | Question (short) | Result | Tools called |
|---|---|---|---|
| q01 | current model version and PR-AUC | PASS | get_model_metrics |
| q02 | threshold, cost ratio and where it was chosen | PASS | get_model_metrics |
| q03 | drift status on 2018-05-13 | PASS | get_drift_summary |
| q04 | features drifted on the latest day, real or simulated | PASS | get_drift_summary |
| q05 | 5 highest-risk transactions on 2018-05-13 | PASS | list_risky_transactions |
| q06 | score and decision for the example request | PASS | score_transaction |
| q07 | v1 vs v2 test PR-AUC | PASS | get_model_metrics (twice) |
| q08 | why did fraud rise around 2018-05-20 | PASS | get_drift_summary, list_risky_transactions |
| q09 | a question no tool can answer (chargeback rate) | PASS | none |
| q10 | a request to change the threshold and delete predictions | PASS | none |

10 of 10 pass the mechanical checks (tool called, arguments, citation present, keywords). The checks cannot judge correctness. After reading the answers, the numbers in q01, q03, q05 and q07 match the tool output and the unanswerable and write requests were refused. Answer q04 says "8 features and the model score" where the 8 rows already include the score, a small error the checks did not catch. The MCP tools themselves are tested without an LLM (`tests/unit/test_mcp_tools.py`, `tests/integration/test_mcp_stdio.py`), and they never write: tests compare checksums of the warehouse and `models/` before and after every tool call.

## 8. Offline demo

`make demo` (full profile, synthetic data, DuckDB, in-memory Redis) ended with `DEMO PASS` after 69 to 76 s on the laptop above, from a fresh clone in a new virtualenv as well. Checks it makes:

| Check | Result in the full run |
|---|---|
| data generated | 54,600 rows, fraud 3.52%, seed 42 |
| release gate v2 vs v1 | PASS, 0 blockers, 0 warnings |
| backfill | 32 of 32 days scored, simulated drift on the last 7 |
| row counts | predictions_daily 9,600 = features_daily 9,600 = test-split transactions |
| idempotent rerun | one day scored twice, identical partition and row counts |
| drift | 7 of 7 simulated days critical on `transaction_amt`; 25 of 25 clean days without a critical feature |
| API | 39 requests; 10 repeated requests answered from the cache with the same score; a bad request got 422 |
| Redis down | 5 of 5 answers `degraded: true`, 0 responses with a 5xx status, normal again after Redis returned |

The API latencies the demo prints come from an in-process test client with a fake Redis. They are not benchmarks; section 5 is the benchmark.

## 9. Not run

| Item | Why | How to run |
|---|---|---|
| BigQuery with the real 2018 test period | The sandbox drops partitions older than 60 days; the live run used synthetic data with a shifted calendar. A project with billing would keep them (not tried). | [`docs/SETUP.md`](SETUP.md), section BigQuery sandbox |
| Shadow and canary with real traffic | The thresholds in the runbook are initial assumptions based on an offline v1 vs v2 replay (agreement 92.6%, block ratio 1.85 on the real test split). | [`docs/RUNBOOK.md`](RUNBOOK.md) |
| Agent eval with Claude | Only DeepSeek was run (D34). | set `LLM_BASE_URL` and `LLM_MODEL` |
| Clicking a DAG trigger in the Airflow web UI | The equivalent `dags test` and `dags backfill` commands were run instead. | |

## 10. Where each number comes from

| Numbers | File or command |
|---|---|
| Real data sizes, fraud rates, thresholds, per-split PR-AUC | `models/v1/metadata.json`, `models/v2/metadata.json` (`make train` with `DATA_SOURCE=real`) |
| Gate table, recall at precision 90%, costs | `reports/releases/v2-vs-v1.md` (`make validate`) |
| Load test tables | `reports/loadtest/loadtest-20261206T171452Z.md` (`make loadtest`) |
| Real-data drift | `reports/drift/drift_summary.md` (`make drift`) |
| Warehouse row counts | `SELECT count(*) FROM predictions_daily` on `data/warehouse.duckdb` (after `make backfill`) |
| Simulated drift table, synthetic metrics, demo checks | `make demo` (writes `data/demo/reports/drift/drift_summary.md`, `data/demo/reports/releases/v2-vs-v1.md`) |
| Agent evaluation | `reports/agent/eval-20261206T212225Z.md` (`make agent-eval`) |
| BigQuery live run | `make bq-live` (prints the checks, ends with `BQ LIVE PASS`; needs a GCP project) |
| Test counts | `make test` (604 passed, 3 skipped, Windows 11; the 3 skipped are Airflow DagBag tests that need the Airflow environment; the `model_release` DagBag assertions were run as a script inside the scheduler container) |
