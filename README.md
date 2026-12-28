# Risk Scoring Platform

A fraud risk scoring platform built on the public IEEE-CIS Fraud dataset. It scores card transactions in two ways and puts the checks around the model that a production team would want: a release gate, drift monitoring, a rollout with rollback, and a read-only analyst agent. The point of the repo is platform engineering, not model accuracy.

- **Batch:** an Airflow pipeline builds features, scores one day, and publishes to a warehouse (DuckDB by default, BigQuery sandbox opt-in). Every task overwrites its date partition, so re-running a date gives the same result.
- **Online:** a FastAPI service with a Redis response cache, a Redis card history, deadlines, and a degraded answer instead of an error when Redis is down.
- **Release gate:** a candidate model is rejected if feature parity, champion comparison, threshold, distribution or leakage checks fail. Each run writes a Markdown report.
- **Drift and rollout:** daily PSI per feature and for the score, shadow then canary then full rollout, rollback by changing one file.
- **Agent:** an MCP server with four read-only tools and a small agent that must cite the tool output it used.

**Status.** `make test` passes offline (626 tests, 3 skipped Airflow DAG tests that only run inside the Airflow container). The BigQuery backend was also run live once against a free sandbox project (synthetic data, shifted calendar, see below). Details and every number below: [`docs/RESULTS.md`](docs/RESULTS.md).

## See it without running it

- **Results page:** <https://zpenct.github.io/risk-scoring-platform/>. One static page with the model comparison, the release gate report, the batch results, drift, the load test and the agent evaluation, built with `make site` from a local run on the real data ([`site/index.html`](site/index.html) in this repo).
- **Screenshots** of the local dashboard (`make ui`) and the API docs, real data, model v1:

| | |
|---|---|
| ![Overview](docs/img/dashboard-overview.png) | ![Models and release gate](docs/img/dashboard-models.png) |
| Overview: totals of the warehouse and how the parts connect | v1 against v2 on the time-based splits |
| ![Drift](docs/img/dashboard-drift.png) | ![Scoring playground](docs/img/dashboard-score.png) |
| Drift: PSI per feature and day (2018-05-20 is natural shift, not simulated) | The scoring API in process: a second payment of the same card sees one earlier payment |
| ![Agent](docs/img/dashboard-agent.png) | ![API docs](docs/img/api-docs.png) |
| The agent answers from a read-only tool and cites it (DeepSeek, one question) | `POST /score` in the FastAPI docs (`make serve`, then `/docs`) |

## Architecture

**Batch path** (Airflow, one run per day). Every task overwrites its date partition, so a rerun gives the same result.

```mermaid
graph LR
  A["raw or synthetic data"] --> B["build_features"]
  B --> C["batch_predict"]
  C --> D["publish_to_warehouse"]
  D --> E["quality_check"]
  D --> W["warehouse, one partition per day"]
  W --> F["drift_monitor"]
  F --> W
```

**Online path** (FastAPI). Redis problems give a degraded answer, never an error.

```mermaid
graph LR
  R["POST /score"] --> V["validate"]
  V --> H{"cache hit?"}
  H -->|yes| X["answer, cached"]
  H -->|no| Y["card history from Redis"]
  Y --> Z["features + model"]
  Z --> X2["answer, write cache"]
```

**Release path.** The gate must pass before a model is shadowed, canaried and promoted. Rollback is one file.

```mermaid
graph LR
  T["train v2"] --> G["release gate + report"]
  G --> S["shadow"]
  S --> K["canary 10%"]
  K --> P["CURRENT = v2"]
  P -.->|rollback| Q["CURRENT = v1"]
```

**Agent path** (read-only).

```mermaid
graph LR
  U["analyst question"] --> L["LLM agent"]
  L --> M["MCP server, 4 read-only tools"]
  M --> W["warehouse"]
  M --> MD["models/"]
```

Training, batch scoring and online scoring all import `riskplat.features`, so a feature has one definition (no train/serve skew). The release gate proves it by comparing the batch and online feature paths on 500 rows.

**Data and calendar.** IEEE-CIS has no real dates, only `TransactionDT` in seconds. The repo maps `day_index = TransactionDT // 86400` to a synthetic calendar starting 2017-12-01 (decision D3). Splits are by time: train days 0-119, validation 120-149, test 150-181. Random splits are never used for evaluation. The offline demo uses a synthetic generator with the same columns and about 3.5% fraud.

## Run it

Needs Python 3.12 and `make`. No GCP account, API key or Docker for the demo.

```powershell
git clone <repo> ; cd risk-scoring-platform
make setup        # creates .venv, installs the package with the dev and serving extras
make demo         # about 70 s on a laptop; ends with DEMO PASS or DEMO FAIL
```

`make demo` generates synthetic data, trains v1 and v2, runs the release gate, backfills the 32 test days with simulated drift, computes drift, and sends a scripted sample of requests to the API (in-process, in-memory Redis) to show a cache hit, a rejected request and the degraded path. It works in `data/demo/` and does not touch your `models/`, `data/` or Redis. `make demo DEMO_ARGS=--smoke` runs a 20-day version in about 20 s.

| Target | What it does |
|---|---|
| `make lint`, `make test` | ruff and pytest, offline |
| `make data-synth`, `make data-check` | generate synthetic data, validate the loaded data source |
| `make train`, `make validate` | train v1 and v2, run the release gate for v2 |
| `make release` | the same gate as the `model_release` Airflow DAG (needs `make up`) |
| `make backfill`, `make drift` | score the test days (Airflow if running, else a CLI loop), compute PSI |
| `make up`, `make down` | Docker Compose: Airflow, Postgres, Redis, API |
| `make serve`, `make loadtest` | run the API locally, run the Locust scenarios against the compose stack |
| `make mcp`, `make agent`, `make agent-eval` | MCP server, analyst agent, 10-question evaluation (need `LLM_API_KEY`) |
| `make bq-check`, `make bq-live` | live BigQuery smoke test, and a live 32-day backfill with checks (need your GCP project) |
| `make ui`, `make site`, `make bundle` | the local dashboard, the static results page, and the bundle for the public dashboard ([`docs/HOSTING.md`](docs/HOSTING.md)) |
| `make check-links` | check relative links in the Markdown files |

Real data, BigQuery and the agent are opt-in; how to set them up is in [`docs/SETUP.md`](docs/SETUP.md).

### Dashboard

A local, read-only Streamlit dashboard shows the same results in a browser:

```powershell
pip install -e ".[serving,ui]"
make demo                     # once, if you have no results of your own yet
make ui UI_ARGS=--demo        # http://127.0.0.1:8501, on the results of make demo
make ui                       # the same, on your own models/ and warehouse (.env settings)
```

| Page | What it shows |
|---|---|
| Overview | what the system does, a diagram, totals of the warehouse |
| Models and release gate | v1 against v2 on the time-based splits, threshold plots, the gate report |
| Batch results | rows scored and blocked per day, the riskiest transactions of a day |
| Drift | PSI per feature and day as a heatmap; simulated drift is labelled |
| Score a transaction | the real scoring API run in process with an in-memory Redis: cache hit, card history, "Redis down" switch, input validation |
| Ask the agent | questions to the analyst agent with its tool calls and sources (needs `LLM_API_KEY`; each question is a paid API call) |

Nothing on these pages writes to the warehouse, `models/` or a real Redis (D38). The dashboard binds to `127.0.0.1` and has no login, so do not expose it publicly.

To publish a static copy of the same results, run `pip install -e ".[site]"` and `make site`, then commit `site/index.html`. The Pages workflow deploys it (D39). `make site SITE_ARGS=--demo` builds it from the results of `make demo` instead.

## Results (summary)

Real IEEE-CIS data, time split, cost ratio FN:FP = 10:1 (an assumption). Source: `reports/releases/v2-vs-v1.md` and the `metadata.json` that `make train` writes for each model.

| Model | Val PR-AUC | Test PR-AUC | Threshold | Test cost |
|---|---|---|---|---|
| v1 logistic regression | 0.251 | 0.186 | 0.105 | 26,913 |
| v2 LightGBM | 0.579 | 0.513 | 0.073 | 16,539 |
| block nothing | | | | 32,130 |

Test base rate is 3.48%. Cost is false negatives x 10 + false positives x 1 on the test split.

**Release gate** (`reports/releases/v2-vs-v1.md`): v2 vs v1 passes with 0 failed blockers and one warning. The warning is the time-vs-random-split check: a random split would have scored 0.638 PR-AUC against 0.501 for the time split, so a random split would have overstated quality. The gate also rejects a deliberately leaky candidate and a candidate trained on shuffled labels (tests in `tests/integration/test_release_gate.py`).

**Caching and p95** (`reports/loadtest/loadtest-20261206T171452Z.md`; Windows 11 laptop, i9-11900H, 16 threads, 15.7 GiB; Locust, API and Redis on the same machine; 20 users, about 20 requests per second, 60 s per scenario; real data, model v1):

| Scenario | p50 ms | p95 ms | p99 ms | Failed | Degraded |
|---|---|---|---|---|---|
| A: cache off | 32.3 | 136.7 | 239.2 | 8 of 1020 (503) | 0% |
| B: cache on, 29% cache hits | 28.3 | 110.3 | 224.6 | 4 of 1066 (503) | 0% |
| C: cache on, Redis stopped mid-run | 28.7 | 142.7 | 207.9 | 0 | 64% |

The cache lowered p95 from 136.7 to 110.3 ms. The target (p95 under 100 ms) was **not** met in this run. After Redis stopped, all 658 requests were answered 200 with `degraded: true`. The 503 answers in A and B came from a short stall of the shared laptop, not from Redis.

**Drift** (synthetic data, simulated drift on the last 7 test days, from `make demo`): `transaction_amt` was `critical` on 7 of 7 simulated days with PSI 1.1 to 1.5, and none of the 25 clean days was `critical`. These rows are labelled `simulated` in `drift_daily`. The score PSI was `warn` on 5 and `critical` on only 2 of the 7 simulated days, because the logistic model reacts moderately to larger amounts. On the real data without simulation, 3 of 32 days are `critical` (2018-05-13, 05-20, 05-21). That is natural shift in the dataset.

**Agent** (`reports/agent/eval-20261206T212225Z.md`): 10 of 10 questions passed the mechanical checks with DeepSeek `deepseek-flash`, one run, real data. The checks cannot judge correctness; the report holds every answer, and one answer (q04) contains a small counting error that the checks did not catch.

**BigQuery** (`make bq-live`, sandbox project, synthetic data with the calendar shifted so the last test day is today, simulated drift on the last 7 days): 32 of 32 days written to `features_daily` and `predictions_daily` (9,600 rows each, 32 partitions), `drift_daily` 256 rows. Predictions are identical to a DuckDB run of the same config on all 32 days, rerunning two days leaves counts and content unchanged, and writing an empty frame removes a partition. This is not the real IEEE data: the sandbox drops partitions older than 60 days, so the 2018 test period cannot be stored there (D37).

## Limitations and assumptions

- The calendar is synthetic (D3). Dates in reports are not real transaction dates.
- The 10:1 cost ratio is an assumption, not business data. The threshold depends on it.
- Latency numbers come from one laptop that also ran the load generator. Read the relative change, not the absolute values. One API process handles roughly 30 to 45 requests per second there.
- Drift in the demo and in the drift example is simulated and labelled as such. The real-data drift rows are natural shift and were not investigated.
- v2 overfits the training split (PR-AUC 0.89 train vs 0.58 validation on real data). It was not tuned (D6).
- The demo uses an in-memory Redis. Real Redis behaviour is covered by the Docker load test only.
- BigQuery sandbox tables and partitions expire after 60 days and the sandbox has no streaming. A partition dated more than 60 days ago is accepted by the load job and then vanishes without an error (observed with a 2018 partition on 2026-12-27). The BigQuery run therefore uses synthetic data with a shifted calendar.
- Airflow runs riskplat tasks in a second virtualenv because the Airflow constraints and riskplat need different pandas versions (D26).
- The agent eval is small (10 questions, one run) and uses a paid third-party model.

## Development

`make lint` (ruff), `make test` (pytest, offline), `make check-repo` (no secrets, data or large files in git) and `make check-links` (relative links in the Markdown files) are what CI runs. The rules that keep the platform honest:

- **One feature code path.** Training, batch and online scoring import `riskplat.features`; feature logic exists nowhere else.
- **Idempotent batch tasks.** A task overwrites its date partition and never appends.
- **Time-based splits only.** No random split for evaluation, no information from after the prediction time.
- **Offline by default.** `make demo`, `make test` and CI need no network, GCP account or LLM key.
- **No secrets and no data in git.** Settings live in `config/default.yaml` and environment variables; add new ones to `.env.example` with an empty value.
- **Numbers come from real runs.** A metric in the docs states the hardware, whether the data was real or synthetic, and labels simulated drift as simulated.

## Documents

| File | Purpose |
|---|---|
| [`docs/RESULTS.md`](docs/RESULTS.md) | Full result tables and where each number comes from |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Components, schemas, API contract, configuration |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Design decisions with reasons |
| [`docs/SERVING.md`](docs/SERVING.md) | API usage, settings, load test |
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md) | Validate, shadow, canary, promote, roll back |
| [`docs/SETUP.md`](docs/SETUP.md) | Optional setup: Docker, real data, BigQuery, LLM key |
| [`docs/HOSTING.md`](docs/HOSTING.md) | Publishing the dashboard on Streamlit Community Cloud |

## Tech stack

Python 3.12, pandas, scikit-learn, LightGBM, DuckDB, Apache Airflow 2.11 (Docker Compose, LocalExecutor, Postgres), Google BigQuery (sandbox, opt-in), FastAPI, Redis, Locust, MCP Python SDK, DeepSeek through the Anthropic SDK (opt-in), Streamlit and Altair (dashboard), matplotlib (static page), pytest, ruff, GitHub Actions.
