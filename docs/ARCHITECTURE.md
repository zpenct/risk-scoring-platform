# Architecture

## 1. System overview

```text
                        BATCH PATH (Airflow, daily)
 data/raw or synthetic ──► build_features ──► batch_predict ──► publish_to_warehouse ──► quality_check
        (parquet)            (riskplat.features)  (models/CURRENT)   (BigQuery | DuckDB)     (fail on bad data)
                                                                              │
                                                    drift_monitor (same date)─┘──► drift_daily table

                        ONLINE PATH (FastAPI)
 caller ──► POST /score ──► validate ──► Redis cache hit? ──yes──► respond (cached=true)
                                              │ no
                                              ▼
                                  Redis: card 24h count (timeout 50 ms, fallback 0)
                                              ▼
                                  riskplat.features ──► model (stable / canary / shadow) ──► respond
                                              ▼
                                  write cache (TTL) + update card history

                        RELEASE PATH
 train v2 ──► release gate (parity, vs champion, leakage, threshold) ──► report ──► shadow ──► canary 10% ──► CURRENT=v2
                                                                                                  └──► rollback: CURRENT=v1

                        AGENT PATH
 analyst ──► agent (LLM API) ──► MCP server (stdio, read-only tools) ──► models/, warehouse, drift_daily
```

## 2. Repository layout

```text
risk-scoring-platform/
├── README.md  Makefile  pyproject.toml  .env.example  .gitignore
├── config/default.yaml
├── docs/                      ARCHITECTURE, DECISIONS, SETUP, SERVING, RUNBOOK, RESULTS;
│                              examples/score_request.json
├── scripts/                   demo.py, check_links.py, check_repo.py
├── src/riskplat/
│   ├── config.py              load YAML + env
│   ├── calendar.py            TransactionDT -> day_index/date
│   ├── data/                  ingest.py, synthetic.py, schema.py
│   ├── features/              build.py (single feature code path)
│   ├── models/                train.py, registry.py (versions, CURRENT), threshold.py, evaluate.py
│   ├── release/               gate.py, checks.py, report.py
│   ├── warehouse/             base.py, duckdb_wh.py, bigquery_wh.py, factory.py
│   ├── ui/                    app.py (Streamlit), data.py (read-only queries), playground.py,
│   │                          charts.py (shared by app and site), site.py (static page),
│   │                          hosted.py (results bundle for the public dashboard)
│   ├── batch/                 tasks.py (pure functions called by Airflow), run.py (CLI, one date), backfill.py
│   ├── drift/                 psi.py, monitor.py, simulate.py
│   ├── serving/               app.py, schemas.py, scorer.py, service.py, cache.py, history.py,
│   │                          redis_io.py, metrics.py, rollout.py
│   ├── mcp_server/            server.py, tools.py
│   └── agent/                 agent.py, eval.py, questions.yaml
├── airflow/                   dags/, Dockerfile, requirements.txt
├── api/                       Dockerfile of the scoring API image
├── docker-compose.yml         airflow (webserver, scheduler), postgres, redis, api
├── loadtest/                  locustfile.py, run.py, traffic.py
├── data/                      raw/ synthetic/ processed/ (git-ignored)
├── models/                    v1/ v2/ CURRENT (written by `make train`, git-ignored)
├── reports/                   releases/, loadtest/, drift/
└── tests/                     unit/, integration/
```

## 3. Calendar mapping

- `day_index = TransactionDT // 86400` (integer 0 to 181 in IEEE-CIS).
- `date = START_DATE + day_index days`, `START_DATE = 2017-12-01` (config). Synthetic, stated openly.
- Splits by `day_index`: train 0-119, validation 120-149, test 150-181.
- Daily scoring/backfill covers `day_index` 150-181. Airflow `logical_date` maps to `date`.

## 4. Data and features

### 4.1 Raw columns used (from `train_transaction` / `train_identity`)

`TransactionID`, `TransactionDT`, `isFraud` (label, training only), `TransactionAmt`, `ProductCD`, `card1`, `card2`, `card3`, `card4`, `card5`, `card6`, `addr1`, `addr2`, `P_emaildomain`, `R_emaildomain`, `C1, C2, C4, C5, C6, C7, C8, C9, C10, C11, C12, C13, C14`, `D1, D2, D3, D4, D10, D15`, `DeviceType`.

The synthetic generator must emit exactly these columns with plausible types and a learnable relation to `isFraud`.

### 4.2 Derived features (in `riskplat.features`)

| Feature | Definition | Leakage rule |
|---|---|---|
| `card_uid` | string `card1_card2_card4_addr1` (identifies a card, used as key) | identifier, not a model input |
| `txn_count_24h` | number of earlier transactions of the same `card_uid` in the previous 86400 s (strictly before this transaction) | past only |
| `amt_ratio_to_card_mean` | `TransactionAmt / trailing mean TransactionAmt of that card over earlier transactions` (1.0 if none) | past only; excludes current row |
| `hour_of_day` | `(TransactionDT // 3600) % 24` | none |

Model inputs = the raw feature columns (minus ids and label) + the three derived features (excluding `card_uid`). Categorical columns are encoded consistently (fitted encoders stored with the model artifact; unseen category maps to an `unknown` code).

### 4.3 Single code path

`riskplat.features.build.compute_features(df, history=None)` is used by training, batch, and online.
- Batch/training: `history` is derived from the dataframe itself, sorted by time.
- Online: `history` comes from Redis (per-card timestamps/amounts in a rolling window).
- A **parity test** must prove: feeding the same transactions through the batch path and the online path produces identical feature vectors.

## 5. Models and registry

- `v1`: logistic regression with a reduced feature set (the "previous" model).
- `v2`: LightGBM with the full feature set (the candidate).
- Artifact folder `models/vN/`: `model.joblib`, `encoders.joblib`, `metadata.json`.
- `metadata.json` fields: `version`, `model_type`, `features`, `train_days`, `val_days`, `test_days`, `metrics` (`pr_auc`, `recall_at_precision_90`, `expected_cost`, per split), `threshold`, `cost_ratio`, `trained_at`, `git_sha`, `data_source` (`real`|`synthetic`).
- `models/CURRENT` is a one-line text file with the active version (for example `v2`). The API reloads it on a timer (default 10 s) and on `POST /admin/reload` (local only).
- Threshold: minimize `FN * cost_fn + FP * cost_fp` on validation, `cost_fn/cost_fp = 10` (config `cost_ratio`). Decision = `block` if `score >= threshold` else `allow`.

## 6. Warehouse

Interface (`riskplat.warehouse.base.Warehouse`):

```python
class Warehouse(Protocol):
    def write_partition(self, table: str, partition_date: date, df: pd.DataFrame) -> int: ...
    def read_sql(self, sql: str, params: dict | None = None) -> pd.DataFrame: ...
    def partition_exists(self, table: str, partition_date: date) -> bool: ...
```

- `write_partition` must **replace** the partition atomically (idempotent) and return the row count.
- DuckDB (default): file `data/warehouse.duckdb`; delete-then-insert for the date inside one transaction.
- BigQuery: dataset `risk_scoring`; load job to `table$YYYYMMDD` with `WRITE_TRUNCATE`; day-partitioned on `score_date`. Free sandbox, no streaming API. The sandbox drops partitions older than 60 days without an error, so only recent dates can be stored (D37).
- Selected by `WAREHOUSE_BACKEND=duckdb|bigquery`. BigQuery needs `GCP_PROJECT` and `GOOGLE_APPLICATION_CREDENTIALS`.

### Tables (all partitioned by `score_date`)

| Table | Columns |
|---|---|
| `features_daily` | `score_date`, `TransactionID`, `card_uid`, model feature columns |
| `predictions_daily` | `score_date`, `TransactionID`, `score`, `decision`, `model_version`, `threshold`, `scored_at` |
| `drift_daily` | `score_date`, `feature`, `psi`, `status` (`ok`/`warn`/`critical`), `simulated` (bool) |
| `model_metrics` | `recorded_at`, `model_version`, `split`, `metric`, `value` |

## 7. Airflow

- Docker Compose services: `postgres`, `airflow-init`, `airflow-webserver`, `airflow-scheduler` (LocalExecutor), plus `redis` and `api`.
- Pin the Airflow image to a specific 2.x version (check current stable 2.x; use the official constraints file).
- Airflow runs in its own constrained Python environment; task code runs in a second virtualenv with the full riskplat dependencies (`RISKPLAT_PYTHON`, `@task.external_python`), because the official constraints pin pandas/numpy/pyarrow versions that riskplat cannot use (decision D26). riskplat is installed in Airflow's environment with `--no-deps` so DAG files can read the config.
- Compose mounts `src/`, `config/`, `models/`, `data/`, `reports/` into `/opt/riskplat` and DAGs into `/opt/airflow/dags`. Containers always use DuckDB; run BigQuery backfills with the CLI path (`WAREHOUSE_BACKEND=bigquery make backfill`).
- Secrets (`POSTGRES_PASSWORD`, `AIRFLOW_ADMIN_PASSWORD`, optional Fernet and web secret keys) come from `.env`; `docker-compose.yml` contains none.
- DAGs live in `airflow/dags/`; DAG files are thin and call pure functions in `riskplat.batch.tasks` (so logic is unit-testable without Airflow).

| DAG | Schedule | Tasks |
|---|---|---|
| `daily_scoring` | `@daily`, start = first test date, `catchup=True`, `max_active_runs=1` | `build_features` → `batch_predict` → `publish_to_warehouse` → `quality_check` |
| `drift_monitor` | `@daily`, same date window as `daily_scoring`; an `ExternalTaskSensor` (`mode="reschedule"`) waits for `daily_scoring.quality_check` of the same logical date | `wait_for_daily_scoring` → `compute_psi` → `publish_drift` |
| `model_release` | manual (`schedule=None`, no retries); parameters `candidate` (default `v2`) and `champion` (empty means `models/CURRENT`, `none` means a first release) | `validate_candidate` → `write_report` (writes the report, then fails the run if a blocking check failed; never changes `models/CURRENT`) |

Idempotency rules: intermediate files written to `data/processed/date=YYYY-MM-DD/` are overwritten; warehouse writes use `write_partition`; tasks never append; retries = 2 with short delay (`model_release` has none: the gate is deterministic).

## 8. Online API contract

### `POST /score`

Request (JSON), validated with Pydantic; extra fields rejected:

```json
{
  "transaction_id": 3000001,
  "transaction_dt": 15811131,
  "transaction_amt": 59.0,
  "product_cd": "W",
  "card1": 13926, "card2": 361.0, "card3": 150.0, "card4": "visa", "card5": 142.0, "card6": "credit",
  "addr1": 315.0, "addr2": 87.0,
  "p_emaildomain": "gmail.com", "r_emaildomain": null,
  "c1": 1, "c2": 1, "c4": 0, "c5": 0, "c6": 1, "c7": 0, "c8": 0, "c9": 1, "c10": 0, "c11": 1, "c12": 0, "c13": 1, "c14": 1,
  "d1": 14.0, "d2": null, "d3": 13.0, "d4": 0.0, "d10": 13.0, "d15": 0.0,
  "device_type": "desktop"
}
```

Response 200:

```json
{
  "transaction_id": 3000001,
  "score": 0.0312,
  "decision": "allow",
  "model_version": "v2",
  "cached": false,
  "degraded": false
}
```

| Status | When |
|---|---|
| 200 | scored (including `degraded: true` when Redis fell back) |
| 422 | schema validation error (field-level messages) |
| 503 | no model loadable |

Other endpoints: `GET /healthz` (process up), `GET /readyz` (model loaded; reports Redis as `up`/`down` without failing), `GET /metrics-lite` (request counts, cache hit rate, latency percentiles, degraded count), `POST /admin/reload` (re-read `CURRENT` and the rollout settings, loopback only: 403 otherwise).

### Caching and Redis behaviour

- Cache key: `score:{model_version}:{sha256(canonical_json(request))}`; TTL `CACHE_TTL_SECONDS` (default 300).
- Card history key: `card:{card_uid}` sorted set of `(timestamp, amount)`, trimmed to the rolling window; used for `txn_count_24h` and trailing mean.
- All Redis calls use `socket_timeout`/`socket_connect_timeout` = `REDIS_TIMEOUT_MS` (default 50 ms) and, because name resolution is not covered by socket timeouts, also run under a deadline of the same length (`RedisGuard`, decision D28). On any Redis error or missed deadline: log a warning, continue without cache, compute `txn_count_24h = 0`, `amt_ratio_to_card_mean = 1.0`, return `degraded: true`, do not cache the answer. After a failure Redis is skipped for 1 second (circuit), then one request tries again; the remaining Redis calls of a failed request are skipped.
- Card history sorted sets keep the newest 2000 events and expire after 30 days idle (decision D27); reads return only events inside the 30-day mean window and strictly before the transaction.
- Config flag `CACHE_ENABLED=false` disables caching (used for load test scenario A).
- Inference runs off the event loop (sync endpoint) on one scoring worker thread per process (decision D29) and respects `INFERENCE_TIMEOUT_MS` (default 200 ms) for card id, history lookup and model call together, including time spent queued; exceeding it returns 503 with a clear message, and work that has not started is dropped.
- `GET /readyz` returns `{"status", "model_version", "data_source", "redis": "up"|"down"}`; 200 whenever a model is loaded, 503 `{"status": "no_model"}` otherwise.
- `GET /metrics-lite` returns `requests_total`, `scored_requests`, `errors_by_status`, `cache_hits`, `cache_misses`, `cache_hit_rate`, `degraded_requests` and `latency_ms` (`p50`, `p95`, `p99`, `max`, `window_requests`) for `POST /score` since the process started; one log line `score_request status=… transaction_id=… model_version=… cached=… degraded=… latency_ms=…` per request, never the body.

### Rollout controls (serving)

Config (`config/default.yaml`, overridable by env, hot-reloaded):

```yaml
rollout:
  stable: v1            # or read from models/CURRENT
  challenger: v2        # optional
  mode: off             # off | shadow | canary
  canary_percent: 10
```

- The stable model is the version in `models/CURRENT`; `rollout.stable` is only the fallback if `CURRENT` is unreadable (decision D30). In `off` mode the challenger is not loaded.
- `shadow`: stable answers; the challenger scores the same transaction afterwards on the same worker (bounded queue of 50, excess dropped and counted) and one JSON line `{ts, transaction_id, stable_version, stable_score, challenger_version, challenger_score}` is appended to `reports/shadow/shadow_log.jsonl` (decision D32). The response never depends on it. A cached answer is not shadow-scored.
- `canary`: if `int(sha256(card_uid)) % 100 < canary_percent` use the challenger and return its result with its `model_version`. The cache key contains the version of the model that answers.
- Hot reload (`riskplat.serving.rollout.Rollout`): every `RELOAD_SECONDS` on a background thread and on `POST /admin/reload` (loopback addresses only, decision D31) the API re-reads the `rollout` block, `reload_seconds` and `models/CURRENT`, loads and warms up what is missing, then swaps the whole state in one assignment. A failed reload keeps the running state (`rollout_reload_failed` in the log); a challenger that cannot be loaded turns the mode to `off`. Other settings (Redis, cache, timeouts, `models` directory) need a restart; `ROLLOUT_*` variables in the process environment beat the file and cannot change at run time.
- `GET /readyz` also returns `rollout` (`mode`, `stable`, `challenger`, `canary_percent`, `note`); `GET /metrics-lite` also returns `by_model_version` (`scored`, `blocked`, `degraded`) and `shadow` (`logged`, `failed`, `dropped`).
- Rollback: set `mode: "off"` or point `CURRENT` back to the previous version; takes effect on the next reload (measured 6 to 10 s in the compose stack), no redeploy. Steps and numeric criteria: `docs/RUNBOOK.md`.

## 9. Drift

- Reference = training-split distribution, written by `make train` to `models/vN/reference_stats.json` (`riskplat.drift.psi.build_reference_stats`): quantile bin edges and bin proportions per numeric feature, category proportions for `product_cd`, and the same for the model score of that version on the training split. Missing values form their own bin; categories not in the reference form an `other` bin; values outside the training range fall into the two outer bins.
- PSI = sum over bins of `(a - e) * ln(a / e)`, proportions clipped at `eps = 1e-6` so empty bins give finite numbers. Monitored (names as stored in `drift_daily.feature`): `transaction_amt`, `txn_count_24h`, `amt_ratio_to_card_mean`, `c1`, `c13`, `d1`, `product_cd` (category proportions), and `score`.
- Status: `ok` < 0.1, `warn` 0.1 to 0.25, `critical` > 0.25.
- `riskplat.drift.monitor`: `compute_psi(date, cfg)` reads the date's `features.parquet` and `predictions.parquet` and writes `drift.parquet` (same folder); `publish_drift` replaces the date's `drift_daily` partition. The reference is the one of `models/CURRENT`; the monitor refuses a day whose predictions came from another version (re-run the batch for that date) or a reference built on another `DATA_SOURCE`. `make drift` (`python -m riskplat.drift.monitor [--date D]`) runs every scored date and writes `reports/drift/drift_summary.md`.
- Simulated drift (`riskplat.drift.simulate`): with `SIMULATE_DRIFT=true` the batch path (`tasks.load_raw`, never training) multiplies `TransactionAmt` by `drift.simulate_amount_factor` (default 3.0) for the last `drift.simulate_last_days` test days (default 7) and moves half of those transactions (chosen by a hash of `TransactionID`) to the rarest `ProductCD`. The transactions get a `simulated` column; `build_features` writes `simulation.json` (`simulated`, `simulated_rows`, a note) next to the day's files, rewritten on every run. The monitor copies that flag into `drift_daily.simulated`, so the label describes what was done to the data and not the current setting. `reports/drift/drift_summary.md` starts with a "SIMULATED DRIFT" notice and marks the rows.
- Measured (full synthetic data, model v1, `SIMULATE_DRIFT=true`): all 7 simulated days are `critical` for `transaction_amt` and `product_cd`; the `score` of v1 is `critical` on 2 of the 7 days and `warn` on the other 5, because the logistic model reacts only moderately to larger amounts. The 25 clean test days: 199 of 200 rows `ok`, 1 `warn`, none `critical`.

## 10. Agent layer

MCP server (stdio), package `riskplat.mcp_server`, official Python MCP SDK. All tools read-only.

| Tool | Input | Output |
|---|---|---|
| `score_transaction` | transaction fields (same as API request) | score, decision, model_version (calls scorer in-process, no Redis required) |
| `get_model_metrics` | optional `version` (default current) | metrics, threshold, train/val/test ranges, data source |
| `get_drift_summary` | optional `date` (default latest) | per-feature PSI and status, count of warn/critical |
| `list_risky_transactions` | `date`, `top_n` (default 10, max 100) | top-N by score from `predictions_daily` |

Agent (`riskplat.agent`): connects to the MCP server as a client, uses an LLM through the Anthropic Messages tool-use format (decision D34: DeepSeek's compatible endpoint by default; `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`), runs a tool-use loop with a max of `agent.max_tool_calls` (6) tool calls, and answers with explicit citations such as `(source: get_drift_summary, date=2018-04-28)`. System prompt forbids guessing numbers not returned by tools. `riskplat.agent.eval` runs `questions.yaml` (10 questions with expected tool names) and prints a pass/fail table.

MCP server details: tools return a JSON object, or `{"error": {"code", "message", ...}}` for bad input or missing data (the MCP result then has `isError` set). The warehouse is opened read-only (`get_warehouse(cfg, read_only=True)`). `python -m riskplat.mcp_server.server [--config FILE]` (`make mcp`) logs to stderr; stdout carries only the protocol. `score_transaction` has no Redis, so the card-history features are neutral and the result says so (`history_used: false`).

Evaluation: `riskplat/agent/questions.yaml` holds 10 questions with checks (expected tools, expected arguments, required and forbidden words); `python -m riskplat.agent.eval` (`make agent-eval`) writes `reports/agent/eval-<timestamp>.md` with a pass/fail table, every answer, token use, numbers that no tool returned, and a before/after checksum of the warehouse and models. The checks are mechanical, so the report must be read, not only counted.

Agent details: limits come from the `agent:` section of `config/default.yaml` (`max_tool_calls` 6, `max_tokens`, `temperature`, `timeout_seconds`, `max_citation_reminders`). Requests set `thinking: disabled` and send `temperature` in the request body (the `anthropic` SDK has no such argument; `null` omits it). After the tool-call limit the next request uses `tool_choice: none`. Tool names the model invents are answered with an error and never run. If an answer that used tools has no valid `(source: ...)` citation, the agent asks once more. `make agent` starts the prompt; a missing `LLM_API_KEY` stops it with a message pointing to `docs/SETUP.md`.

## 11. Configuration

`config/default.yaml` holds defaults; environment variables override. `.env.example` lists all variables.

| Variable | Default | Meaning |
|---|---|---|
| `DATA_SOURCE` | `synthetic` | `synthetic` or `real` |
| `START_DATE` | `2017-12-01` | calendar mapping origin |
| `WAREHOUSE_BACKEND` | `duckdb` | `duckdb` or `bigquery` |
| `GCP_PROJECT` | (none) | BigQuery project id |
| `BQ_DATASET` | `risk_scoring` | BigQuery dataset |
| `GOOGLE_APPLICATION_CREDENTIALS` | (none) | path to service-account JSON |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | Redis (`127.0.0.1`, not `localhost`: on Windows `localhost` tries IPv6 first and the first connection took 2 s) |
| `REDIS_TIMEOUT_MS` | `50` | Redis socket timeout |
| `CACHE_ENABLED` | `true` | response cache on/off |
| `CACHE_TTL_SECONDS` | `300` | cache TTL |
| `INFERENCE_TIMEOUT_MS` | `200` | inference budget |
| `COST_RATIO` | `10` | FN:FP cost ratio |
| `RELOAD_SECONDS` | `10` | API re-reads rollout config and `models/CURRENT` this often |
| `ROLLOUT_STABLE` | `v1` | stable model version (`rollout.stable`) |
| `ROLLOUT_CHALLENGER` | `v2` | challenger model version (`rollout.challenger`) |
| `ROLLOUT_MODE` | `off` | `off`, `shadow` or `canary` (`rollout.mode`) |
| `ROLLOUT_CANARY_PERCENT` | `10` | canary traffic share, 0 to 100 (`rollout.canary_percent`) |
| `SIMULATE_DRIFT` | `false` | inject simulated drift into late test days (`drift.simulate`) |
| `POSTGRES_PASSWORD` | (none, required for `make up`) | Airflow metadata database password |
| `AIRFLOW_ADMIN_USER` | `admin` | Airflow UI admin user |
| `AIRFLOW_ADMIN_PASSWORD` | (none, required for `make up`) | Airflow UI admin password |
| `AIRFLOW__CORE__FERNET_KEY` | (none) | optional, encrypts Airflow connections |
| `AIRFLOW__WEBSERVER__SECRET_KEY` | (none) | optional, Airflow web session key |
| `AIRFLOW_UID` | `50000` | Linux only: owner of files Airflow writes into mounted folders |
| `APT_CHECK_DATE` | `true` | build argument; `false` only if apt reports a Release file "not valid yet" (host clock behind) |
| `LLM_API_KEY` | (none) | agent only (a DeepSeek key by default) |
| `LLM_BASE_URL` | `https://api.deepseek.com/anthropic` | Anthropic-format endpoint of the agent LLM (`https://api.anthropic.com` for Claude) |
| `LLM_MODEL` | `deepseek-flash` | agent model |
| `HF_BUNDLE_REPO` | (none) | private Hugging Face dataset repository of the results bundle (`make bundle`, hosted dashboard) |
| `HF_TOKEN` | (none) | Hugging Face token: write access for `make bundle`, read access for the hosted app |
| `UI_HOSTED` | `false` | `true`: the dashboard downloads and shows the bundle, and the live agent is off (D40) |
| `UI_BUNDLE_PATH` | (none) | a local bundle file used instead of downloading it |

Precedence, lowest to highest: `config/default.yaml`, `.env`, process environment. Empty values (such as `GCP_PROJECT=` copied from `.env.example`) are ignored. Settings without an environment variable (`splits`, `drift` thresholds, `paths`) are edited in the YAML. `load_config()` in `riskplat.config` returns a typed, immutable object and raises `ConfigError` naming the offending variable when a value is invalid. Quote `"off"` in YAML: unquoted `off` is a boolean in YAML 1.1.

## 12. Make targets

`setup`, `lint`, `test`, `data-synth`, `data-check`, `train`, `validate`, `release` (runs the `model_release` DAG with `airflow dags test` in the scheduler container, so Airflow must be up; extra options through `RELEASE_ARGS`, for example `--candidate v2 --champion none`; the exit code is non-zero when the gate fails), `up` (compose), `down`, `backfill` (Airflow when the scheduler is running and the warehouse is DuckDB, else a CLI loop), `ui` (`src/riskplat/ui/app.py` with Streamlit on `UI_HOST`:`UI_PORT`, default 127.0.0.1:8501; read-only dashboard of models, gate report, batch results, drift, a scoring playground that runs the API in process with an in-memory Redis, and the agent; `UI_ARGS=--demo` shows the results of `make demo`, `UI_ARGS="--config FILE"` another config; needs the `serving` and `ui` extras; D38), `site` (`python -m riskplat.ui.site`: writes `site/index.html`, one static page with the same numbers as the dashboard, inline SVG charts and the reports, no network needed to open it; `SITE_ARGS=--demo` or `SITE_ARGS="--config FILE --out PATH"`; needs the `site` extra; `.github/workflows/pages.yml` publishes `site/` to GitHub Pages; D39), `bundle` (`python -m riskplat.ui.hosted`: packs `models/`, the DuckDB warehouse and the reports with a checksum manifest into `data/bundle/bundle.tar.gz` and uploads it to the private repository `HF_BUNDLE_REPO`; `BUNDLE_ARGS=--no-upload` only builds; needs the `hosted` extra; `docs/HOSTING.md`; D40), `bq-check` (live BigQuery smoke test, needs a GCP project, see `docs/SETUP.md`), `bq-live` (`scripts/bq_live.py`: live 32-day backfill of synthetic data with a calendar shifted to end today, into BigQuery and DuckDB in `data/bq-live/`, with equality, idempotency, drift and empty-partition checks; ends with `BQ LIVE PASS` or `BQ LIVE FAIL`; D37), `serve` (uvicorn on `API_HOST`:`API_PORT`, default 127.0.0.1:8000), `loadtest` (Locust scenarios A/B/C against the compose stack, extra options through `LOADTEST_ARGS`; see `docs/SERVING.md`), `drift`, `mcp`, `agent`, `agent-eval` (extra options through `AGENT_EVAL_ARGS`, for example `--only q03-drift-on-date`; `--skip-if-no-key` exits 0 without a key, for CI), `demo` (`scripts/demo.py`: runs the offline chain end to end in its own folder `data/demo/` with synthetic data, DuckDB and an in-memory Redis, and ends with `DEMO PASS` or `DEMO FAIL`; extra options through `DEMO_ARGS`: `--smoke` for 20 days of 300 rows, `--with-loadtest` to also run `loadtest/run.py` when Docker is up). `setup` installs the `dev` and `serving` extras, because the demo starts the API. `check-links` (`scripts/check_links.py`) checks relative links and heading anchors in the README and `docs/`. `check-repo` (`scripts/check_repo.py`) fails when git tracks, or would pick up on the next `git add .`, a file over 1 MB, an `.env`, data or model binaries, or a credential pattern; CI runs it.

## 13. Testing strategy

- Unit: calendar mapping, features (no leakage, past-only), PSI, threshold selection, cache key canonicalization.
- Parity: batch vs. online feature equality.
- Idempotency: run a batch date twice, compare outputs; warehouse partition counts equal.
- API contract: valid, invalid (422), Redis-down (200 + `degraded`), cache hit flag.
- Release gate: passes for good candidate, fails for a deliberately bad/leaky candidate.
- MCP: each tool called directly, read-only behaviour verified.
- Everything above runs offline in CI (DuckDB, fakeredis or a Redis service container).
