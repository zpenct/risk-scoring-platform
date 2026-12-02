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
 analyst ──► agent (Anthropic API) ──► MCP server (stdio, read-only tools) ──► models/, warehouse, drift_daily
```

## 2. Repository layout

```text
risk-scoring-platform/
├── README.md  Makefile  pyproject.toml  .env.example  .gitignore
├── config/default.yaml
├── docs/                      ARCHITECTURE, DECISIONS, SETUP, RUNBOOK
├── scripts/                   demo.py, check_links.py, check_repo.py
├── src/riskplat/
│   ├── config.py              load YAML + env
│   ├── calendar.py            TransactionDT -> day_index/date
│   ├── data/                  ingest.py, synthetic.py, schema.py
│   ├── features/              build.py (single feature code path)
│   ├── models/                train.py, registry.py (versions, CURRENT), threshold.py, evaluate.py
│   ├── release/               gate.py, checks.py, report.py
│   ├── warehouse/             base.py, duckdb_wh.py, bigquery_wh.py, factory.py
│   ├── batch/                 tasks.py (pure functions called by Airflow)
│   ├── drift/                 psi.py, monitor.py, simulate.py
│   ├── serving/               app.py, schemas.py, cache.py, scorer.py, rollout.py
│   ├── mcp_server/            server.py, tools.py
│   └── agent/                 agent.py, eval.py, questions.yaml
├── airflow/                   dags/, Dockerfile, requirements.txt
├── docker-compose.yml         airflow (webserver, scheduler), postgres, redis, api
├── loadtest/                  locustfile.py, run.py
├── data/                      raw/ synthetic/ processed/ (git-ignored)
├── models/                    v1/ v2/ CURRENT (artifacts git-ignored, metadata.json optional to commit)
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
- BigQuery: dataset `risk_scoring`; load job to `table$YYYYMMDD` with `WRITE_TRUNCATE`; day-partitioned on `score_date`. Free sandbox, no streaming API.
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
- DAGs live in `airflow/dags/`; DAG files are thin and call pure functions in `riskplat.batch.tasks` (so logic is unit-testable without Airflow).

| DAG | Schedule | Tasks |
|---|---|---|
| `daily_scoring` | `@daily`, start = first test date, `catchup=True`, `max_active_runs=1` | `build_features` → `batch_predict` → `publish_to_warehouse` → `quality_check` |
| `drift_monitor` | triggered when `daily_scoring` for the date succeeds (use `ExternalTaskSensor` or `TriggerDagRunOperator`) | `compute_psi` → `publish_drift` |
| `model_release` | manual (`schedule=None`) | `validate_candidate` → `write_report` |

Idempotency rules: intermediate files written to `data/processed/date=YYYY-MM-DD/` are overwritten; warehouse writes use `write_partition`; tasks never append; retries = 2 with short delay.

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

Other endpoints: `GET /healthz` (process up), `GET /readyz` (model loaded; reports Redis as `up`/`down` without failing), `GET /metrics-lite` (request counts, cache hit rate, latency percentiles, degraded count), `POST /admin/reload` (re-read `CURRENT`, localhost only).

### Caching and Redis behaviour

- Cache key: `score:{model_version}:{sha256(canonical_json(request))}`; TTL `CACHE_TTL_SECONDS` (default 300).
- Card history key: `card:{card_uid}` sorted set of `(timestamp, amount)`, trimmed to the rolling window; used for `txn_count_24h` and trailing mean.
- All Redis calls use `socket_timeout`/`socket_connect_timeout` = `REDIS_TIMEOUT_MS` (default 50 ms). On any Redis error: log a warning, continue without cache, compute `txn_count_24h = 0`, `amt_ratio_to_card_mean = 1.0`, return `degraded: true`.
- Config flag `CACHE_ENABLED=false` disables caching (used for load test scenario A).
- Inference must run off the event loop (sync endpoint or threadpool) and respect `INFERENCE_TIMEOUT_MS` (default 200 ms); exceeding it returns 503 with a clear message.

### Rollout controls (serving)

Config (`config/default.yaml`, overridable by env, hot-reloaded):

```yaml
rollout:
  stable: v1            # or read from models/CURRENT
  challenger: v2        # optional
  mode: off             # off | shadow | canary
  canary_percent: 10
```

- `shadow`: stable answers; challenger also scored; both scores logged to `reports/shadow/shadow_log.jsonl` (not returned).
- `canary`: if `hash(card_uid) % 100 < canary_percent` use challenger and return its result with its `model_version`.
- Rollback: set `mode: off` or point `CURRENT` back to the previous version; takes effect on next reload, no redeploy.

## 9. Drift

- Reference = training-split distribution (stored in model `metadata.json` or `models/vN/reference_stats.json`: quantile bin edges and bin proportions per monitored feature, plus score distribution).
- PSI = sum over bins of `(a - e) * ln(a / e)` with a small epsilon to avoid zeros. Monitored: `transaction_amt`, `txn_count_24h`, `amt_ratio_to_card_mean`, `c1`, `c13`, `d1`, `card_uid`-free categorical `product_cd` (use category proportions), and the model score.
- Status: `ok` < 0.1, `warn` 0.1 to 0.25, `critical` > 0.25.
- Simulated drift (`riskplat.drift.simulate`): for the last N test days (default last 7) multiply `transaction_amt` by a factor (default 3.0) and shift `product_cd` mix. Rows written with `simulated = true`. Labelled in all reports.

## 10. Agent layer

MCP server (stdio), package `riskplat.mcp_server`, official Python MCP SDK. All tools read-only.

| Tool | Input | Output |
|---|---|---|
| `score_transaction` | transaction fields (same as API request) | score, decision, model_version (calls scorer in-process, no Redis required) |
| `get_model_metrics` | optional `version` (default current) | metrics, threshold, train/val/test ranges, data source |
| `get_drift_summary` | optional `date` (default latest) | per-feature PSI and status, count of warn/critical |
| `list_risky_transactions` | `date`, `top_n` (default 10, max 100) | top-N by score from `predictions_daily` |

Agent (`riskplat.agent`): connects to the MCP server as a client, uses the Anthropic API (`ANTHROPIC_API_KEY`, model from `ANTHROPIC_MODEL`, default `claude-sonnet-5-5`), runs a tool-use loop with a max of 6 tool calls, and answers with explicit citations such as `(source: get_drift_summary, date=2018-04-28)`. System prompt forbids guessing numbers not returned by tools. `riskplat.agent.eval` runs `questions.yaml` (10 questions with expected tool names) and prints a pass/fail table.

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
| `REDIS_URL` | `redis://localhost:6379/0` | Redis |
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
| `ANTHROPIC_API_KEY` | (none) | agent only |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | agent model |

Precedence, lowest to highest: `config/default.yaml`, `.env`, process environment. Empty values (such as `GCP_PROJECT=` copied from `.env.example`) are ignored. Settings without an environment variable (`splits`, `drift` thresholds, `paths`) are edited in the YAML. `load_config()` in `riskplat.config` returns a typed, immutable object and raises `ConfigError` naming the offending variable when a value is invalid. Quote `"off"` in YAML: unquoted `off` is a boolean in YAML 1.1.

## 12. Make targets

`setup`, `lint`, `test`, `data-synth`, `data-check`, `train`, `validate`, `release`, `up` (compose), `down`, `backfill`, `serve`, `loadtest`, `drift`, `mcp`, `agent`, `agent-eval`, `demo` (runs the offline chain end to end).

## 13. Testing strategy

- Unit: calendar mapping, features (no leakage, past-only), PSI, threshold selection, cache key canonicalization.
- Parity: batch vs. online feature equality.
- Idempotency: run a batch date twice, compare outputs; warehouse partition counts equal.
- API contract: valid, invalid (422), Redis-down (200 + `degraded`), cache hit flag.
- Release gate: passes for good candidate, fails for a deliberately bad/leaky candidate.
- MCP: each tool called directly, read-only behaviour verified.
- Everything above runs offline in CI (DuckDB, fakeredis or a Redis service container).
