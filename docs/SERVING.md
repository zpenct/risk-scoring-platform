# Serving (online scoring API)

`POST /score` scores one transaction in real time. FastAPI app in `src/riskplat/serving/`, Redis for the response cache and the per-card history. The contract is in `ARCHITECTURE.md` section 8. This page covers how to run it, what can go wrong, and how it was measured.

## Run it

You need the `serving` extra (`pip install -e ".[serving]"`, or `make setup` then that) and a trained model in `models/` (`make train`). The API loads the model named in `models/CURRENT` at start-up.

**With Docker Compose (API + Redis):**

```powershell
make up                     # builds and starts everything, including Airflow
# or only what the API needs:
docker compose up -d --build --wait redis api
```

The API listens on `http://127.0.0.1:8000`. Interactive docs: `http://127.0.0.1:8000/docs`.

**On the host (Redis from compose):**

```powershell
docker compose up -d --wait redis
make serve                  # uvicorn on 127.0.0.1:8000, REDIS_URL from .env or the default
```

`make serve API_PORT=8001` changes the port. Without Redis the API still starts and answers every request with `degraded: true`.

## Try it

`docs/examples/score_request.json` is the request from `ARCHITECTURE.md` section 8.

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" --data "@docs/examples/score_request.json"
```

```bash
curl -s -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" --data @docs/examples/score_request.json
```

Answer (the score depends on the model you trained):

```json
{"transaction_id":3000001,"score":0.0343,"decision":"allow","model_version":"v1","cached":false,"degraded":false}
```

Send the same request again: `"cached": true` and the same score. Other endpoints:

```powershell
curl.exe -s http://127.0.0.1:8000/healthz       # {"status":"ok"}  the process is up
curl.exe -s http://127.0.0.1:8000/readyz        # model version, data source, Redis up or down
curl.exe -s http://127.0.0.1:8000/metrics-lite  # counters and latency percentiles
```

`/readyz` answers 200 as long as a model is loaded, also when Redis is down (it then says `"redis":"down"`). Without a model it answers 503.

## Request rules

Fields are the lower-case dataset column names. `transaction_id`, `transaction_dt`, `transaction_amt`, `product_cd`, `card1` and `c1` to `c14` are required (the dataset never leaves them empty). The other fields may be `null` or left out. Unknown fields, wrong types, `transaction_amt <= 0` and negative counts are rejected with HTTP 422 and one entry per problem in `detail`:

```json
{"detail":[{"type":"missing","loc":["body","transaction_amt"],"msg":"Field required","input":{}}]}
```

A category the model never saw in training (a new e-mail domain) is accepted and scored as "unknown".

## Settings

Set in `config/default.yaml`, overridden by `.env` or the environment (`ARCHITECTURE.md` section 11).

| Variable | Default | Effect |
|---|---|---|
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | Redis (compose sets `redis://redis:6379/0` for the `api` container) |
| `REDIS_TIMEOUT_MS` | `50` | most time one Redis call may take |
| `CACHE_ENABLED` | `true` | `false`: no cache reads or writes (card history still uses Redis) |
| `CACHE_TTL_SECONDS` | `300` | lifetime of a cached answer |
| `INFERENCE_TIMEOUT_MS` | `200` | budget for card id, history lookup and model call together |

Rollout (shadow, canary, hot reload, rollback): the `rollout` block of `config/default.yaml` and `models/CURRENT` are re-read every `RELOAD_SECONDS`; see `docs/RUNBOOK.md`. The compose `api` service mounts `reports/shadow/` read-write for the shadow log; on Linux hosts make that folder writable for uid 10001, otherwise shadow writes fail (counted in `/metrics-lite`, requests are not affected).

Cache key: `score:{model_version}:{sha256 of the request}`. Card history: sorted set `card:{card_uid}` (time as score, `{transaction_id}:{amount}` as member), newest 2000 events, 30 days.

## What happens when something is wrong

| Situation | Answer | Details |
|---|---|---|
| Invalid request | 422 | field-level messages |
| No model in `models/` | 503 on `/score` and `/readyz` | message says to run `make train` |
| Redis down, slow or hung | **200**, `degraded: true` | features fall back to `txn_count_24h = 0` and `amt_ratio_to_card_mean = 1.0`; the answer is not cached |
| Scoring takes longer than `INFERENCE_TIMEOUT_MS` (including time queued) | 503 | the API sheds load instead of answering late |
| Anything unexpected in the code | 500 | logged with a traceback |

How Redis problems are contained (decision D28 in `DECISIONS.md`): each Redis call has a deadline of `REDIS_TIMEOUT_MS` that also covers name resolution. In Docker, resolving `redis` while that container was stopped took about 4 seconds, which socket timeouts do not cover. After a failure Redis is skipped for 1 second, then one request tries again. A degraded answer is flagged and never stored in the cache.

Scoring runs on one worker thread (decision D29): more threads were slower in measurements. Requests queue for it, and a request that waited longer than the budget gets 503. To serve more traffic, run more API containers.

## Logs and counters

One line per request, no request body:

```text
score_request status=200 transaction_id=3000001 model_version=v1 cached=False degraded=False latency_ms=21.4
```

`GET /metrics-lite` returns JSON: `requests_total`, `scored_requests`, `errors_by_status`, `cache_hits`, `cache_misses`, `cache_hit_rate`, `degraded_requests` and `latency_ms` (`p50`, `p95`, `p99`, `max` over the last 10,000 requests). Counters start at zero when the process starts and belong to one process.

## Load test

```powershell
make up        # or: docker compose up -d --build --wait redis api
make loadtest  # about 6 minutes
```

`make loadtest LOADTEST_ARGS="--duration 30 --target-rps 15"` changes the run (`python loadtest/run.py --help` lists the options). The script recreates the `api` container for each scenario, flushes the Redis of this compose project, runs Locust headless with a warm-up, and writes `reports/loadtest/loadtest-<timestamp>.md` with p50, p95, p99, requests per second, failed requests, cache hit share and the machine specification. The raw per-request samples are in `reports/loadtest/raw/<timestamp>/`.

| Scenario | What changes |
|---|---|
| A | `CACHE_ENABLED=false` |
| B | cache enabled |
| C | cache enabled, the Redis container is stopped 20 s into the measured minute |

Default traffic: 20 users sending 20 requests per second together at random intervals, 30% of requests repeating one of the last 200 requests. It stays below what one process can score (about 30 to 45 requests per second on the development laptop) so latency shows the cost of a request more than a queue.

Numbers of the run on 2026-12-06 (Windows 11 laptop, Core i9-11900H, 16 threads, 15.7 GiB RAM, Docker Desktop with 16 CPUs; Locust, API and Redis on the same machine; real IEEE-CIS data, model v1; 60 s measured per scenario after 10 s warm-up). Full report: `reports/loadtest/loadtest-20261206T171452Z.md`.

| Scenario | Requests | RPS | p50 ms | p95 ms | p99 ms | Failed |
|---|---|---|---|---|---|---|
| A: cache disabled | 1020 | 17.0 | 32.3 | 136.7 | 239.2 | 8 |
| B: cache enabled | 1066 | 17.8 | 28.3 | 110.3 | 224.6 | 4 |
| C: Redis stopped mid-run | 1051 | 17.5 | 28.7 | 142.7 | 207.9 | 0 |

Reading them:

- Cache hits (29% of requests in B) took p50 12 ms against 35 ms for scored requests. The mean fell from 48 ms to 41 ms and p95 from 137 ms to 110 ms.
- In C all 658 requests that started after Redis was down were answered 200 with `degraded: true` (p95 141 ms). The API's own degraded counter (671) matched what Locust saw.
- The failed requests in A and B are `503` answers for requests that waited more than 200 ms for the single scoring worker. They happen in short stalls on the shared laptop and are not related to Redis. Their number differs from run to run (earlier runs of the same script had A between 0 and 16).
- p95 and p99 are well above the median. The p95 target of 100 ms was **not** met in this run for the cache-less path and only narrowly missed with the cache. One process is the limit; this is a laptop measurement, not a service-level claim.
- A run is one sample. Differences of a few milliseconds between scenarios are noise.

## Development notes

- Offline tests use `fakeredis` and FastAPI's `TestClient`: `pytest tests/unit/test_api_contract.py tests/unit/test_cache.py tests/unit/test_degradation.py tests/unit/test_metrics_lite.py tests/integration/test_serving_e2e.py`.
- The feature code is `riskplat.features`, the same module as batch and training. `tests/unit/test_api_contract.py` and `test_degradation.py` prove that online scores equal batch scores to 1e-9, including card history read back from Redis.
- Model hot reload, shadow and canary traffic, and `POST /admin/reload` are described in [`RUNBOOK.md`](RUNBOOK.md) and decisions D30 to D32 in [`DECISIONS.md`](DECISIONS.md).
