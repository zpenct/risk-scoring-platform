# Runbook: releasing and rolling back a model

How to move a candidate model (example: `v2`) into production next to the model that is live now (`v1`), and how to undo it. Every step has a number to check. The numbers are **starting values and assumptions**, not business data (see "Where the numbers come from"). Change them in this file when real traffic says otherwise.

Terms: the **stable** model is the one named in `models/CURRENT`. The **challenger** is `rollout.challenger` in `config/default.yaml`. The API re-reads both every `RELOAD_SECONDS` (default 10 s) and on `POST /admin/reload`. Nothing here restarts or rebuilds the API container.

```text
validate ──► shadow ──► canary 10% ──► promote (CURRENT=v2) ──► watch
   │            │            │                  │
   └────────────┴────────────┴──────────────────┴──► rollback at any point
```

## 0. Before you start

- Both versions exist in `models/` (`make train`, or train the candidate into `models/v2/`). `make train` resets `models/CURRENT` to `v1`.
- The API is up and ready: `curl.exe -s http://127.0.0.1:8000/readyz` shows `"model_version":"v1"` and `"rollout":{"mode":"off",...}`.
- Settings live in the `rollout` block of `config/default.yaml`. The compose `api` container mounts `config/` and `models/` read-only, so you edit them on the host and the running container sees the change.
- A `ROLLOUT_*` variable in the **process environment** wins over the file and cannot change while the process runs. The compose file does not pass any, so edit the YAML. On the host, `.env` is read again at every reload.
- Quote the mode in YAML: `mode: "off"` (an unquoted `off` is a boolean).

Ask the API to reload now instead of waiting up to 10 s. The endpoint answers only to loopback addresses, and a request from the Docker host reaches the container from the bridge gateway (`172.18.0.1` here), so call it from inside the container:

```powershell
docker compose exec -T api python -c "import urllib.request as u; print(u.urlopen(u.Request('http://127.0.0.1:8000/admin/reload', method='POST')).read().decode())"
```

With `make serve` on the host you can use `curl.exe -s -X POST http://127.0.0.1:8000/admin/reload` directly.

## 1. Validate (gate)

```powershell
make validate
```

The same gate runs as an Airflow DAG with `make release` (Airflow must be up, see `make up`; it runs the `model_release` DAG in the scheduler container) or from the Airflow UI with "Trigger DAG w/ config". Both write the same report and fail when a blocking check fails. Neither changes `models/CURRENT`.

**Go** only if it exits 0 and writes a report in `reports/releases/` whose verdict is PASS (parity, PR-AUC not worse than the champion, lower cost on test, leakage checks). Any failed check: stop, fix the candidate, do not continue.

## 2. Shadow

The stable model answers every request. The challenger scores the same transaction afterwards. Both scores are appended to `reports/shadow/shadow_log.jsonl`. Responses do not change.

```yaml
rollout:
  stable: v1
  challenger: v2
  mode: "shadow"
  canary_percent: 10
```

Check `GET /readyz` shows `"mode":"shadow"`. Send traffic. A cached answer is not scored again, so the log grows with new transactions only.

When at least **1,000 comparisons** are logged, compare the two models:

```powershell
@'
import json, pandas as pd
rows = pd.read_json("reports/shadow/shadow_log.jsonl", lines=True)
stable, challenger = rows.stable_version.iloc[0], rows.challenger_version.iloc[0]
thr = {v: json.load(open(f"models/{v}/metadata.json"))["threshold"] for v in (stable, challenger)}
a, b = rows.stable_score >= thr[stable], rows.challenger_score >= thr[challenger]
print("comparisons       ", len(rows))
print("block rate stable ", round(a.mean(), 4), " challenger", round(b.mean(), 4))
print("block-rate ratio  ", round(b.mean() / a.mean(), 2) if a.mean() else "stable blocks nothing")
print("decision agreement", round((a == b).mean(), 4))
print("spearman          ", round(rows.stable_score.corr(rows.challenger_score, method="spearman"), 3))
print("mean score        ", round(rows.stable_score.mean(), 4), round(rows.challenger_score.mean(), 4))
'@ | .venv\Scripts\python.exe -
```

Also read `GET /metrics-lite`: `shadow.failed` and `shadow.dropped`.

| Check | Go to canary if |
|---|---|
| Comparisons logged | at least 1,000 |
| `shadow.failed` | 0 |
| `shadow.dropped` / (`shadow.logged` + `shadow.dropped`) | at most 5% |
| Decision agreement | at least 85% |
| Block-rate ratio (challenger / stable) | between 0.5 and 2.0 |
| Challenger block rate | at most 20% (`release.alert_rate_max`) and at least 0.1% (`release.alert_rate_min`) |
| Spearman correlation of the two scores | at least 0.4 |

If one fails, stop and set `mode: "off"` (step 6). Investigate before trying again.

## 3. Canary 10%

A card goes to the challenger when `sha256(card_uid) % 100 < canary_percent`. The same card always meets the same model, and the response shows the version that answered.

First save a baseline, because `/metrics-lite` counts since the API started:

```powershell
curl.exe -s http://127.0.0.1:8000/metrics-lite | Out-File reports/shadow/baseline.json -Encoding ascii
```

```yaml
rollout:
  mode: "canary"
  canary_percent: 10
```

Check `/readyz` shows `"mode":"canary","canary_percent":10`. Wait until `by_model_version.v2.scored` has grown by at least **1,000** since the baseline. Read the counters again and compute everything from the **difference** to the baseline.

Watch criteria (all from `/metrics-lite`):

| Signal | Formula | Hold (keep 10%, do not promote) | Roll back now |
|---|---|---|---|
| Error rate | 5xx in `errors_by_status` / `requests_total` | above 0.1% | above 1% (over at least 100 requests) |
| Degraded rate | `degraded_requests` / `scored_requests` | above baseline + 0.5 points | above 5% |
| p95 latency | `latency_ms.p95` | above 100 ms (the p95 target) or above 1.5 x baseline p95 | above 200 ms (`INFERENCE_TIMEOUT_MS`) |
| Alert-rate shift | (`by_model_version.v2.blocked` / `.scored`) / (same for `v1`) | outside 0.5 to 2.0 | outside 0.33 to 3.0 |
| Canary traffic share | `v2.scored` / (`v1.scored` + `v2.scored`) | far from the configured percent (more than 5 points off with at least 1,000 requests) means the cards are not evenly spread; investigate | none |

Latency and error counters cover all traffic, not only the canary share. At 10% a bad challenger moves them less than a bad stable model would, so also read the API log lines `score_request ... model_version=v2 ...`.

**Go to promotion** only when 1,000 canary requests have been seen, no row is in "Hold" or "Roll back now", and the canary has run for at least 30 minutes.

## 4. Promote

Point `CURRENT` at the candidate and switch the canary off. `set_current` refuses a version that has no model:

```powershell
.venv\Scripts\python.exe -c "from pathlib import Path; from riskplat.models.registry import set_current; set_current('v2', Path('models'))"
```

```yaml
rollout:
  stable: v2          # only the fallback when CURRENT is unreadable
  challenger: v1      # keep the previous version for a quick canary back
  mode: "off"
```

Reload (or wait 10 s) and verify: `/readyz` shows `"model_version":"v2"` and `"mode":"off"`, and `curl.exe -s -X POST` of the example request answers `"model_version":"v2"`.

Afterwards, once: score the batch dates again with the new stable model and refresh drift (the drift monitor refuses dates scored by another version):

```powershell
make backfill
make drift
```

Watch the same numbers as in step 3 for the next 30 minutes. Criteria: error rate at most 0.1%, degraded rate at most baseline + 0.5 points, p95 at most 100 ms.

## 5. Keep the old model

Do not delete `models/v1/`. Rolling back needs it.

## 6. Roll back

Rollback needs no redeploy and no restart. Do the quickest matching action:

| Situation | Action |
|---|---|
| Shadow or canary misbehaves | set `mode: "off"` in `config/default.yaml` |
| After promotion `v2` misbehaves | point `CURRENT` back and set `mode: "off"` |

```powershell
.venv\Scripts\python.exe -c "from pathlib import Path; from riskplat.models.registry import set_current; set_current('v1', Path('models'))"
```

Reload (or wait up to 10 s; measured 6 to 10 s in the compose stack) and verify:

1. `curl.exe -s http://127.0.0.1:8000/readyz` shows `"model_version":"v1"` and `"rollout":{"mode":"off","challenger":null,...}`.
2. A test request answers `"model_version":"v1"`. Cached answers carry the version that made them, and the cache key contains the version, so a rollback never serves a `v2` score as `v1`.
3. `/metrics-lite` error and degraded rates return below the step 3 "Hold" values within 5 minutes.

If the reload does not change anything, read the API log: `rollout_reload_failed` (config unreadable or `CURRENT` names a model that is missing; the old state keeps running) or `rollout_challenger_unavailable`. If `/readyz` still shows the wrong version after 30 s, restart the container (`docker compose restart api`); this is the last resort and loses the in-process counters.

After a promotion, also re-run the batch dates of the days that `v2` scored (`make backfill`, then `make drift`), so that `predictions_daily` and `drift_daily` agree with the model in `CURRENT`.

## Where the numbers come from

- 1,000 comparisons and 1,000 canary requests: enough for a block rate near 3% to carry about 30 events, so the ratio is not dominated by one or two decisions. This is a judgement, not a power calculation.
- Replay of `v1` against `v2` on the real IEEE-CIS test split (92,427 transactions, offline, not shadow traffic): decision agreement 92.6%, block rate 3.66% (`v1`) and 6.78% (`v2`), ratio 1.85, Spearman 0.536. The shadow thresholds above (85%, 0.5 to 2.0, 0.4) are set so that this known-good promotion passes with some room, and a model that disagrees much more fails. Treat them as starting values.
- 100 ms and 200 ms: the p95 target (under 100 ms) and the inference budget (`INFERENCE_TIMEOUT_MS`, default 200 ms).
- 0.1% and 1% error rate, 0.5 and 5 points degraded rate, 30 minutes: assumptions. The 503 answers of the load test under overload are the reason the error limits are not zero.
