# Optional setup

`make setup` and `make demo` need nothing from this page: they run on synthetic data, DuckDB and an in-memory Redis. This page covers what you need for the opt-in parts: Docker, the real dataset, BigQuery and the analyst agent.

## Docker (Airflow, API container, load test)

Start Docker Desktop and wait until it reports "running". Check:

```powershell
docker info
```

If this prints server details (not an error), Docker is ready. Give Docker at least 4 GB RAM (Settings → Resources); Airflow needs it. Then `make up` starts Airflow, Postgres, Redis and the API.

## Real data (Kaggle IEEE-CIS)

Needed only for the real-data results.

1. Create or log in to a Kaggle account.
2. Open the "IEEE-CIS Fraud Detection" competition page and click **Join Competition** to accept the rules.
3. Download `train_transaction.csv` and `train_identity.csv` (about 650 MB zipped).
4. Unzip them into `data/raw/`. They are git-ignored; do not commit them.
5. Verify with `make data-check`. It must report both files as OK and a day range of exactly 0 to 181.
6. Switch the pipeline to the real data: set `DATA_SOURCE=real` in `.env`.

## BigQuery sandbox

Needed only to run the warehouse on real BigQuery instead of DuckDB.

No credit card or billing is needed. Free-tier limits at the time of writing: about 10 GB storage, 1 TB queries per month, tables expire after 60 days, no streaming inserts. Check Google's current documentation.

1. Sign in to the Google Cloud Console with a Google account.
2. Create a new project. Do **not** enable billing. Note the project id.
3. Open BigQuery in that project (this activates the sandbox).
4. Create a dataset named `risk_scoring`.
5. Create a service account with the roles **BigQuery Data Editor** and **BigQuery Job User**, create a JSON key and save it **outside the repo** (for example `D:\secrets\gcp-risk.json`).
   - If the sandbox blocks service-account keys in your project, use `gcloud auth application-default login` (Google Cloud CLI) instead; no key file is needed then.
6. Set in `.env`:

   ```text
   WAREHOUSE_BACKEND=bigquery
   GCP_PROJECT=<your-project-id>
   BQ_DATASET=risk_scoring
   GOOGLE_APPLICATION_CREDENTIALS=D:\secrets\gcp-risk.json
   ```

7. Verify with `make bq-check` (writes a scratch table twice, checks one copy remains, deletes it).
8. Optional: run `make bq-live`. It backfills 32 days of **synthetic** data into `features_daily`, `predictions_daily` and `drift_daily` of your dataset, compares them with a DuckDB run and checks idempotency. It takes about 7 minutes and ends with `BQ LIVE PASS` or `BQ LIVE FAIL`.

Two things to know about the sandbox:

- **The sandbox silently drops partitions older than 60 days.** A load into `table$20180430` reports success and the partition is gone. The real test period (April and May 2018) therefore cannot be stored. `make bq-live` shifts the synthetic calendar so that the last test day is today; do not read its dates as transaction dates.
- Your computer's clock must be correct. With a clock several hours off, Google rejects the credentials with `invalid_grant: Invalid JWT ... iat and exp`.

## LLM API key (analyst agent)

Needed only for `make agent` and `make agent-eval`. The MCP server and its tests do not need a key.

The agent uses DeepSeek by default (decision D34).

1. Create an API key on the DeepSeek platform (platform.deepseek.com) and top up a small balance.
2. Put it in `.env` as `LLM_API_KEY=...`. `LLM_BASE_URL` and `LLM_MODEL` already default to `https://api.deepseek.com/anthropic` and `deepseek-flash`. Never commit `.env`.

To use Claude instead, set `LLM_BASE_URL=https://api.anthropic.com`, `LLM_MODEL=<a Claude model id>` and `LLM_API_KEY=<Anthropic key>`. Set `agent.temperature: null` in `config/default.yaml` if the model rejects it.
