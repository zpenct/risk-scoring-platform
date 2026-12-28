# Hosting the dashboard publicly

The dashboard (`make ui`) can run on [Streamlit Community Cloud](https://share.streamlit.io) on the results of a local run. The models, the warehouse and the data are git-ignored, so the hosted app downloads them as one bundle from a **private** Hugging Face dataset repository at start-up (decision D40). Nothing is trained on the server.

What visitors get: every dashboard page, including the scoring playground. The live agent is off; the agent page shows the last recorded evaluation instead. All visitors share one in-memory Redis in the playground. There is no login, and nothing a visitor does is stored.

Before you publish real IEEE-CIS results, check the competition's data rules on Kaggle yourself. The bundle stays private, but the public pages show individual transactions (the riskiest ones of a day, and the ones opened in the playground).

## 1. Build the results locally

You need trained models, a filled warehouse and the reports, as for `make ui`:

```powershell
make train ; make validate ; make backfill ; make drift
make ui          # check that the pages look right
```

## 2. Hugging Face: a private repository and a token

1. Create an account at <https://huggingface.co>.
2. Create a dataset repository: **New** > **Dataset**, a name such as `risk-scoring-bundle`, visibility **Private**. (`make bundle` also creates it as private if it does not exist, and refuses to upload to a public one.)
3. Create two tokens at **Settings** > **Access Tokens**:
   - `riskplat-upload`, type **Write**, for your machine.
   - `riskplat-read`, type **Fine-grained**, with only **Read access to contents** of that one repository, for the app.
4. Put the write token and the repository in `.env` (git-ignored):

   ```text
   HF_BUNDLE_REPO=<your-user>/risk-scoring-bundle
   HF_TOKEN=<the write token>
   ```

## 3. Upload the bundle

```powershell
pip install -e ".[hosted]"
make bundle
```

This packs `models/`, `data/warehouse.duckdb`, `reports/` (Markdown and figures) and a manifest with a SHA-256 checksum of every file into `data/bundle/bundle.tar.gz` and uploads it. Run it again after every new local run; the app picks up the new bundle when it restarts. `make bundle BUNDLE_ARGS=--no-upload` only builds the file.

To check the bundle before deploying, run the app on the local file:

```powershell
$env:UI_HOSTED="true"; $env:UI_BUNDLE_PATH="data/bundle/bundle.tar.gz"; make ui
```

## 4. Streamlit Community Cloud

1. Sign in at <https://share.streamlit.io> with GitHub.
2. **Create app** > **Yup, I have an app**, then:
   - Repository: this repository, branch `main`.
   - Main file path: `src/riskplat/ui/app.py`.
   - App URL: a subdomain of your choice.
3. **Advanced settings**: Python version **3.12**, and in **Secrets**:

   ```toml
   UI_HOSTED = "true"
   HF_BUNDLE_REPO = "<your-user>/risk-scoring-bundle"
   HF_TOKEN = "<the read token>"
   ```

4. **Deploy**. The first build installs the dependencies from `requirements.txt` (the package with the `serving`, `ui` and `hosted` extras) and `packages.txt` (the OpenMP runtime LightGBM needs), which takes a few minutes. The first page view then downloads the bundle.

Every push to `main` redeploys the app. `requirements.txt` installs the package in editable mode, so code changes take effect without a reinstall. A new bundle needs a restart: **Manage app** > **Reboot app**.

## Troubleshooting

| Message | Cause |
|---|---|
| `Hosted mode needs HF_BUNDLE_REPO and HF_TOKEN` | the secrets are missing or misspelled |
| `The bundle could not be downloaded` | wrong repository name, or the token has no read access to it |
| `Checksum mismatch` | the upload was interrupted; run `make bundle` again |
| `... is public` (from `make bundle`) | make the Hugging Face repository private first |
| an import error for `lightgbm` | `packages.txt` was not picked up; it must be in the repository root |
