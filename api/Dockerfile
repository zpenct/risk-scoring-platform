# Scoring API image (FastAPI + uvicorn). Build context is the repository root (see
# docker-compose.yml); .dockerignore keeps data, models and .env out of the image.
# docker-compose mounts ./src, ./config and ./models over /opt/riskplat at run time, so a new
# model version or a code edit shows up without a rebuild (restart the container for code).
FROM python:3.12.16-slim-bookworm

# LightGBM needs the OpenMP runtime, which the slim image does not include.
# APT_CHECK_DATE=false is an escape hatch for hosts whose clock is behind: apt then refuses
# "Release file ... is not valid yet". Package signatures are still verified.
ARG APT_CHECK_DATE=true
RUN apt-get -o "Acquire::Check-Date=${APT_CHECK_DATE}" update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 api

WORKDIR /opt/riskplat
COPY pyproject.toml README.md* ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[serving]"

USER api
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["uvicorn", "riskplat.serving.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
