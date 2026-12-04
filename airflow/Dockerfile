# Airflow image with the riskplat package.
#
# Why two Python environments: the official Airflow constraints for 2.11 pin pandas 2.1.4,
# numpy 1.26 and pyarrow 22, while riskplat needs pandas >= 3.1, numpy >= 2.5 and pyarrow >= 26.
# Installing both in one environment is impossible, so:
#   * Airflow's own environment gets riskplat with --no-deps (enough for `import riskplat` and
#     for DAG files to read the config) plus the few light packages in airflow/requirements.txt.
#   * Task code runs in a separate virtualenv with the full riskplat dependencies, started by
#     @task.external_python (see docs/DECISIONS.md D26).
# Build context is the repository root (see docker-compose.yml); .dockerignore keeps data,
# models and .env out of the image.
FROM apache/airflow:2.11.2-python3.12

USER root
# LightGBM needs the OpenMP runtime, which the base image does not include.
# APT_CHECK_DATE=false is an escape hatch for hosts whose clock is behind: apt then refuses
# "Release file ... is not valid yet". Package signatures are still verified.
ARG APT_CHECK_DATE=true
RUN apt-get -o "Acquire::Check-Date=${APT_CHECK_DATE}" update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/riskplat \
    && chown airflow /opt/riskplat

USER airflow
ENV RISKPLAT_HOME=/opt/riskplat \
    RISKPLAT_PYTHON=/home/airflow/riskplat-venv/bin/python

# 1. Airflow environment: light packages, with the official constraints for this Airflow version.
ARG AIRFLOW_CONSTRAINTS=https://raw.githubusercontent.com/apache/airflow/constraints-2.11.2/constraints-3.12.txt
COPY airflow/requirements.txt /tmp/airflow-requirements.txt
RUN pip install --no-cache-dir -r /tmp/airflow-requirements.txt --constraint "${AIRFLOW_CONSTRAINTS}"

# 2. riskplat sources. docker-compose mounts ./src, ./config, ./models, ./data and ./reports
# over these paths at run time, so edits on the host show up without a rebuild.
COPY --chown=airflow pyproject.toml README.md* /opt/riskplat/
COPY --chown=airflow src /opt/riskplat/src

# 3. Separate virtualenv with the full riskplat dependencies (task code runs here).
RUN python -m venv /home/airflow/riskplat-venv \
    && /home/airflow/riskplat-venv/bin/pip install --no-cache-dir -e /opt/riskplat

# 4. riskplat in Airflow's own environment, without its dependencies (they conflict with the
# constraints above).
RUN pip install --no-cache-dir --no-deps -e /opt/riskplat
