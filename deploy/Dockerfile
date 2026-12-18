# Daily schedule run (deploy/run_daily.py). Build from the repository root:
#   docker build -f deploy/Dockerfile -t daily-schedule .
# What enters the build context is listed in /.dockerignore.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends coinor-cbc \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Project 01 with its `data` extra (pvlib, xlrd); dependencies come from its pyproject.toml.
COPY projects/01-prosumer-pv-bess-mpc-rl/pyproject.toml projects/01-prosumer-pv-bess-mpc-rl/
COPY projects/01-prosumer-pv-bess-mpc-rl/src projects/01-prosumer-pv-bess-mpc-rl/src
RUN pip install -e "projects/01-prosumer-pv-bess-mpc-rl[data]" tzdata

COPY datakit/__init__.py datakit/datakit.py datakit/
COPY projects/01-prosumer-pv-bess-mpc-rl/reports/rolling_eval/rolling_eval_terminal_values.csv \
     projects/01-prosumer-pv-bess-mpc-rl/reports/rolling_eval/
COPY deploy/run_daily.py deploy/

# The standard load profile table is not committed: fetch it once, at build time.
RUN python -c "from prosumer.data.slp import fetch_h0_table; fetch_h0_table('/app/projects/01-prosumer-pv-bess-mpc-rl/data/raw/slp')"

# Fail the build, not the daily run, if the CBC that PuLP calls does not work here.
RUN python -c "import pulp; m = pulp.LpProblem(); x = pulp.LpVariable('x', 1); m += x; m.solve(pulp.PULP_CBC_CMD(msg=False)); assert x.value() == 1"

ENTRYPOINT ["python", "/app/deploy/run_daily.py"]
