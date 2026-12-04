FROM python:3.12.7-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

FROM base AS builder

RUN pip install --no-deps setuptools==75.6.0 wheel==0.45.1
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --no-deps --no-build-isolation -w /wheels .

FROM base AS runtime

COPY requirements.lock ./
COPY --from=builder /wheels /wheels
RUN pip install --no-deps -r requirements.lock && \
    pip install --no-deps /wheels/*.whl && \
    rm -rf /wheels

COPY data ./data

RUN groupadd --system appgroup && useradd --system --gid appgroup --create-home appuser
USER appuser

ENTRYPOINT ["bond-engine"]
CMD ["evaluate", "--data-dir", "data"]

FROM runtime AS test

USER root
ENV PYTEST_ADDOPTS="-o cache_dir=/tmp/pytest_cache" \
    HYPOTHESIS_DATABASE_DIRECTORY=/tmp/hypothesis
COPY pyproject.toml requirements-dev.lock ./
RUN pip install --no-deps -r requirements-dev.lock
COPY tests ./tests
USER appuser

ENTRYPOINT []
CMD ["pytest", "-v"]
