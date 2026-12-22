# Daemonless rootless multi-stage OCI Containerfile for Podman / Buildah (0% Docker daemon)
FROM ghcr.io/astral-sh/uv:0.6.14 AS uv_bin
FROM docker.io/library/node:22-bookworm-slim AS node_bin

FROM docker.io/library/rust:1.85-slim-bookworm AS builder
COPY --from=uv_bin /uv /usr/local/bin/uv
WORKDIR /src
COPY pyproject.toml README.md ./
COPY schemas ./schemas
COPY rust_core ./rust_core
COPY src ./src

RUN uv venv --python 3.12 /opt/build-venv \
    && uv pip install --python /opt/build-venv/bin/python maturin \
    && /opt/build-venv/bin/maturin build --release -i /opt/build-venv/bin/python --out /wheels

FROM docker.io/library/python:3.12.9-slim-bookworm AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv_bin /uv /usr/local/bin/uv
COPY --from=node_bin /usr/local/bin/node /usr/local/bin/node
COPY --from=builder /wheels/*.whl /tmp/wheels/

RUN uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu torch \
    && uv pip install --system --no-cache /tmp/wheels/*.whl \
    && rm -rf /tmp/wheels

WORKDIR /app
COPY mcp ./mcp
COPY schemas ./schemas

RUN groupadd -g 10001 aegis \
    && useradd -u 10001 -g 10001 -m -s /sbin/nologin aegis \
    && chown -R 10001:10001 /app

USER 10001:10001
ENV AEGIS_PYTHON=python3 PYTHONUNBUFFERED=1
EXPOSE 8787
ENTRYPOINT ["aegis-mi"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8787"]
