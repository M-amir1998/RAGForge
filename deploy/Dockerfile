# syntax=docker/dockerfile:1
#
# RAGForge HTTP service (core + serve + telemetry extras, NumPy dense backend).
# Build from the repository root:
#     docker build -f deploy/Dockerfile -t ragforge:dev .
#
# The image contains no index, no documents and no model weights. Mount an
# index directory built with `ragforge ingest` and a config file at run time.
#
# Base image policy: official python slim image, pinned to a minor version
# here; pin the digest (python:3.12-slim@sha256:...) for reproducible builds.

FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir build && python -m build --wheel --outdir /dist

FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
COPY --from=build /dist/*.whl /tmp/
RUN WHEEL="$(ls /tmp/*.whl)" \
    && pip install --no-cache-dir "${WHEEL}[serve,telemetry]" \
    && rm -rf /tmp/*.whl \
    && useradd --create-home --uid 10001 ragforge \
    && mkdir -p /data && chown ragforge:ragforge /data
USER ragforge
WORKDIR /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"]
# Inside the container the service must listen on all interfaces; the compose
# file publishes the port on the host's loopback address only.
CMD ["ragforge", "serve", "--config", "/data/ragforge.yaml", "--host", "0.0.0.0", "--port", "8000"]
