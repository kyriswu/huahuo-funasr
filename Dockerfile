# syntax=docker/dockerfile:1.7
ARG PYTHON_IMAGE=python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d
ARG BUILD_PROFILE=cpu

FROM ${PYTHON_IMAGE} AS base
ARG DEBIAN_MIRROR
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN if [ -n "${DEBIAN_MIRROR}" ]; then \
        sed -i "s|^URIs: http://deb\.debian\.org/|URIs: ${DEBIAN_MIRROR%/}/|" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates ffmpeg libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_TRUSTED_HOST

# A release builder can supply this named context with a verified funasr.tar.gz.
FROM scratch AS funasr-upstream-archive
FROM base AS funasr-source
COPY scripts/prepare_funasr.py /tmp/prepare_funasr.py
RUN --mount=from=funasr-upstream-archive,target=/mnt/upstream \
    if [ -e /mnt/upstream/funasr.tar.gz ]; then set -- --archive /mnt/upstream/funasr.tar.gz; fi \
    && python /tmp/prepare_funasr.py --output /opt/funasr-src "$@"

FROM base AS torch-dependencies
ARG BUILD_PROFILE
ARG TARGETARCH
ARG TORCH_WHEEL_MIRROR=https://download.pytorch.org/whl
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN --mount=type=cache,target=/root/.cache/pip \
    case "${BUILD_PROFILE}/${TARGETARCH}" in \
        cpu/amd64) \
            torch_variant=cpu; wheel_arch=x86_64; \
            torch_sha=cb06175284673a581dd91fb1965662ae4ecaba6e5c357aa0ea7bb8b84b6b7eeb; \
            torchaudio_sha=e54bd7fc9472019308097d99102df9acee22aa2451ae808d27840bc874320292 ;; \
        cpu/arm64) \
            torch_variant=cpu; wheel_arch=aarch64; torchaudio_version=2.8.0; \
            torch_sha=680129efdeeec3db5da3f88ee5d28c1b1e103b774aef40f9d638e2cce8f8d8d8; \
            torchaudio_sha=4573c6042950c20278e3608a9a38050ba0bc72e0049e1bbfd249caf859a8029b ;; \
        gpu/amd64) \
            torch_variant=cu128; wheel_arch=x86_64; \
            torch_sha=039b9dcdd6bdbaa10a8a5cd6be22c4cb3e3589a341e5f904cbb571ca28f55bed; \
            torchaudio_sha=f4409df567d0723a7a3a89d32c7552a17e0ff6f137ea26a0d268c665259b2995 ;; \
        *) echo "Unsupported image configuration: ${BUILD_PROFILE}/${TARGETARCH}" >&2; exit 1 ;; \
    esac \
    && wheel_dir="${TORCH_WHEEL_MIRROR%/}/${torch_variant}" \
    && torch_version="2.8.0%2B${torch_variant}" \
    && wheel_suffix="cp311-cp311-manylinux_2_28_${wheel_arch}.whl" \
    && python -m pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1 \
    && python -m pip install --no-deps \
        "${wheel_dir}/torch-${torch_version}-${wheel_suffix}#sha256=${torch_sha}" \
        "${wheel_dir}/torchaudio-${torchaudio_version:-${torch_version}}-${wheel_suffix}#sha256=${torchaudio_sha}"

FROM torch-dependencies AS dependencies
COPY requirements.txt constraints.txt constraints-cu128.txt /tmp/
COPY --from=funasr-source /opt/funasr-src /opt/funasr-src
RUN --mount=type=cache,target=/root/.cache/pip \
    cp /tmp/constraints.txt /tmp/constraints-selected.txt \
    && if [ "${BUILD_PROFILE}" = gpu ]; then cat /tmp/constraints-cu128.txt >> /tmp/constraints-selected.txt; fi \
    && sed '/^funasr==/d' /tmp/constraints-selected.txt > /tmp/dependency-lock.txt \
    && python -m pip install --timeout 30 --retries 3 -c /tmp/constraints-selected.txt -r /tmp/requirements.txt -r /tmp/dependency-lock.txt \
    && python -m pip wheel --no-build-isolation --no-deps /opt/funasr-src --wheel-dir /tmp/funasr-wheel \
    && python -m pip install --no-deps /tmp/funasr-wheel/*.whl \
    && python -m pip check \
    && python -m pip freeze > /opt/python-environment.txt \
    && cp /opt/funasr-src/UPSTREAM.json /opt/funasr-upstream.json \
    && rm -rf /opt/funasr-src /tmp/funasr-wheel

FROM dependencies AS runtime-dependencies
RUN --network=none --mount=type=bind,source=scripts/prune_runtime_dependencies.py,target=/tmp/prune_runtime_dependencies.py \
    python /tmp/prune_runtime_dependencies.py

# Model acquisition is independent of the GPU wheel download and needs no GPU.
FROM base AS models
WORKDIR /build
COPY model-lock.json ./
COPY scripts/download_models.py scripts/download_models.py
RUN --mount=type=cache,id=funasr-models-v1,target=/var/cache/funasr-models,sharing=locked \
    python scripts/download_models.py --lock model-lock.json --output /opt/models --cache-dir /var/cache/funasr-models

FROM base AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    MODEL_ROOT=/opt/models DATA_DIR=/data \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 \
    HF_HOME=/tmp/funasr-cache/huggingface MODELSCOPE_CACHE=/tmp/funasr-cache/modelscope \
    NUMBA_CACHE_DIR=/tmp/funasr-cache/numba OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
COPY --from=runtime-dependencies /opt/venv /opt/venv
COPY --from=dependencies /opt/python-environment.txt /opt/python-environment.txt
COPY --from=dependencies /opt/funasr-upstream.json /opt/funasr-upstream.json
COPY --from=models /opt/models /opt/models
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --no-create-home app \
    && mkdir -p /data/voiceprints /opt/app \
    && chown -R app:app /data /opt/app
WORKDIR /opt/app
COPY --chown=app:app app/ app/
COPY --from=models /build/model-lock.json /opt/app/model-lock.json
LABEL org.opencontainers.image.title="Fun-ASR-Nano offline speech service" \
      org.opencontainers.image.description="Offline ASR, speaker diarization and confirmed result delivery" \
      org.opencontainers.image.version="2.1.0" \
      org.opencontainers.image.source="https://github.com/modelscope/FunASR" \
      io.funasr.upstream.revision="be264e9382b4fef735536f3d278ee14514098a1a"
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4)"]
STOPSIGNAL SIGTERM
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "600", "--no-access-log"]

FROM runtime AS runtime-cpu
ENV DEVICE=cpu
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4)"]

FROM runtime AS runtime-gpu
ENV DEVICE=cuda:0 NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility NOISE_REVIEW=1

FROM runtime-${BUILD_PROFILE} AS configured-runtime
# Apply the Python-only diagnostics after copying the locked dependencies so
# a change to the diagnostics does not reinstall PyTorch and its CUDA wheels.
USER root
COPY requirements-noise-review.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --no-deps --only-binary=:all: --require-hashes -r /tmp/requirements-noise-review.txt
RUN --network=none --mount=type=bind,source=scripts/instrument_ctc_alignment.py,target=/tmp/instrument_ctc_alignment.py \
    python /tmp/instrument_ctc_alignment.py
USER 10001:10001

FROM configured-runtime AS test
USER root
COPY requirements-test.txt /tmp/requirements-test.txt
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install -r /tmp/requirements-test.txt
COPY --chown=app:app scripts/ scripts/
COPY --chown=app:app tests/ tests/
USER 10001:10001
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]

FROM configured-runtime AS release
ARG BUILD_PROFILE
RUN --network=none python - <<'PY'
import os
from pathlib import Path

import torch

from app.model_files import verify_models
from app.settings import Settings

profile = os.environ["BUILD_PROFILE"]
expected_cuda, expected_device = {"cpu": (None, "cpu"), "gpu": ("12.8", "cuda:0")}[profile]
if torch.version.cuda != expected_cuda or Settings.from_env().device != expected_device:
    raise RuntimeError(f"Unexpected PyTorch runtime or device for {profile!r}")
if profile == "gpu":
    required_arches = {"sm_75", "sm_80", "sm_90", "sm_100", "sm_120"}
    compiled_arches = set((torch._C._cuda_getArchFlags() or "").split())
    if missing_arches := required_arches - compiled_arches:
        raise RuntimeError(f"PyTorch lacks GPU kernels for {sorted(missing_arches)}")
verify_models(Path("/opt/models"), Path("/opt/app/model-lock.json"))
PY

FROM release AS production
