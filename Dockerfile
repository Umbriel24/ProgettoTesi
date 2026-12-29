FROM docker.io/library/python:3.13-slim AS base

# Di default PyTorch per CPU. Per una GPU NVIDIA si usa compose.gpu.yaml.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    MPLCONFIGDIR=/tmp/matplotlib \
    TORCH_HOME=/work/data/torch

# PyTorch pesa molto più del resto: in un layer a parte non si riscarica a ogni modifica.
RUN pip install torch torchvision --index-url "$TORCH_INDEX"

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .


FROM base AS test
RUN pip install pytest
COPY tests ./tests
USER 1000:1000
CMD ["pytest", "-q", "-p", "no:cacheprovider"]


FROM base AS runtime
WORKDIR /work
RUN mkdir data outputs && chown -R 1000:1000 /work
USER 1000:1000
ENTRYPOINT ["dropstudy"]
CMD ["--help"]
