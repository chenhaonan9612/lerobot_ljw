#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}/deploy"

IMAGE_NAME="lerobotpi0:jp5"

cat > Dockerfile <<'EOF'
FROM nvcr.io/nvidia/l4t-ml:r35.6.0-py3

WORKDIR /opt/lerobot

RUN apt-get update && apt-get install -y \
    python3.10 python3.10-venv python3.10-dev \
    && rm -rf /var/lib/apt/lists/*

COPY .. /opt/lerobot

RUN python3.10 -m venv /opt/venv \
    && . /opt/venv/bin/activate \
    && pip install --upgrade pip \
    && pip install --extra-index-url https://developer.download.nvidia.com/compute/redist/jp/v51 \
        torch==2.1.0+nv23.12 torchvision==0.16.0+nv23.12 \
    && pip install -e /opt/lerobot \
    && pip install "lerobot[pi]"

ENV PATH="/opt/venv/bin:${PATH}"

CMD ["bash"]
EOF

docker build -t "${IMAGE_NAME}" -f Dockerfile .

docker run --rm -it --runtime nvidia \
  --network host \
  -v /dev:/dev \
  -v "${REPO_ROOT}:/opt/lerobot" \
  "${IMAGE_NAME}"
