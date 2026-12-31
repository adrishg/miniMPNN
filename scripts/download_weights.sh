#!/usr/bin/env bash
# Download MiniMPNN v0.2 production checkpoint (GitHub Release) and upstream LigandMPNN base weights,
# then verify SHA256 checksums against `weights/SHA256SUMS.txt`.

set -euo pipefail
mkdir -p weights data/raw/base_weights

MINIMPNN_URL="${MINIMPNN_V02_URL:-https://github.com/adrishg/miniMPNN/releases/download/v0.2.0/minimpnn_v0_2.pt}"
LIGANDMPNN_URL="${LIGANDMPNN_BASE_URL:-https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_010_25.pt}"

if [[ ! -f weights/minimpnn_v0_2.pt ]]; then
  echo "Downloading MiniMPNN v0.2 checkpoint..."
  curl -fL "$MINIMPNN_URL" -o weights/minimpnn_v0_2.pt
else
  echo "weights/minimpnn_v0_2.pt already present; skipping download."
fi

if [[ ! -f data/raw/base_weights/ligandmpnn_v_32_010_25.pt ]]; then
  echo "Downloading base LigandMPNN checkpoint..."
  curl -fL "$LIGANDMPNN_URL" -o data/raw/base_weights/ligandmpnn_v_32_010_25.pt
else
  echo "data/raw/base_weights/ligandmpnn_v_32_010_25.pt already present; skipping download."
fi

echo "Verifying SHA256 checksums..."
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c weights/SHA256SUMS.txt
else
  shasum -a 256 -c weights/SHA256SUMS.txt
fi
echo "[OK] All production checkpoints verified."
