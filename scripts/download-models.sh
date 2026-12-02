#!/usr/bin/env bash
set -euo pipefail

# One-click downloader and verifier for Inkling 2 Mini Full IQ4_NL + DSpark Q4_K GGUFs.
# Usage: ./scripts/download-models.sh [all|uncensored|aligned] [auto|hf|github]

VARIANT=${1:-all}
SOURCE=${2:-auto}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
MODEL_DIR=${INKLING_MODEL_DIR:-"$REPO_ROOT/models"}
HF_REPO=${INKLING_HF_REPO:-"Smashdowne/Inkling-2-Mini-R9700-IQ4_NL"}
GH_REPO=${INKLING_GH_REPO:-"edsmashd/inkling-2-mini-r9700-optimized"}
GH_TAG=${INKLING_GH_TAG:-"v1.0.0"}

mkdir -p "$MODEL_DIR"

verify_sha() {
  local file="$1"
  local base
  base=$(basename "$file")
  if [ -f "$REPO_ROOT/checksums/SHA256SUMS.txt" ] && grep -q " $base$" "$REPO_ROOT/checksums/SHA256SUMS.txt"; then
    local expected
    expected=$(grep " $base$" "$REPO_ROOT/checksums/SHA256SUMS.txt" | awk '{print $1}')
    local actual
    actual=$(sha256sum "$file" | awk '{print $1}')
    if [ "$expected" != "$actual" ]; then
      echo "ERROR: SHA-256 mismatch for $base (expected $expected, got $actual)" >&2
      exit 1
    fi
    echo "[OK] SHA-256 verified: $base"
  fi
}

fetch_file() {
  local name="$1"
  local parts="$2"
  local dest="$MODEL_DIR/$name"
  if [ -f "$dest" ]; then
    echo "[Skip] Already present, checking SHA-256: $name"
    verify_sha "$dest"
    return 0
  fi

  if [ "$SOURCE" = "auto" ] || [ "$SOURCE" = "hf" ]; then
    local hf_url="https://huggingface.co/$HF_REPO/resolve/main/$name"
    echo "[HF] Downloading $name..."
    if curl -L --fail --retry 3 --retry-delay 3 -C - -o "$dest.downloading" "$hf_url"; then
      mv -f "$dest.downloading" "$dest"
      verify_sha "$dest"
      return 0
    fi
    rm -f "$dest.downloading"
    if [ "$SOURCE" = "hf" ]; then
      echo "ERROR: Hugging Face download failed for $name" >&2
      exit 1
    fi
    echo "HF failed, falling back to GitHub Releases..."
  fi

  if [ "$parts" -eq 1 ]; then
    curl -L --fail --retry 3 --retry-delay 3 -C - -o "$dest.downloading" \
      "https://github.com/$GH_REPO/releases/download/$GH_TAG/$name"
    mv -f "$dest.downloading" "$dest"
  else
    : > "$dest.stitching"
    for i in $(seq -w 1 "$parts"); do
      local pname="${name}.part${i}"
      local ppath="$MODEL_DIR/$pname"
      echo "[GitHub] Downloading $pname..."
      curl -L --fail --retry 3 --retry-delay 3 -C - -o "$ppath" \
        "https://github.com/$GH_REPO/releases/download/$GH_TAG/$pname"
      cat "$ppath" >> "$dest.stitching"
      rm -f "$ppath"
    done
    mv -f "$dest.stitching" "$dest"
  fi
  verify_sha "$dest"
}

if [ "$VARIANT" = "uncensored" ] || [ "$VARIANT" = "all" ]; then
  fetch_file "Inkling-2-Mini-Uncensored-IQ4_NL-fast.gguf" 8
fi
if [ "$VARIANT" = "aligned" ] || [ "$VARIANT" = "all" ]; then
  fetch_file "Inkling-2-Mini-Aligned-IQ4_NL-fast.gguf" 8
fi
fetch_file "Inkling-2-Mini-DSpark-Q4_K.gguf" 1
if [ "$VARIANT" = "all" ]; then
  fetch_file "inkling2-imatrix.gguf" 1
fi

echo "Done! Models ready in $MODEL_DIR"
