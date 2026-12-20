#!/usr/bin/env bash
set -euo pipefail

# One-click Linux ROCm build script for SaloQT/rdna4-amd-infer + Wave 14B patches & MITNC-1.0 kernels.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
UPSTREAM_DIR=${1:-"$REPO_ROOT/build/rdna4-amd-infer-src"}
OUT_BIN_DIR=${2:-"$REPO_ROOT/build/rdna4-bin"}

echo "[1/5] Preparing SaloQT/rdna4-amd-infer @ 0a45dc7..."
if [ ! -d "$UPSTREAM_DIR/.git" ]; then
  mkdir -p "$(dirname "$UPSTREAM_DIR")"
  git clone https://github.com/SaloQT/rdna4-amd-infer.git "$UPSTREAM_DIR"
fi
git -C "$UPSTREAM_DIR" fetch origin || true
git -C "$UPSTREAM_DIR" reset --hard 0a45dc7
git -C "$UPSTREAM_DIR" clean -fd

echo "[2/5] Applying Wave 14B patch + copying MITNC-1.0 RDNA4 kernels..."
git -C "$UPSTREAM_DIR" apply --whitespace=nowarn "$REPO_ROOT/patches/rdna4-amd-infer-wave14b.patch"
cp -f "$REPO_ROOT/kernels/ie_inkling_r18_iq4nl_situ.inc" "$UPSTREAM_DIR/engine/kernels/"
cp -f "$REPO_ROOT/kernels/ie_inkling_r18_tree_zero_unfuse.inc" "$UPSTREAM_DIR/engine/kernels/"

echo "[3/5] Verifying LF endings on shortlist files..."
for f in "$UPSTREAM_DIR"/data/inkling2-shortlist/*.ids.txt; do
  tr -d '\r' < "$f" > "$f.tmp" && mv -f "$f.tmp" "$f"
done

echo "[4/5] Building kernels + ie-serve..."
cd "$UPSTREAM_DIR/engine"
make -j"$(nproc)" || sh build-inkling-only.sh

echo "[5/5] Staging -> $OUT_BIN_DIR..."
mkdir -p "$OUT_BIN_DIR/data"
cp -f build/ie-serve build/ie_kernels.hsaco build/ie_inkling_kernels.hsaco build/ie_vision_kernels.hsaco "$OUT_BIN_DIR/"
cp -rf "$UPSTREAM_DIR/data/inkling2-shortlist" "$OUT_BIN_DIR/data/"

echo "Done! Binaries ready in $OUT_BIN_DIR"
