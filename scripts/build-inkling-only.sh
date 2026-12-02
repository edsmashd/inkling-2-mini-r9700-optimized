#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
echo "== ie_inkling_kernels.hsaco"
sh tools/build-inkling-kernels.sh build/ie_inkling_kernels.hsaco
echo "== ie_vision_kernels.hsaco"
sh tools/build-vision-kernels.sh build/ie_vision_kernels.hsaco
echo "== ie-serve.exe"
HOST_CFLAGS="-std=c11 -O3 -march=native -Wall -Wextra -D_GNU_SOURCE -D_FILE_OFFSET_BITS=64 -Wno-unused-function -Ibuild"
SERVE_SRC="src/common.c src/gguf.c src/model.c src/plan.c src/cpu.c src/hip.c src/gen.c prof/sm_profiler.c src/tok.c src/json.c src/chat.c src/vision.c src/serve.c"
CC_U=$(cygpath -u "$CC")
"$CC_U" $HOST_CFLAGS -o build/ie-serve.exe $SERVE_SRC -lm -lws2_32 -lpthread -lole32 -lwindowscodecs -luuid
ls -lh build/ie_kernels.hsaco build/ie_inkling_kernels.hsaco build/ie_vision_kernels.hsaco build/ie-serve.exe
