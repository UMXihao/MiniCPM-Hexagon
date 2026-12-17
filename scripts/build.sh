#!/usr/bin/env bash
# Linux/x86-64. local builds Android/HTP, host builds CPU tests, prepare only sets up sources.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
mode=${1:-local}
case "$mode" in
  local|host|prepare) ;;
  *) echo 'Usage: bash scripts/build.sh [local|host|prepare]' >&2; exit 2 ;;
esac
if [ "$mode" = local ]; then
    : "${ANDROID_NDK_ROOT:?Set ANDROID_NDK_ROOT for local builds}"
    : "${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT for local builds}"
fi

revision=a64932ec615e1463158129feaf2f0752d0c07a2e
src="$root/build/omni"
jobs=${JOBS:-5}
mkdir -p build
if [ ! -d "$src/.git" ]; then
    git init -q "$src"
    git -C "$src" remote add origin https://github.com/OpenBMB/llama.cpp-omni.git
fi
if ! git -C "$src" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$src" fetch --depth=1 origin "$revision"
    git -C "$src" checkout --detach "$revision"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$revision" || {
    echo "Unexpected checkout in build/omni" >&2
    exit 1
}
python3 scripts/prepare.py "$src"
cp native/mobile.cpp native/mobile.cmake native/probe.hpp native/phone_*.hpp native/phone_vtcm.h "$src/tools/omni/"
cp native/phone_contention.hpp native/phone_ddr.hpp native/phone_vtcm.h "$src/ggml/src/ggml-hexagon/"
cp native/phone_vtcm.h "$src/ggml/src/ggml-hexagon/htp/"
cp tests/modules.cpp "$src/tools/omni/phone-modules.cpp"
cp "$src/docs/backend/snapdragon/CMakeUserPresets.json" "$src/"
if [ "$mode" = prepare ]; then exit 0; fi

options=(-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_NATIVE=OFF)
if [ "$mode" = host ]; then
    build="$root/build/host"
    cmake -S "$src" -B "$build" -G Ninja "${options[@]}" -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=OFF \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG"
    cmake --build "$build" --target omni-phone transport-test phone-modules -j "$jobs"
    exit 0
fi
export TMPDIR="$root/build/tmp" TMP="$root/build/tmp" TEMP="$root/build/tmp"
mkdir -p "$TMPDIR" prebuilt
build="$root/build/android-local"
flags="-march=armv8.7-a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only -D_GNU_SOURCE"
cd "$src"
cmake --preset arm64-android-snapdragon-release -B "$build" "${options[@]}" \
    -DGGML_OPENCL=OFF -DGGML_HEXAGON=ON -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF \
    -DANDROID_STL=c++_static -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags"
cmake --build "$build" --target omni-phone htp-v81 -j "$jobs"
cd "$root/prebuilt"
"$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" -o omni-phone "$build/bin/omni-phone"
cp "$build/ggml/src/ggml-hexagon/libggml-htp-v81.so" .
sha256sum omni-phone libggml-htp-v81.so > SHA256SUMS
sha256sum -c SHA256SUMS