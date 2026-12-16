For MiniCPM-Hexagon
# Quick Start
1. Install Android NDK and Hexagon SDK 
2. Config environment parameters
```bash
export ANDROID_NDK_ROOT=/home/lili5090/android/android-ndk-r30
export HEXAGON_SDK_ROOT=/local/mnt/workspace/Qualcomm/Hexagon_SDK/6.7.0.1/
export HEXAGON_TOOLS_ROOT=/local/mnt/workspace/Qualcomm/Hexagon_SDK/6.7.0.1/tools/HEXAGON_Tools/21.0.04/
```
3. Start build shell
```bash
JOBS=16 bash scripts/build.sh local
```
脚本会同步llama.cpp-omni代码到新创建的build目录下，然后打补丁，执行snapdragon hexagon npu的编译。

4. Start execution
   ```bash
   # 单NPU Session运行
   python3 scripts/phone.py run --single
   # 双NPU Session运行
   python3 scripts/phone.py run 
   ```
4. Stop execution
   ```bash
   python3 scripts/phone.py stop
   ```

# 手工编译

1. 配置环境变量
2. 同步llama.cpp-omni的代码到本地
3. 打补丁，并将新增文件复制到上游源码目录中

   ```bash
   cp native/mobile.cpp \ 
      native/mobile.cmake \
      native/probe.hpp \
      build/omni/tools/omni/
   ```
4. 配置编译信息

   ``````bash
   cd build/omni
   options=(-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_NATIVE=OFF)
   flags="-march=armv8.7-a+fp16+dotprod+i8mm \
   -fvectorize \
   -ffp-model=fast \
   -fno-finite-math-only \
   -D_GNU_SOURCE"

   cmake --preset arm64-android-snapdragon-release \
       -B "../android-local" \
       "${options[@]}" \
       -DLLAMA_BUILD_EXAMPLES=OFF \
       -DLLAMA_BUILD_TESTS=OFF \
       -DLLAMA_BUILD_SERVER=OFF \
       -DGGML_NATIVE=OFF \
       -DGGML_OPENCL=OFF \
       -DGGML_HEXAGON=ON \
       -DBUILD_SHARED_LIBS=OFF \
       -DGGML_BACKEND_DL=OFF \
       -DANDROID_STL=c++_static \
       -DCMAKE_C_FLAGS="$flags" \
       -DCMAKE_CXX_FLAGS="$flags"

   ``````
5. 开始编译

   ```bash
   cmake --build "../android-local" --target omni-phone htp-v81 -j "$jobs"
   cd ../../prebuilt
   $ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip -o omni-phone ../build/android-local/bin/omni-phone
   cp ../build/android-local/ggml/src/ggml-hexagon/libggml-htp-v81.so .
   sha256sum omni-phone libggml-htp-v81.so > SHA256SUMS
   sha256sum -c SHA256SUMS
   ```

# Smoke test
```bash


```
