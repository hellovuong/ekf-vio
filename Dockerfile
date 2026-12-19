# ═══════════════════════════════════════════════════════════════
# Stage: deps — Ubuntu 24.04 + Conan-managed C++ dependencies
#
# Shared by build/test (local), release (regression CI) and dev (local).
# CMake itself comes from Conan (tool_requires in the profile); each build
# step sources build/<cfg>/generators/conanbuild.sh to put it on PATH.
# Only conanfile.py and the Conan profiles are copied here, so source
# edits do not invalidate the (slow) dependency layer.
# ═══════════════════════════════════════════════════════════════
FROM ubuntu:24.04 AS deps

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    clang-tidy \
    git \
    lcov \
    python3 \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir "conan>=2.20,<3"
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /ws/src/ekf-vio
COPY conanfile.py ./
COPY conan/ conan/

# Headless dependency sets (Rerun/Arrow are built only in the viz stage):
#   build/Debug   — project in Debug + coverage, dependencies in Release
#   build/Release — optimised build for regression / benchmarks
# The build stages re-run the same `conan install` after copying the sources:
# packages come from this layer's cache, but CMakeUserPresets.json is only
# written when CMakeLists.txt is present.
ENV CONAN_DEBUG_ARGS="-pr:a conan/profiles/linux -s &:build_type=Debug -o &:with_rerun=False -o &:coverage=True" \
    CONAN_RELEASE_ARGS="-pr:a conan/profiles/linux -o &:with_rerun=False -o &:with_tests=False"
RUN conan install . --build=missing $CONAN_DEBUG_ARGS && \
    conan install . --build=missing $CONAN_RELEASE_ARGS

# ═══════════════════════════════════════════════════════════════
# Stage: build — compile the project (Debug + coverage + clang-tidy)
# ═══════════════════════════════════════════════════════════════
FROM deps AS build

COPY . /ws/src/ekf-vio

RUN conan install . $CONAN_DEBUG_ARGS && \
    . build/Debug/generators/conanbuild.sh && \
    cmake --preset conan-debug -DEKF_VIO_CLANG_TIDY=ON && \
    cmake --build --preset conan-debug -j"$(nproc)"

# ═══════════════════════════════════════════════════════════════
# Stage: release — optimised build for regression / benchmarks
#
#   docker build --target release -t ekf-vio:release .
#   binary: /ws/src/ekf-vio/build/Release/euroc_runner
# ═══════════════════════════════════════════════════════════════
FROM deps AS release

COPY . /ws/src/ekf-vio

RUN conan install . $CONAN_RELEASE_ARGS && \
    . build/Release/generators/conanbuild.sh && \
    cmake --preset conan-release && \
    cmake --build --preset conan-release -j"$(nproc)"

# ═══════════════════════════════════════════════════════════════
# Stage: test — run unit tests on Linux (CI tests natively on macOS)
#
#   docker build --target test .
# ═══════════════════════════════════════════════════════════════
FROM build AS test

RUN . build/Debug/generators/conanbuild.sh && ctest --preset conan-debug --output-on-failure

# Generate and Filter Coverage
RUN lcov --capture --config-file /ws/src/ekf-vio/.lcovrc --directory build/Debug --output-file coverage_raw.info \
        --ignore-errors mismatch,gcov,unused,inconsistent && \
    lcov --extract coverage_raw.info "/ws/src/ekf-vio/*" --output-file coverage_cleaned.info \
        --ignore-errors mismatch,unused && \
    lcov --remove coverage_cleaned.info "*/test/*" "*/build/*" --output-file /ws/coverage.info \
        --ignore-errors unused

# ═══════════════════════════════════════════════════════════════
# Stage: viz — Release build with Rerun visualization (the default
# for native builds; builds Arrow from source the first time)
#
#   docker build --target viz -t ekf-vio-viz .
#
# Linux (live viewer — viewer runs on the host):
#   Host:      rerun
#   Container: docker run --rm -it --network host \
#                -v /path/to/MH_01_easy:/data ekf-vio-viz \
#                build/Release/euroc_runner /data config/euroc.yaml --connect
#
# macOS / Windows (file-based — save .rrd, open on host):
#   Container: docker run --rm -it \
#                -v /path/to/MH_01_easy:/data -v $(pwd)/results:/results ekf-vio-viz \
#                build/Release/euroc_runner /data config/euroc.yaml \
#                  --save-rerun-file /results/ekf_vio.rrd
#   Host:      rerun results/ekf_vio.rrd
#
# On macOS, building natively (see README) is simpler than this stage.
# ═══════════════════════════════════════════════════════════════
FROM deps AS viz

COPY . /ws/src/ekf-vio

RUN conan install . -pr:a conan/profiles/linux --build=missing -o "&:with_tests=False" && \
    . build/Release/generators/conanbuild.sh && \
    cmake --preset conan-release && \
    cmake --build --preset conan-release -j"$(nproc)"

CMD ["bash"]

# ═══════════════════════════════════════════════════════════════
# Stage: dev — local development environment (default target)
#
#   docker build -t ekf-vio-dev .
# ═══════════════════════════════════════════════════════════════
FROM deps AS dev

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    wget \
    ripgrep \
    && rm -rf /var/lib/apt/lists/*

# Neovim (ARM — for Apple Silicon dev containers)
RUN curl -LO https://github.com/neovim/neovim/releases/latest/download/nvim-linux-arm64.tar.gz && \
    rm -rf /opt/nvim-linux-arm64 && \
    tar -C /opt -xzf nvim-linux-arm64.tar.gz && \
    rm nvim-linux-arm64.tar.gz
RUN git clone https://github.com/hellovuong/astronvim_config.git ~/.config/nvim
RUN echo 'export PATH="$PATH:/opt/nvim-linux-arm64/bin"' >> /root/.bashrc

WORKDIR /workspace
RUN mkdir -p /workspace/src/ekf-vio
COPY . /workspace/src/ekf-vio

CMD ["bash"]
