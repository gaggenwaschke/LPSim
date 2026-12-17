# LPSim: GPU-accelerated multi-GPU traffic microsimulator.
# CUDA 12.8+ is required for a native Blackwell (sm_100) cubin.
# CUDA 13.x requires host NVIDIA driver >= 580 at runtime.
#
# Build: docker build -t lpsim .
#   --build-arg LPSIM_CUDA_ARCHITECTURES="75-real;75-virtual"
#   --build-arg LPSIM_ARCH_FLAGS="-march=native"
#   --build-arg LPSIM_CXXFLAGS="-O3 -w"
# Run:   docker run --gpus all lpsim

ARG LPSIM_CUDA_DEVEL_IMAGE=nvidia/cuda:13.5.1-devel-ubuntu26.04
ARG LPSIM_CUDA_RUNTIME_IMAGE=nvidia/cuda:13.5.1-runtime-ubuntu26.04

############################
# Build stage
############################
FROM ${LPSIM_CUDA_DEVEL_IMAGE} AS build

COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /uvx /bin/

ARG LPSIM_CUDA_ARCHITECTURES=""
# Host compiler flags (warnings, optimization, ...).
ARG LPSIM_CXXFLAGS="-w"
# Host architecture flags, e.g. -march=native or -march=haswell.
ARG LPSIM_ARCH_FLAGS=""
# Header-only Boost used by LPSim (boost::geometry / boost::graph; no link deps).
# Headers are always extracted to /usr/local/boost regardless of version.
ARG LPSIM_BOOST_VERSION=1.93.0
# Pandana commit for libchrouting (CH routing) used by LPSim (v0.8.1).
ARG LPSIM_PANDANA_COMMIT=f0cf410560f5491c4d204dc4ce272fc15a9ec587

RUN apt-get update -qq && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        build-essential cmake python3 python3-venv \
        qt6-base-dev libqt6opengl6-dev \
        libglew-dev libfontconfig1 mesa-common-dev \
        wget ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Boost headers only (LPSim includes them from /usr/local/boost_root).
RUN BOOST_U="$(echo "${LPSIM_BOOST_VERSION}" | tr . _)" && \
    wget -q "https://archives.boost.io/release/${LPSIM_BOOST_VERSION}/source/boost_${BOOST_U}.tar.bz2" && \
    tar -xjf "boost_${BOOST_U}.tar.bz2" -C /usr/local "boost_${BOOST_U}/boost" && \
    mv "/usr/local/boost_${BOOST_U}" /usr/local/boost_root && \
    rm -f "boost_${BOOST_U}.tar.bz2" && \
    test -f /usr/local/boost_root/boost/geometry/geometry.hpp

# Pandana contraction-hierarchy routing library (libchrouting).
# The repo ships no prebuilt libchrouting; compile the three C++ sources that
# setup.py would link into its extension into a plain shared library, using the
# same host flags as LPSim so routing runs match the binary.
RUN wget -q "https://codeload.github.com/UDST/pandana/tar.gz/${LPSIM_PANDANA_COMMIT}" -O /tmp/pandana.tar.gz && \
    tar -xzf /tmp/pandana.tar.gz -C /usr/include && \
    mv "/usr/include/pandana-${LPSIM_PANDANA_COMMIT}" /usr/include/pandana && \
    rm -f /tmp/pandana.tar.gz && \
    cd /usr/include/pandana && \
    g++ -shared -fPIC -fopenmp -std=c++17 \
        ${LPSIM_CXXFLAGS} ${LPSIM_ARCH_FLAGS} \
        -I . -I src -I src/contraction_hierarchies/src \
        src/accessibility.cpp \
        src/graphalg.cpp \
        src/contraction_hierarchies/src/libch.cpp \
        -o src/libchrouting.so -lgomp && \
    test -f /usr/include/pandana/src/libchrouting.so

ENV LD_LIBRARY_PATH=/usr/include/pandana/src:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64

WORKDIR /lpsim
ENV UV_LINK_MODE=copy
ENV UV_NO_DEV=1

# Install Python dependencies in their own layer so source changes do not
# invalidate the dependency sync. The cache mount keeps uv's cache across builds.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-dev

COPY . .

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

RUN mkdir -p build && cd build && \
    cmake .. \
        -DLPSIM_CUDA_ARCHITECTURES="${LPSIM_CUDA_ARCHITECTURES}" \
        -DCMAKE_CXX_FLAGS="${LPSIM_CXXFLAGS} ${LPSIM_ARCH_FLAGS}" && \
    make -j$(nproc) && \
    if [ -z "${LPSIM_CUDA_ARCHITECTURES}" ]; then \
        uv run --locked python ../tools/check_cuda_artifacts.py lpsim \
            --require-real 80 89 90 100 --require-virtual 80 100; \
    else \
        uv run --locked python ../tools/check_cuda_artifacts.py lpsim; \
    fi && \
    ./test_live_viz && \
    ldd lpsim

############################
# Runtime stage
############################
FROM ${LPSIM_CUDA_RUNTIME_IMAGE} AS runtime

RUN apt-get update -qq && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        libqt6core6t64 libqt6gui6 libqt6opengl6 libgomp1 libglew2.2 \
        libfontconfig1 libgl1 libegl1 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=build /usr/include/pandana/src/libchrouting.so /usr/local/lib/
RUN echo "/usr/local/lib" > /etc/ld.so.conf.d/lpsim.conf && ldconfig

ENV LD_LIBRARY_PATH=/usr/local/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64

WORKDIR /lpsim
COPY --from=build /lpsim/build/lpsim ./build/lpsim
COPY --from=build /lpsim/data ./data

CMD ["build/lpsim"]
