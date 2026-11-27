#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -S . -B build-cpu -DENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Debug
cmake --build build-cpu --parallel 2
ctest --test-dir build-cpu --output-on-failure
