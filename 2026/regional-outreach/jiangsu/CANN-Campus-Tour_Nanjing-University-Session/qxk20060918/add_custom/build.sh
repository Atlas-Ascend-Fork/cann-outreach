#!/bin/bash
# build script for add_custom
set -e
if [ -d build ]; then
    rm -rf build
fi
mkdir -p build
cd build
cmake .. && make -j8
echo "build success!"
