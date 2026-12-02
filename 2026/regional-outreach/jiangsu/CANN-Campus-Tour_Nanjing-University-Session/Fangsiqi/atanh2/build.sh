#!/bin/bash
# build script for atanh2 custom operator project
# usage: bash build.sh
set -e

export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}

# set up CANN environment (ccec compiler, libs)
if [ -f "${ASCEND_HOME_PATH}/bin/setenv.bash" ]; then
    source "${ASCEND_HOME_PATH}/bin/setenv.bash"
elif [ -f "${ASCEND_HOME_PATH}/../set_env.sh" ]; then
    source "${ASCEND_HOME_PATH}/../set_env.sh"
fi

rm -rf build dist
mkdir -p build dist
cd build

cmake .. -DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH}
make -j8

# install into dist/atanh2/
make install DESTDIR=$(pwd)/../dist

# package as a .run installer (custom op package)
cd ..
echo "build done, output in dist/"

# verify scripts are ready:
#   python3 scripts/verify_result.py result.npy golden.npy
