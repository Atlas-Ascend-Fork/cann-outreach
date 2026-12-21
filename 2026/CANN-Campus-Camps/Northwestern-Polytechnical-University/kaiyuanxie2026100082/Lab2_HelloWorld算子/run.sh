#!/bin/bash
CURRENT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
cd -- "$CURRENT_DIR" || exit 1

SHORT=v:,
LONG=soc-version:,
OPTS=$(getopt -a --options "$SHORT" --longoptions "$LONG" -- "$@") || exit 1
eval set -- "$OPTS"
SOC_VERSION="Ascend910B3"

while :; do
    case "$1" in
    -v | --soc-version)
        SOC_VERSION="$2"
        shift 2
        ;;
    --)
        shift
        break
        ;;
    *)
        echo "[ERROR]: Unexpected option: $1"
        break
        ;;
    esac
done

if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    if [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
        _ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
    else
        _ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
    fi
fi
source "$_ASCEND_INSTALL_PATH/bin/setenv.bash" || exit 1
cd -- "$CURRENT_DIR" || exit 1
set -eo pipefail
echo "[INFO]: Current compile soc version is ${SOC_VERSION}"

rm -rf -- "$CURRENT_DIR/build"
mkdir -p build
cmake -B build \
    "-DSOC_VERSION=${SOC_VERSION}" \
    "-DASCEND_CANN_PACKAGE_PATH=${_ASCEND_INSTALL_PATH}"
cmake --build build -j
cmake --install build

check_msg="Hello World"
file_path=output_msg.txt
./build/main | tee "$file_path"
count=$(grep -c "$check_msg" "$file_path") || [[ $? == 1 ]]

if [ "$count" -ne 8 ]; then
    echo "[ERROR]: Expected 8 occurrences of $check_msg, but found $count occurrences."
    exit 1
fi
