# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo 'Source the actual CANN set_env.sh first (ASCEND_HOME_PATH is required).' >&2
    exit 1
fi
if [[ -z "${NPU_ARCH:-}" ]]; then
    echo 'Set NPU_ARCH after running: python3 scripts/get_npu_arch.py --json' >&2
    exit 1
fi
skip=0
if [[ "${1:-}" == '--skip-build' ]]; then skip=1; shift; fi
n2="${1:-8}"
n1="${2:-2048}"
if [[ "$skip" == 0 ]]; then
    cmake -S . -B build -DNPU_ARCH="$NPU_ARCH" -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j4
fi
python3 scripts/gen_data.py "$n2" "$n1"
# Never verify a stale output from an earlier run.
rm -f build/test_data/output.bin
./build/add_custom "$n2" "$n1" build/test_data/x.bin build/test_data/y.bin build/test_data/output.bin
python3 scripts/verify_result.py build/test_data/output.bin build/test_data/golden.bin
