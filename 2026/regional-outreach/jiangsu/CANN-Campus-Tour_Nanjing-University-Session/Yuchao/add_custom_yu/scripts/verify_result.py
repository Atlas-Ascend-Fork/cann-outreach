# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import argparse
from pathlib import Path
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('golden', type=Path)
    args = parser.parse_args()
    if args.output.stat().st_size % 2 or args.golden.stat().st_size % 2:
        raise ValueError('Invalid float16 file byte count')
    actual = np.fromfile(args.output, dtype='<f2')
    expected = np.fromfile(args.golden, dtype='<f2')
    np.testing.assert_array_equal(actual, expected)
    print(f'PASS: {actual.size} float16 elements')

if __name__ == '__main__':
    main()
