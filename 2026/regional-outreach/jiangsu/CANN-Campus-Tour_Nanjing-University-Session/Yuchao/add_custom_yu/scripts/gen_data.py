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
from golden import compute_golden

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('n2', type=int)
    parser.add_argument('n1', type=int)
    parser.add_argument('--dir', type=Path, default=Path('build/test_data'))
    args = parser.parse_args()
    if args.n2 < 0 or args.n1 < 0:
        parser.error('dimensions must be nonnegative')
    args.dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261122)
    x = rng.uniform(-10, 10, (args.n2, args.n1)).astype(np.float16)
    y = rng.uniform(-10, 10, x.shape).astype(np.float16)
    for name, value in [('x.bin', x), ('y.bin', y), ('golden.bin', compute_golden(x, y))]:
        value.astype('<f2').tofile(args.dir / name)
    print(f'Generated float16 ND [{args.n2},{args.n1}] in {args.dir}')

if __name__ == '__main__':
    main()
