# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# CANN Open Software License Agreement Version 2.0.

import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/gen_data.py"


def test_invalid_dims_report_usage_error(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--dims", "1 2"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 1
    assert "ERROR: --dims requires exactly 4 values" in result.stdout
    assert "NameError" not in result.stderr


def test_valid_dims_generate_matching_golden(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--dims", "1 2 3 4"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "total=24 elements" in result.stdout
    assert (tmp_path / "input/input_x.bin").stat().st_size == 48
    assert (tmp_path / "output/golden.bin").stat().st_size == 48
