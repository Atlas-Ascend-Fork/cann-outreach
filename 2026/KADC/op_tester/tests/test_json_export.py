import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from op_tester import cli, runner
from op_tester.spec import OpSpec, ShapeGenConfig


class JsonExportTests(unittest.TestCase):
    def setUp(self):
        self.scratch_root = Path.cwd() / ".tmp"
        self.created_scratch_root = not self.scratch_root.exists()
        self.scratch_root.mkdir(exist_ok=True)
        self.temp_dir = tempfile.TemporaryDirectory(dir=self.scratch_root)
        self.addCleanup(self._cleanup_scratch)
        self.output_path = Path(self.temp_dir.name) / "results.json"
        self.spec = OpSpec(
            name="identity",
            so="",
            num_inputs=1,
            dtype=torch.float32,
            shape_gen=ShapeGenConfig(
                ndim_min=1,
                ndim_max=1,
                dim_min=2,
                dim_max=2,
                num_cases=1,
                seed=0,
            ),
        )

    def _cleanup_scratch(self):
        self.temp_dir.cleanup()
        if self.created_scratch_root:
            try:
                self.scratch_root.rmdir()
            except OSError:
                pass

    @staticmethod
    def _reject_nonstandard_constant(value):
        raise ValueError(f"non-standard JSON constant: {value}")

    def _run_cli(self, op_fn):
        real_run_tests = runner.run_tests

        def run_on_cpu(spec, config_dir, **kwargs):
            kwargs.update(
                load_so=False,
                op_fn=op_fn,
                golden_fn=lambda inputs, attrs: inputs[0],
            )
            return real_run_tests(spec, config_dir, **kwargs)

        with patch.object(cli, "load_config", return_value=(self.spec, self.temp_dir.name)), \
                patch.object(cli, "run_tests", side_effect=run_on_cpu), \
                patch.object(torch.Tensor, "npu", lambda tensor: tensor, create=True), \
                patch.object(
                    torch,
                    "npu",
                    SimpleNamespace(is_available=lambda: False),
                    create=True,
                ):
            return cli.main(["config.yaml", "--json", str(self.output_path), "--quiet"])

    def _read_strict_json(self):
        return json.loads(
            self.output_path.read_text(encoding="utf-8"),
            parse_constant=self._reject_nonstandard_constant,
        )

    def test_failed_case_json_uses_null_for_unavailable_metrics(self):
        def failed_op(_tensor):
            raise RuntimeError("mock operator failure")

        self.assertEqual(self._run_cli(failed_op), 1)
        result = self._read_strict_json()[0]
        self.assertIsNone(result["max_diff"])
        self.assertIsNone(result["mean_diff"])
        self.assertIn("npu call error", result["msg"])

    def test_passing_case_json_keeps_finite_metrics(self):
        self.assertEqual(self._run_cli(lambda tensor: tensor), 0)
        result = self._read_strict_json()[0]
        self.assertEqual(result["max_diff"], 0.0)
        self.assertEqual(result["mean_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
