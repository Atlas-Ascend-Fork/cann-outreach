import unittest
from unittest.mock import patch

from op_tester import batch_test


class BatchTestExitTests(unittest.TestCase):
    def run_main(self, records):
        with patch.object(batch_test, "gather_all", return_value=records), patch.object(
            batch_test, "write_reports", return_value=("report.md", "report.csv", "report.json")
        ):
            return batch_test.main()

    def test_failed_project_returns_nonzero(self):
        record = batch_test.OpRecord("op", "", "custom", "CPU", "FAIL", 1, 0, 1, "failed", [])
        self.assertEqual(self.run_main([record]), 1)

    def test_missing_build_returns_nonzero(self):
        record = batch_test.OpRecord("op", "", "custom", "CPU", "BUILD_MISSING", 0, 0, 0, "missing", [])
        self.assertEqual(self.run_main([record]), 1)

    def test_pass_and_skip_return_success(self):
        passed = batch_test.OpRecord("op", "", "custom", "CPU", "PASS", 1, 1, 0, "", [])
        skipped = batch_test.OpRecord("doc", "", "custom", "-", "SKIP", 0, 0, 0, "not executable", [])
        self.assertEqual(self.run_main([passed, skipped]), 0)


if __name__ == "__main__":
    unittest.main()
