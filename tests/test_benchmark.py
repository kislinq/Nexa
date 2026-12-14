import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class BenchmarkTest(unittest.TestCase):
    def test_small_case(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "benchmark.json"
            result = subprocess.run(
                [sys.executable, "-m", "benchmarks.benchmark",
                 "--threads", "1", "--contexts", "16",
                 "--decode", "2", "--repeats", "1",
                 "--vocab-size", "64", "--dim", "32", "--layers", "1",
                 "--heads", "4", "--kv-heads", "2", "--hidden", "64",
                 "--out", str(output)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["errors"], [])
            self.assertEqual(len(report["results"]), 1)
            row = report["results"][0]
            self.assertEqual(row["prompt_tokens"], 14)
            self.assertEqual(row["decode_tokens"], 2)
            for key in ("prefill_tok_s", "cached_tok_s", "uncached_tok_s",
                        "train_tok_s", "cache_speedup", "peak_process_rss_mib",
                        "kv_cache_mib"):
                self.assertTrue(math.isfinite(row[key]) and row[key] > 0, key)


if __name__ == "__main__":
    unittest.main()
