"""实验目录冲突与配置追溯测试。"""

import csv
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import yaml

from dlkit.callbacks import JsonlCsvLogger
from dlkit.utils.experiment import ExperimentRun


class ExperimentRunTest(unittest.TestCase):
    def test_repeated_id_preserves_artifacts_and_records_actual_id(self):
        config = {"experiment": {"name": "demo", "run_id": "trial"}}
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for step in (1, 2):
                run = ExperimentRun(tmp, "demo", seed=42, run_id="trial")
                runs.append(run)
                run.save_config(config)
                (run.checkpoints_dir / "last.pt").write_bytes(bytes([step]))
                logger = JsonlCsvLogger(run.metrics_jsonl_path, run.metrics_csv_path)
                state = SimpleNamespace(current_epoch=0, global_step=step, samples_seen=step)
                logger.on_validation_end(state, None, {"val/loss": float(step)})

            self.assertEqual(config["experiment"]["run_id"], "trial")
            self.assertEqual([r.run_id for r in runs], ["trial", "trial_1"])
            for step, run in enumerate(runs, 1):
                saved = yaml.safe_load(run.config_path.read_text(encoding="utf-8"))
                self.assertEqual(saved["experiment"]["run_id"], run.root.name)
                self.assertEqual((run.checkpoints_dir / "last.pt").read_bytes(), bytes([step]))
                row = json.loads(run.metrics_jsonl_path.read_text(encoding="utf-8"))
                self.assertEqual(row["step"], step)
                with run.metrics_csv_path.open(encoding="utf-8", newline="") as f:
                    self.assertEqual([int(r["step"]) for r in csv.DictReader(f)], [step])

    def test_concurrent_runs_claim_distinct_directories(self):
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(ExperimentRun, tmp, "demo", 42, "trial") for _ in range(4)]
            self.assertEqual({job.result().root.name for job in jobs},
                             {"trial", "trial_1", "trial_2", "trial_3"})
