import subprocess
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from alicia.caller import inference_session
from alicia.parallel import _predict_batch, _worker_model, call_blocks, ordered_batches
from alicia.runlog import RunLog
from alicia.weights import DEFAULT_DIR, TENSOR, identify
from examples.make_demo import CONTIG, make_demo


class InferenceWorkerTests(unittest.TestCase):
    def test_order_and_bounded_prefetch(self):
        # Batch 2 completes before batch 1. The last batch has only one row.
        second = Event()

        def infer(batch):
            if batch[0] == 0:
                self.assertTrue(second.wait(timeout=5))
            if batch[0] == 2:
                second.set()
            return batch

        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = iter(range(7))
            batches = ordered_batches(pool, infer, rows, 2, 2)
            self.assertEqual(next(batches), [0, 1])
            self.assertEqual(list(batches), [[2, 3], [4, 5], [6]])
            self.assertEqual(list(ordered_batches(pool, infer, [], 2, 2)), [])

    def test_failure_cancels_pending_batches_and_limits_input(self):
        first, other = Future(), Future()
        first.set_exception(ValueError("broken batch"))
        pool = Mock()
        pool.submit.side_effect = [first, other]
        rows = iter(range(1000))
        with self.assertRaisesRegex(ValueError, "broken batch"):
            list(ordered_batches(pool, list, rows, 3, 2))
        self.assertTrue(other.cancelled())
        self.assertEqual(next(rows), 6)

    def test_early_close_cancels_unstarted_work(self):
        first, other = Future(), Future()
        first.set_result([])
        pool = Mock()
        pool.submit.side_effect = [first, other]
        with closing(ordered_batches(pool, list, range(10), 2, 2)) as batches:
            self.assertEqual(next(batches), [])
        self.assertTrue(other.cancelled())

    def test_worker_reuses_models_across_passes(self):
        _worker_model.cache_clear()
        self.addCleanup(_worker_model.cache_clear)
        with (
            patch("alicia.parallel.load_model", side_effect=["model-b", "model-p"]) as load,
            patch("alicia.parallel.predict") as predict,
        ):
            for mode in ("b", "p", "b", "p"):
                _predict_batch(DEFAULT_DIR, "ont_drna004", "cpu", mode, ["row"])
                self.assertEqual(predict.call_args.args[1], "model-" + mode)
                self.assertEqual(predict.call_args.args[4], mode == "p")
        self.assertEqual(load.call_count, 2)

    def test_spawned_workers_match_both_serial_passes(self):
        platform = "ont_drna004"
        if not all((DEFAULT_DIR / identify(platform, m)["file"]).is_file() for m in ("b", "p")):
            self.skipTest("Download the dRNA004 pair to test model inference")
        args = SimpleNamespace(
            models=DEFAULT_DIR, platform=platform, device="cpu", threads=1,
            batch_size=2, inference_workers=1, mode="p",
        )
        with TemporaryDirectory() as folder:
            demo = Path(folder) / "demo"
            make_demo(demo)
            rows = {}
            for mode in ("b", "p"):
                cmd = [TENSOR, demo / "reads.bam", demo / "ref.fa", CONTIG, mode]
                rows[mode] = subprocess.check_output(cmd, text=True).splitlines()
        expected = []
        with inference_session(args, auto_phase=True) as infer:
            for mode in rows:
                infer(mode, rows[mode], expected.append)
        self.assertTrue(expected)
        args.inference_workers = 2
        actual = []
        with self.assertRaisesRegex(ValueError, "Unexpected number of pileup columns"):
            with inference_session(args, auto_phase=True) as infer:
                for mode in rows:
                    infer(mode, rows[mode], actual.append)
                self.assertEqual(actual, expected)
                infer("b", ["invalid"], actual.append)

    def test_automatic_p_refills_before_other_contig_finishes(self):
        ready = Event()
        args = SimpleNamespace(mode="p", bam="reads", inference_workers=2, no_bam_output=False)

        def call(args, chrom, ranges, part, bam, mode, log):
            if mode == "b" and chrom == "slow":
                self.assertTrue(ready.wait(5))
            if mode == "p":
                self.assertEqual(bam, chrom + ".bam")
                if chrom == "fast":
                    ready.set()
            part.write_text(f"{mode} {ranges.stem}\n")

        def phase(chrom, blocks, log):
            for _, _, path in blocks:
                self.assertEqual(path.with_suffix(".b.vcf").read_text(), f"b {path.stem}\n")
            log.report(f"WARNING: {chrom} test")
            log.summary = f"summary for {chrom}"
            return chrom + ".bam"

        with (
            TemporaryDirectory() as directory,
            ThreadPoolExecutor(max_workers=2) as pool,
            patch("alicia.parallel._call_block", call),
        ):
            root = Path(directory)
            blocks = [
                ((0, 0), "slow", root / "0.0.ranges", True),
                ((1, 0), "fast", root / "1.0.ranges", False),
                ((1, 1), "fast", root / "1.1.ranges", True),
            ]
            out = StringIO()
            with (root / "calls.log").open("a") as stream:
                log = RunLog(stream)
                tagged = call_blocks(pool, args, blocks, out, phase, log=log)
            self.assertEqual(log.variants, 3)
            lines = (root / "calls.log").read_text()
            for chrom in ("slow", "fast"):
                for stage in ("Alicia-B", "Phasing", "Alicia-P"):
                    self.assertEqual(lines.count(f"{chrom} | {stage} completed"), 1)
                self.assertIn(f"{chrom} | Phasing | WARNING: {chrom} test", lines)
                self.assertIn(f"{chrom} | Phasing completed | summary for {chrom}", lines)
            self.assertEqual(tagged, {"slow": "slow.bam", "fast": "fast.bam"})
            self.assertEqual(out.getvalue(), "p 0.0\np 1.0\np 1.1\n")

    def test_failed_phase_does_not_publish_b_calls(self):
        args = SimpleNamespace(mode="p", bam="reads", inference_workers=2)
        blocks = [((0, 0), "chr1", Path("0.0.ranges"), True)]
        out = StringIO()
        phase = Mock(side_effect=ValueError("phase failed"))
        log = Mock()
        with ThreadPoolExecutor(2) as pool, patch("alicia.parallel._call_block"):
            with self.assertRaisesRegex(ValueError, "phase failed"):
                call_blocks(pool, args, blocks, out, phase, log=log)
        log.select.assert_called_with("chr1", "phase")
        self.assertEqual(out.getvalue(), "")
