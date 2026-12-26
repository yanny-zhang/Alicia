import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pysam

from alicia.pileup import ordered_rows, pileup_inputs, split_ranges
from alicia.weights import TENSOR


class PileupTests(unittest.TestCase):
    def test_refill_slots_and_emit_in_order(self):
        # Chunk 1 waits for chunk 3. Chunk 2 emits nothing and frees its slot.
        with TemporaryDirectory() as folder:
            marker = Path(folder) / "started"
            wait = """
import pathlib, sys, time
for _ in range(500):
    if pathlib.Path(sys.argv[1]).exists():
        print('first')
        break
    time.sleep(0.01)
else:
    sys.exit(1)
"""
            signal = "import sys; open(sys.argv[1], 'w').close(); print('last')"
            commands = [
                [sys.executable, "-S", "-c", wait, marker],
                [sys.executable, "-S", "-c", "pass"],
                [sys.executable, "-S", "-c", signal, marker],
            ]
            self.assertEqual(list(ordered_rows(commands, 2)), ["first\n", "last\n"])

    def test_worker_error_stops_other_producers(self):
        commands = [
            [sys.executable, "-c", "import sys; sys.exit(7)"],
            [sys.executable, "-c", "import time; time.sleep(10)"],
        ]
        with self.assertRaises(subprocess.CalledProcessError) as error:
            list(ordered_rows(commands, 2))
        self.assertEqual(error.exception.returncode, 7)

    def test_slow_head_can_always_emit_when_budget_is_full(self):
        # A single line is larger than the entire test budget. No producer
        # can enqueue it except the one that the consumer currently needs.
        cmds = [
            [sys.executable, "-S", "-c", "import time; time.sleep(.1); print('first')"],
            [sys.executable, "-S", "-c", "print('second' * 300); print('third')"],
            [sys.executable, "-S", "-c", "pass"],
            [sys.executable, "-S", "-c", "print('fourth', end='')"],
        ]
        with patch("alicia.pileup.PREFETCH_BYTES", 1), patch("alicia.pileup.READ_BYTES", 4):
            self.assertEqual(
                list(ordered_rows(cmds, 2)),
                ["first\n", "second" * 300 + "\n", "third\n", "fourth"],
            )

    def test_later_failure_interrupts_slow_head(self):
        # Waiting for the first command to finish would report the wrong error.
        commands = [
            [sys.executable, "-S", "-c", "import time; time.sleep(5); raise SystemExit(9)"],
            [sys.executable, "-S", "-c", "raise SystemExit(7)"],
        ]
        with self.assertRaises(subprocess.CalledProcessError) as error:
            list(ordered_rows(commands, 2))
        self.assertEqual(error.exception.returncode, 7)

    def test_early_close_reaps_running_and_blocked_children(self):
        children = []
        spawn = subprocess.Popen

        def track(*args, **kwargs):
            proc = spawn(*args, **kwargs)
            children.append(proc)
            return proc

        command = [sys.executable, "-S", "-c",
                   "import sys; sys.stdout.write(('x' * 4095 + chr(10)) * 2048)"]
        for count in (1, 4):
            children.clear()
            with (
                self.subTest(count=count),
                patch("alicia.pileup.PREFETCH_BYTES", 1),
                patch("alicia.pileup.READ_BYTES", 1024),
                patch("alicia.pileup.subprocess.Popen", side_effect=track),
            ):
                stream = ordered_rows([command] * count, 2)
                self.assertEqual(len(next(stream)), 4096)
                stream.close()
                self.assertTrue(children)
                self.assertTrue(all(p.returncode is not None for p in children))

    def test_noncontiguous_targets_skip_empty_blocks(self):
        with TemporaryDirectory() as folder, patch("alicia.pileup.CHUNK_SIZE", 100):
            path = Path(folder) / "empty.bam"
            with pysam.AlignmentFile(path, "wb", reference_names=["chr1"], reference_lengths=[500]):
                pass
            pysam.index(str(path))
            with pysam.AlignmentFile(path) as bam:
                blocks = list(split_ranges(bam, "chr1", [(0, 10), (90, 230), (410, 500)]))
            self.assertEqual(
                blocks, [[(0, 10), (90, 100)], [(100, 200)], [(200, 230)], [(410, 500)]]
            )

    def test_depth_cap_and_spliced_reads_at_boundary(self):
        # At depth 8000 HTSlib drops the later reads. Restarting inside their
        # intron would retain them and introduce a spurious candidate at 1101.
        with TemporaryDirectory() as folder, patch("alicia.pileup.CHUNK_SIZE", 1100):
            root = Path(folder)
            bam, ref = root / "test.bam", root / "test.fa"
            ref.write_text(">chr1\n" + "A" * 2200 + "\n")
            pysam.faidx(str(ref))
            with pysam.AlignmentFile(
                bam, "wb", reference_names=["chr1"], reference_lengths=[2200]
            ) as out:
                for start, cigar, seq, count in [
                    (200, "150M", "A" * 150, 8050),
                    (240, "50M800N100M", "A" * 60 + "T" + "A" * 89, 8),
                    (1900, "100M", "A" * 50 + "T" + "A" * 49, 8),
                ]:
                    r = pysam.AlignedSegment()
                    r.reference_id = 0
                    r.reference_start = start
                    r.mapping_quality = 60
                    r.query_sequence = seq
                    r.cigarstring = cigar
                    for i in range(count):
                        r.query_name = f"r{start}.{i}"
                        out.write(r)
            pysam.index(str(bam))
            chunks = pileup_inputs(root, bam, "chr1", 2200, None, 2)
            self.assertEqual([p.read_text() for p in chunks], ["0 1190\n", "1190 2200\n"])
            cmd = [TENSOR, bam, ref, "chr1", "b"]
            serial = subprocess.check_output(cmd, text=True)
            self.assertEqual([r.split("\t")[1] for r in serial.splitlines()], ["1951"])
            self.assertEqual("".join(ordered_rows([cmd + [p] for p in chunks], 2)), serial)
