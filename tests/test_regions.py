import gzip
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pysam

from alicia.__main__ import main
from alicia.phase import haplotag
from alicia.regions import merge_intervals
from examples.make_demo import make_demo


class RegionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.demo = Path(folder.name) / "demo"
        make_demo(self.demo)
        self.bam = self.demo / "reads.bam"
        self.bed = self.demo / "targets.bed"

    def call(self, name, *flags, error=None, code=1):
        """Run the native generator and capture its input to the model."""
        output = self.demo / f"{name}.vcf"
        argv = [
            "alicia", "call", "--platform", "ont_drna004", "--bam", str(self.bam),
            "--ref", str(self.demo / "ref.fa"), "--output", str(output), *flags,
        ]
        rows = []
        with (
            patch("sys.argv", argv),
            patch("alicia.caller.load_model") as load,
            patch("alicia.caller.predict", side_effect=lambda lines, *_: rows.extend(lines)),
            redirect_stderr(StringIO()) as err,
        ):
            if error:
                with self.assertRaises(SystemExit) as result:
                    main()
                self.assertEqual(result.exception.code, code)
                self.assertIn(error, err.getvalue())
                load.assert_not_called()
                self.assertFalse(output.exists())
            else:
                main()
                self.assertTrue(output.exists())
        return rows

    def test_merge(self):
        spans = [(100, 200), (0, 199), (10, 15), (0, 199), (200, 250), (251, 300)]
        self.assertEqual(merge_intervals(spans), [(0, 250), (251, 300)])

    def test_demo_requires_explicit_target(self):
        self.call("default", error="No human autosomes found in BAM")
        with (
            pysam.AlignmentFile(self.bam) as bam,
            pysam.FastaFile(str(self.demo / "ref.fa")) as ref,
        ):
            self.assertEqual(bam.references, ("demo_contig",))
            self.assertEqual(bam.lengths, (2200,))
            self.assertEqual(ref.get_reference_length("demo_contig"), 2200)
        with pysam.VariantFile(self.demo / "truth.vcf") as truth:
            self.assertEqual(truth.header.contigs["demo_contig"].length, 2200)
            self.assertEqual([record.contig for record in truth], ["demo_contig"] * 6)

    def test_native_region_and_bed_match_whole_contig_windows(self):
        full = self.call("whole", "--contigs", "demo_contig")
        self.assertEqual(self.call("demo_bed", "--bed", str(self.demo / "regions.bed")), full)
        self.assertEqual([int(r.split("\t")[1]) for r in full], [405, 606, 821, 1106, 1274, 1422])
        # Exclude 821 from two targets even though it is within both padded windows.
        rows = self.call(
            "regions",
            "--region", "demo_contig:822-1106", "demo_contig:405-606", "demo_contig:500-820",
            "--region", "demo_contig:1422-1422", "demo_contig:405-405",
        )
        self.assertEqual(rows, [full[0], full[1], full[3], full[5]])
        bed = self.bed.with_suffix(".bed.gz")
        with gzip.open(bed, "wt") as f:
            f.write("# example\ndemo_contig\t1421\t1422\ndemo_contig\t404\t606\ta\n"
                    "demo_contig\t606\t820\ndemo_contig\t821\t1106\n")
        self.assertEqual(self.call("bed", "--bed", str(bed)), rows)
        ends = self.call("ends", "--region", "demo_contig:1-1", "demo_contig:2200-2200")
        self.assertEqual(ends, [])

    def test_conflicting_options(self):
        contigs = ["--contigs", "demo_contig"]
        region = ["--region", "demo_contig:1-100"]
        bed = ["--bed", str(self.bed)]
        for flags in (contigs + region, contigs + bed, region + bed, contigs + region + bed):
            with self.subTest(flags=flags):
                self.call("conflict", *flags, error="not allowed with argument", code=2)

    def test_worker_count_must_be_positive(self):
        for option in ("--workers", "--inference-workers"):
            for value in ("0", "-2"):
                self.call("bad_workers", option, value, error=f"{option} must be positive")

    def test_parallel_checks_weights_before_starting_pileup(self):
        with patch("alicia.caller.ordered_rows") as start:
            self.call(
                "missing", "--contigs", "demo_contig", "--inference-workers", "2",
                "--models", str(self.demo), error="Alicia-B-ont_drna004.pth is missing",
            )
        start.assert_not_called()

    def test_parallel_targets_share_one_phasing_pass(self):
        self.bed.write_text(
            "demo_contig 1105 1422\ndemo_contig 404 605\ndemo_contig 500 606\n"
        )
        flags = ("--mode", "p", "--bed", str(self.bed))
        serial = self.call("serial", *flags, "--workers", "1")
        with (
            patch("alicia.pileup.CHUNK_SIZE", 400),
            patch("alicia.caller.haplotag", wraps=haplotag) as phase,
        ):
            parallel = self.call("parallel", *flags, "--workers", "2")
        phase.assert_called_once()
        positions = [int(row.split("\t")[1]) for row in serial]
        self.assertEqual(positions, [405, 606, 1106, 1274, 1422] * 2)
        self.assertEqual(parallel, serial)

    def test_invalid_coordinates(self):
        for region in (
            "demo_contig", "demo_contig:0-1", "demo_contig:5-2", "demo_contig:5-2201", "chrX:1-2",
        ):
            with self.subTest(region=region):
                self.call("bad", "--region", region, error=region)
        for row in (
            "", "# no targets", "demo_contig 1", "demo_contig 1 1",
            "demo_contig -1 2", "demo_contig 0 2201",
        ):
            with self.subTest(row=row):
                self.bed.write_text(row)
                self.call("bad", "--bed", str(self.bed), error=str(self.bed))

    def test_tag_check_uses_only_requested_intervals(self):
        self.bam = self.demo / "tagged.bam"
        with pysam.AlignmentFile(self.demo / "reads.bam") as reads:
            with pysam.AlignmentFile(self.bam, "wb", template=reads) as out:
                for read in reads:
                    read.set_tag("HP", 1)
                    read.set_tag("PS", 405)
                    out.write(read)
        pysam.index(str(self.bam))
        flags = ["--mode", "p", "--haplotagged", "--region", "demo_contig:1-100"]
        self.call("flank", *flags, error="No usable HP/PS tags")
        rows = self.call("hit", *flags, "demo_contig:405-405")
        direct = self.call("direct", "--mode", "p", "--haplotagged", "--contigs", "demo_contig")
        self.assertEqual(rows, direct[:1])

    def test_tagged_read_skipping_the_target_does_not_count(self):
        self.bam = self.demo / "spliced.bam"
        with pysam.AlignmentFile(self.demo / "reads.bam") as reads:
            with pysam.AlignmentFile(self.bam, "wb", template=reads) as out:
                read = next(reads)
                read.reference_start = 0
                read.cigarstring = "50M400N1650M"
                read.set_tag("HP", 1)
                read.set_tag("PS", 1)
                out.write(read)
        pysam.index(str(self.bam))
        flags = ["--mode", "p", "--haplotagged", "--region"]
        self.call("intron", *flags, "demo_contig:51-450", error="No usable HP/PS tags")
        self.call("exon", *flags, "demo_contig:451-451")

    def test_automatic_phasing_keeps_spanning_reads_once(self):
        # The mock model emits no markers, so the P pass uses empty haplotype groups.
        rows = self.call(
            "auto", "--mode", "p", "--region", "demo_contig:405-405", "demo_contig:821-821"
        )
        self.assertEqual([int(r.split("\t")[1]) for r in rows], [405, 821, 405, 821])
        with pysam.AlignmentFile(self.demo / "auto.haplotagged.bam", require_index=True) as bam:
            names = [r.query_name for r in bam.fetch("demo_contig")]
            self.assertEqual(len(names), 32)
            self.assertEqual(len(set(names)), 32)
