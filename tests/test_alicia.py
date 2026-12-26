import subprocess
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pysam
import torch

from alicia.gt21 import GT21_LABELS_MAP
from alicia.inference import load_model, normalize, parse
from alicia.vcf import indel_bases, output_with
from alicia.weights import DEFAULT_DIR, MODELS, PLATFORMS, TENSOR, download, identify
from examples.make_demo import CONTIG, make_demo


class ModelTests(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(len(PLATFORMS), 5)
        self.assertEqual(len(MODELS), 10)
        for platform in PLATFORMS:
            b, p = (identify(platform, m) for m in ("b", "p"))
            self.assertEqual(b["normalization"], p["normalization"])
            self.assertEqual(b["file"], f"Alicia-B-{platform}.pth")
            self.assertEqual(p["file"], f"Alicia-P-{platform}.pth")
        self.assertEqual(len({m["sha256"] for m in MODELS}), len(MODELS))
        self.assertTrue(all(m["release_tag"] for m in MODELS))

    def test_download_uses_model_release(self):
        content = b"test weights"
        info = {
            "file": "model.pth",
            "release_tag": "models-test",
            "bytes": len(content),
            "sha256": sha256(content).hexdigest(),
        }
        with TemporaryDirectory() as d, patch("alicia.weights.urlopen") as request:
            request.return_value = BytesIO(content)
            path = download(Path(d), info)
            self.assertEqual(path.read_bytes(), content)
            self.assertEqual(download(Path(d), info), path)
            request.assert_called_once()
            self.assertEqual(
                request.call_args.args[0],
                "https://github.com/yanny-zhang/Alicia/releases/download/models-test/model.pth",
            )

    def test_download_replaces_only_after_verification(self):
        content = b"new weights"
        info = dict(identify("ont_drna004", "b"), bytes=len(content), sha256=sha256(content).hexdigest())
        with TemporaryDirectory() as d, patch("alicia.weights.urlopen") as request:
            directory = Path(d)
            target = directory / info["file"]
            for old in (b"short", b"old weights"):
                with self.subTest(old=old):
                    target.write_bytes(old)
                    request.return_value = BytesIO(b"bad weights")
                    with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                        download(directory, info)
                    self.assertEqual(target.read_bytes(), old)
                    self.assertEqual(list(directory.iterdir()), [target])

                    request.return_value = BytesIO(content)
                    self.assertEqual(download(directory, info), target)
                    self.assertEqual(target.read_bytes(), content)

    def test_insertion_anchor(self):
        evidence = {"I" + "A" * 16: 2, "I" + "C" * 17: 9, "D" + "T" * 16: 7}
        self.assertEqual(indel_bases(evidence, "I"), "A" * 16)
        self.assertEqual(indel_bases(evidence, "D"), "T" * 16)

    def test_coverage(self):
        params = identify("ont_drna004", "p")["normalization"]
        main = np.zeros((1, 65, 19), dtype=np.int32)
        main[0, 32, 0] = 50
        h = np.zeros((1, 65, 19), dtype=np.int32)
        h[0, 32, 1] = 12
        h[0, 32, 18] = 15
        a, x, y = normalize([main, h, h], params)
        self.assertEqual(a[0, 32, 0], 25)
        self.assertEqual(x[0, 32, 1], 6)
        self.assertEqual(y[0, 32, 18], 25)

    def test_local_weights(self):
        paths = [m for m in MODELS if (DEFAULT_DIR / m["file"]).is_file()]
        if not paths:
            self.skipTest("Download weights for model checks")
        torch.set_num_threads(1)
        with torch.no_grad():
            for info in paths:
                model = load_model(DEFAULT_DIR, info, "cpu")
                checkpoint = torch.load(
                    DEFAULT_DIR / info["file"], map_location="meta", weights_only=True
                )
                self.assertEqual(
                    set(checkpoint), {"platform", "mode", "normalization", "model_state_dict"}
                )
                x = torch.randn(2, 65, 19)
                if info["mode"] == "b":
                    out = model(x)
                else:
                    h1, h2 = torch.randn_like(x), torch.randn_like(x)
                    out = model(x, h1, h2)
                    torch.testing.assert_close(out, model(x, h2, h1), atol=0, rtol=0)
                self.assertEqual(out.shape, (2, 24))
                for head in (out[:, :21], out[:, 21:]):
                    torch.testing.assert_close(head.sum(-1), torch.ones(2))


class VcfTests(unittest.TestCase):
    def test_allele_depths_and_frequencies_follow_alt_order(self):
        cases = [
            ("CG", "XG 4 XC 6", "A", "C,G", "1/2", "10,6,4", "0.3000,0.2000"),
            ("CG", "XC 4 XG 6", "A", "G,C", "1/2", "10,6,4", "0.3000,0.2000"),
            ("CDel", "XC 6 DT 4", "AT", "A,CT", "1/2", "10,4,6", "0.2000,0.3000"),
            ("CIns", "XC 6 IAT 4", "A", "C,AT", "1/2", "10,6,4", "0.3000,0.2000"),
            ("AC", "XC 10", "A", "C", "0/1", "10,10", "0.5000"),
            ("ADel", "DT 10", "AT", "A", "0/1", "10,10", "0.5000"),
        ]
        for label, evidence, ref, alt, gt, ad, af in cases:
            with self.subTest(label=label, evidence=evidence):
                scores = np.zeros(21, dtype=np.float32)
                scores[GT21_LABELS_MAP[label]] = 1
                records = []
                output_with(
                    "chr20:451:" + "A" * 33 + "T" * 32,
                    f"20-RA 10 {evidence}",
                    scores,
                    np.array([0, 0, 1], dtype=np.float32),
                    records.append,
                )
                (record,) = records
                fields = record.split("\t")
                self.assertEqual(fields[3:5], [ref, alt])
                sample = dict(zip(fields[8].split(":"), fields[9].split(":")))
                self.assertEqual((sample["GT"], sample["DP"]), (gt, "20"))
                self.assertEqual((sample["AD"], sample["AF"]), (ad, af))


class PileupTests(unittest.TestCase):
    def rows(self, demo, bam, mode):
        command = [TENSOR, bam, demo / "ref.fa", CONTIG, mode]
        rows = subprocess.check_output(command, text=True).splitlines()
        return [parse(row, mode == "p") for row in rows]

    def test_groups_and_tags(self):
        with TemporaryDirectory() as d:
            demo = Path(d) / "demo"
            make_demo(demo)
            bam = demo / "tagged.bam"
            with pysam.AlignmentFile(demo / "reads.bam", "rb") as reads:
                with pysam.AlignmentFile(bam, "wb", template=reads) as tagged:
                    for i, read in enumerate(reads):
                        if i % 4 != 3:
                            read.set_tag("HP", 1 if i % 4 == 1 else 2)
                            read.set_tag("PS", 0 if i % 4 == 2 else 405)
                        tagged.write(read)
            pysam.index(str(bam))
            unphased = self.rows(demo, bam, "b")
            phased = self.rows(demo, bam, "p")
            self.assertEqual(
                [int(r[0].split(":")[1]) for r in phased], [405, 606, 821, 1106, 1274, 1422]
            )
            self.assertEqual(len(unphased), len(phased))
            for (site, alt, (main,)), (p_site, p_alt, (all_reads, h1, h2)) in zip(unphased, phased):
                self.assertEqual((site, alt), (p_site, p_alt))
                np.testing.assert_array_equal(main, all_reads)
                ref = "ACGT".index(site.rsplit(":", 1)[1][32])
                alt_idx = (ref + 1) % 4
                self.assertEqual(main.shape, (65, 19))
                self.assertEqual(main[32, ref] + main[32, 7 + ref], -16)
                self.assertEqual(main[32, alt_idx] + main[32, 7 + alt_idx], 16)
                self.assertEqual(h1[32, 7 + alt_idx], 8)
                self.assertEqual(h2[32, 7 + ref], -8)
                for hap in (h1, h2):
                    self.assertEqual(np.abs(hap[32, :14]).sum(), 8)
                    np.testing.assert_array_equal(main[:, 18], hap[:, 18])

    def test_indels_and_gaps(self):
        with TemporaryDirectory() as d:
            demo = Path(d)
            ref = demo / "ref.fa"
            ref.write_text(f">{CONTIG}\n" + "A" * 400 + "\n")
            pysam.faidx(str(ref))
            bam = demo / "reads.bam"
            header = {"SQ": [{"SN": CONTIG, "LN": 400}]}
            with pysam.AlignmentFile(bam, "wb", header=header) as f:
                for start in (0, 200):
                    for n in range(4):
                        read = pysam.AlignedSegment()
                        read.query_name = f"read{start}_{n}"
                        read.reference_id = 0
                        read.reference_start = start
                        read.mapping_quality = 5
                        read.cigarstring = "40M2I40M2D40M"
                        read.query_sequence = "C" + "A" * 39 + "TG" + "A" * 79 + "C"
                        read.query_qualities = [25] * 122
                        f.write(read)
            pysam.index(str(bam))
            rows = self.rows(demo, bam, "b")
            # Gaps break the window. The two mismatches at its edges have no full context.
            self.assertEqual([int(r[0].split(":")[1]) for r in rows], [40, 80, 240, 280])
            self.assertEqual([r[1] for r in rows], ["4-IATG 4", "4-DAA 4"] * 2)
            self.assertEqual(rows[0][2][0][32, 4], 4)
            self.assertEqual(rows[1][2][0][32, 5], 4)
            np.testing.assert_array_equal(rows[1][2][0][33:35, 6], [4, 4])


if __name__ == "__main__":
    unittest.main()
