import os
import shlex
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pysam

from alicia import __version__
from alicia.__main__ import main
from alicia.caller import ensure_tensor
from alicia.inference import load_model
from alicia.runlog import RunLog, haplotag_summary
from alicia.weights import PLATFORMS, identify
from examples.make_demo import CONTIG, make_demo
from examples.make_demo import main as demo_main


class DemoCommandTests(unittest.TestCase):
    def test_help_and_invalid_arguments_do_not_create_files(self):
        with patch("examples.make_demo.make_demo") as generate:
            for args, code in [(["--help"], 0), ([], 2), (["demo", "extra"], 2)]:
                with (
                    self.subTest(args=args),
                    redirect_stdout(StringIO()) as out,
                    redirect_stderr(StringIO()) as err,
                ):
                    with self.assertRaises(SystemExit) as result:
                        demo_main(args)
                    self.assertEqual(result.exception.code, code)
                    self.assertIn("OUTPUT_DIR", out.getvalue() if code == 0 else err.getvalue())
            generate.assert_not_called()

    def test_existing_demo_is_preserved(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder) / "my demo"
            demo_main([str(directory)])
            before = {p.name: p.read_bytes() for p in directory.iterdir()}
            self.assertIn("reads.bam", before)
            with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as result:
                demo_main([str(directory)])
            self.assertEqual(result.exception.code, 1)
            self.assertIn("already exists", err.getvalue())
            self.assertEqual(before, {p.name: p.read_bytes() for p in directory.iterdir()})


class FeatureGeneratorTests(unittest.TestCase):
    def test_source_build_only_when_needed(self):
        with TemporaryDirectory() as d, patch("alicia.caller.subprocess.run") as make:
            root = Path(d)
            source = root / "src/pileup.c"
            tensor = root / "build/alicia_tensor"
            source.parent.mkdir()
            source.touch()
            tensor.parent.mkdir()
            with patch.multiple("alicia.caller", ROOT=root, TENSOR=tensor, BUNDLED=False):
                ensure_tensor()
                self.assertEqual(make.call_args.kwargs["cwd"], root)
                self.assertIn("build/alicia_tensor", make.call_args.args[0])
                make.reset_mock()
                tensor.touch()
                ensure_tensor()
                make.assert_not_called()
                os.utime(tensor, (1, 1))
                ensure_tensor()
                make.assert_called_once()

    def test_wheel_never_runs_make(self):
        with TemporaryDirectory() as d, patch("alicia.caller.subprocess.run") as make:
            tensor = Path(d) / "alicia_tensor"
            with patch.multiple("alicia.caller", TENSOR=tensor, BUNDLED=True):
                with self.assertRaisesRegex(FileNotFoundError, "Reinstall Alicia"):
                    ensure_tensor()
                tensor.touch()
                ensure_tensor()
            make.assert_not_called()


class CommandLineTests(unittest.TestCase):
    def test_device_defaults_and_overrides(self):
        argv = [
            "alicia", "call", "--platform", "ont_drna004", "--bam", "reads.bam",
            "--ref", "genome.fa", "--output", "calls.vcf",
        ]
        cases = [
            ([], (4, 1, 4)),
            (["--device", "cuda"], (4, 2, 1)),
            (["--device", "cuda", "--workers", "1"], (1, 1, 1)),
            (["--device", "cuda", "--inference-workers", "1"], (4, 1, 1)),
            (["--threads", "3", "--inference-workers", "4", "--device", "cuda"], (4, 4, 3)),
            (["--device", "cpu", "--inference-workers", "2", "--threads", "1"], (4, 2, 1)),
        ]
        for mode in (["b"], ["p"], ["p", "--haplotagged"]):
            for flags, expected in cases:
                with self.subTest(mode=mode, flags=flags), patch("alicia.caller.run") as run:
                    with patch("sys.argv", argv + ["--mode", *mode] + flags):
                        main()
                    args = run.call_args.args[0]
                    self.assertEqual((args.workers, args.inference_workers, args.threads), expected)

    def test_version(self):
        with patch("sys.argv", ["alicia", "--version"]), redirect_stdout(StringIO()) as out:
            with self.assertRaises(SystemExit) as result:
                main()
        self.assertEqual(result.exception.code, 0)
        self.assertEqual(out.getvalue().strip(), f"Alicia {__version__}")

    def test_reference_options(self):
        for flag in ("--ref", "-r"):
            argv = [
                "alicia", "call", "--platform", "ont_drna004", "--mode", "b",
                "--bam", "reads.bam", flag, "genome.fa", "--output", "calls.vcf",
            ]
            with self.subTest(flag=flag), patch("sys.argv", argv), patch("alicia.caller.run") as run:
                main()
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0].ref, Path("genome.fa"))

    def test_sample_name(self):
        with TemporaryDirectory() as d, patch("alicia.caller.load_model") as load_model:
            demo = Path(d) / "demo"
            make_demo(demo)
            vcf = demo / "calls.vcf"
            argv = [
                "alicia", "call", "--platform", "ont_drna004", "--bam", str(demo / "reads.bam"),
                "--ref", str(demo / "ref.fa"), "--contigs", CONTIG,
                "--output", str(vcf), "--sample",
            ]
            for name in ("", "A B", "A\tB", "A\nB", "A\u3000B"):
                with self.subTest(name=name), patch("sys.argv", argv + [name]):
                    with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as result:
                        main()
                    self.assertEqual(result.exception.code, 1)
                    self.assertIn("cannot be empty or contain whitespace", err.getvalue())
            load_model.assert_not_called()
            self.assertFalse(vcf.exists())

            name = "HG004:RNA+1"
            with patch("sys.argv", argv + [name]), patch("alicia.caller.call_contig", return_value=0):
                main()
            with pysam.VariantFile(vcf) as calls:
                self.assertEqual(list(calls.header.samples), [name])

    def test_contig_selection(self):
        names = ["1", "chr20", "chr22", "chrX", "chrY", "chrM"]
        with TemporaryDirectory() as d, patch("alicia.caller.load_model"):
            ref = Path(d) / "ref.fa"
            bam = Path(d) / "reads.bam"
            ref.write_text("".join(f">{name}\nAAAA\n" for name in names))
            pysam.faidx(str(ref))
            with pysam.AlignmentFile(
                bam, "wb", reference_names=names, reference_lengths=[4] * len(names)
            ):
                pass
            pysam.index(str(bam))
            bed = Path(d) / "mixed.bed"
            bed.write_text("chrX\t1\t3\nchr20\t0\t4\nchr20\t1\t2\n")
            cases = [
                ([], ["1", "chr20", "chr22"]),
                (["--contigs", "chrX"], ["chrX"]),
                (["--contigs", "chr20", "chrX", "chrY"], ["chr20", "chrX", "chrY"]),
                (["--contigs", "chr20", "--contigs", "chrX"], ["chr20", "chrX"]),
                (["--bed", str(bed)], ["chr20", "chrX"]),
                (["--region", "chrX:2-3", "chr20:1-4"], ["chr20", "chrX"]),
            ]
            for i, (flags, expected) in enumerate(cases):
                vcf = Path(d) / f"calls{i}.vcf"
                argv = [
                    "alicia", "call", "--platform", "ont_drna004", "--bam", str(bam),
                    "--ref", str(ref), "--output", str(vcf), *flags,
                ]
                with self.subTest(flags=flags), patch("sys.argv", argv), redirect_stderr(StringIO()):
                    with patch("alicia.caller.call_contig", return_value=0) as call_contig:
                        main()
                    self.assertEqual([call.args[2] for call in call_contig.call_args_list], expected)
                    with pysam.VariantFile(vcf) as calls:
                        self.assertEqual(list(calls.header.contigs), expected)

    def test_invalid_call_options(self):
        argv = [
            "alicia", "call", "--platform", "ont_drna004", "--bam", "reads.bam",
            "--ref", "genome.fa", "--output", "calls.vcf",
        ]
        cases = [
            (["--contig", "chr1"], "unrecognized arguments: --contig"),
            (["--no-bam-output"], "--no-bam-output requires --mode p"),
            (["--mode", "b", "--tmp-dir", "."], "--tmp-dir requires --mode p"),
            (["--mode", "p", "--haplotagged", "--no-bam-output"], "without --haplotagged"),
            (["--mode", "p", "--haplotagged", "--tmp-dir", "."], "without --haplotagged"),
        ]
        for flags, message in cases:
            with self.subTest(flags=flags), patch("sys.argv", argv + flags):
                with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as result:
                    main()
                self.assertEqual(result.exception.code, 2)
                self.assertIn(message, err.getvalue())

    def test_haplotagged(self):
        argv = [
            "alicia", "call", "--platform", "ont_drna004", "--bam", "reads.bam",
            "--ref", "genome.fa", "--output", "calls.vcf",
        ]
        for flags in ([], ["--haplotagged"]):
            with self.subTest(flags=flags), patch("sys.argv", argv + ["--mode", "p"] + flags):
                with patch("alicia.caller.run") as run:
                    main()
                self.assertEqual(run.call_args.args[0].haplotagged, bool(flags))

        with patch("sys.argv", argv + ["--haplotagged"]), redirect_stderr(StringIO()) as err:
            with self.assertRaises(SystemExit) as result:
                main()
        self.assertEqual(result.exception.code, 2)
        self.assertIn("--haplotagged requires --mode p", err.getvalue())

    def test_log_cannot_append_to_input(self):
        with TemporaryDirectory() as d:
            bed = Path(d) / "targets.bed"
            bed.write_text("chr20\t0\t10\n")
            os.link(bed, Path(d) / "sample.log")
            argv = [
                "alicia", "call", "--platform", "ont_drna004", "--bam", "reads.bam",
                "--ref", "ref.fa", "--bed", str(bed), "--output", str(Path(d) / "sample.vcf"),
            ]
            with patch("sys.argv", argv), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                main()
            self.assertIn("Log path conflicts with an input", err.getvalue())
            self.assertEqual(bed.read_text(), "chr20\t0\t10\n")

    def test_phase_log_keeps_warnings_and_counts_without_tool_progress(self):
        with (
            TemporaryDirectory() as d,
            (Path(d) / "calls.log").open("w+") as stream,
            patch("alicia.runlog.subprocess.run") as tool,
            redirect_stderr(StringIO()) as terminal,
        ):
            log = RunLog(stream)
            log.select("chr20", "phase")
            tool.return_value.stdout = (
                "processed 20000 reads\n[W::hts_idx_load3] stale index\n"
                "[W::hts_idx_load3] stale index\n"
            )
            log.tools.run("extractHAIRS")
            tool.return_value.stdout = "OUTPUTTING PHASED VCF TO FILE /tmp/phased.vcf\n"
            log.tools.run("HAPCUT2")
            tool.return_value.stdout = (
                "WARNING: missing sample\n== SUMMARY ==\n"
                "Total alignments processed:           142\n"
                "Alignments that could be tagged:       96\nFinished in 0.0 s\n"
            )
            log.tools.run("whatshap", "haplotag")
            log.completed(log.tools.summary)
            stream.seek(0)
            self.assertEqual([line.split("] ", 1)[1].strip() for line in stream], [
                "chr20 | Phasing | extractHAIRS | [W::hts_idx_load3] stale index",
                "chr20 | Phasing | whatshap | WARNING: missing sample",
                "chr20 | Phasing completed | Alignments processed: 142 | Haplotagged: 96",
            ])
            self.assertEqual(len(terminal.getvalue().splitlines()), 1)

    def test_missing_counts_are_distinct_from_zero_tags(self):
        summary = "Total alignments processed: 12\n"
        self.assertIn("unavailable", haplotag_summary(summary))
        self.assertEqual(
            haplotag_summary(summary + "Alignments that could be tagged: 0\n"),
            "Alignments processed: 12 | Haplotagged: 0",
        )

    def test_log_records_failed_step_and_retry(self):
        with TemporaryDirectory() as d, patch("alicia.caller.load_model"):
            demo = Path(d) / "my demo"
            make_demo(demo)
            vcf = demo / "sample.chr20.vcf"
            log = demo / "sample.chr20.log"
            argv = [
                "alicia", "call", "--platform", "ont_drna004", "--contigs", CONTIG,
                "--bam", str(demo / "reads.bam"), "--ref", str(demo / "ref.fa"),
                "--output", str(vcf),
            ]
            tool = demo / "bcftools"
            tool.write_text("#!/bin/sh\necho 'tool output'\necho 'tool detail' >&2\nexit 7\n")
            tool.chmod(0o755)
            with (
                patch.dict(os.environ, PATH=str(demo) + os.pathsep + os.environ["PATH"]),
                patch("sys.argv", argv + ["--mode", "p"]),
                patch("alicia.caller.call_contig", return_value=2),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as result,
            ):
                main()
            self.assertEqual(result.exception.code, 1)
            self.assertFalse(vcf.exists())
            failed = log.read_text()
            self.assertIn(f"Alicia {__version__}", failed)
            self.assertIn(f"Command: {shlex.join(argv)} --mode p", failed)
            self.assertIn("Device: cpu | Workers: 4 | Inference workers: 1", failed)
            self.assertIn(f"{CONTIG} | Phasing | Command: bcftools view", failed)
            self.assertIn(f"{CONTIG} | Phasing | bcftools | tool output", failed)
            self.assertIn(f"{CONTIG} | Phasing | bcftools | tool detail", failed)
            self.assertNotIn("tool detail", err.getvalue())
            self.assertNotIn("Completed in", failed)
            message = f"{CONTIG} | Phasing failed: bcftools exited with status 7"
            self.assertIn(message, failed)
            self.assertEqual(err.getvalue().count(message), 1)

            with patch("sys.argv", argv), patch("alicia.caller.predict"), redirect_stderr(StringIO()):
                main()
                retried = log.read_text()
                self.assertTrue(retried.startswith(failed))
                self.assertIn(f"Variants: 0 | Output: {vcf}", retried)
                with self.assertRaises(SystemExit):
                    main()
                self.assertEqual(log.read_text(), retried)

    def test_automatic_bam_output(self):
        def phase(bam, ref, vcf, chrom, length, sample, platform, work, log):
            tagged = work / "tagged.bam"
            with pysam.AlignmentFile(bam) as reads:
                with pysam.AlignmentFile(tagged, "wb", template=reads) as out:
                    for read in reads.fetch(chrom):
                        read.set_tag("HP", 1)
                        read.set_tag("PS", 405)
                        out.write(read)
            pysam.index(str(tagged))
            return tagged

        with (
            TemporaryDirectory() as d,
            patch("alicia.caller.load_model"),
            patch("alicia.caller.call_contig", return_value=2),
            patch("alicia.caller.haplotag", phase),
            redirect_stderr(StringIO()),
        ):
            demo = Path(d) / "demo"
            make_demo(demo)
            argv = [
                "alicia", "call", "--mode", "p", "--platform", "ont_drna004",
                "--bam", str(demo / "reads.bam"), "--ref", str(demo / "ref.fa"),
                "--contigs", CONTIG,
            ]
            with patch("sys.argv", argv + ["--output", str(demo / "a.vcf")]):
                main()
            log = (demo / "a.log").read_text()
            for step in ("Alicia-B", "Phasing", "Alicia-P"):
                self.assertEqual(log.count(f"{CONTIG} | {step} completed"), 1)
            self.assertIn("Variants: 2 |", log)  # Only the final P records count.
            saved = demo / "a.haplotagged.bam"
            with pysam.AlignmentFile(saved, require_index=True) as bam:
                reads = list(bam.fetch(CONTIG))
                self.assertEqual(len(reads), 32)
                self.assertTrue(all(r.get_tag("HP") == 1 and r.get_tag("PS") == 405 for r in reads))

            flags = ["--output", str(demo / "b.vcf"), "--no-bam-output", "--tmp-dir", d]
            with patch("sys.argv", argv + flags):
                main()
            self.assertTrue((demo / "b.vcf").is_file())
            self.assertFalse(list(demo.glob("b.haplotagged.*")))
            self.assertTrue(saved.exists())

    def test_haplotagged_selected_contigs(self):
        # Only chr2 has a usable tagged read. No variant candidates or weights are needed.
        with TemporaryDirectory() as d, patch("alicia.caller.load_model") as load_model:
            ref = Path(d) / "ref.fa"
            bam = Path(d) / "reads.bam"
            vcf = Path(d) / "calls.vcf"
            contigs = ["chr1", "chr2", "chr3"]
            ref.write_text("".join(f">{chrom}\n{'A' * 100}\n" for chrom in contigs))
            pysam.faidx(str(ref))
            with pysam.AlignmentFile(
                bam, "wb", reference_names=contigs, reference_lengths=[100] * 3
            ) as out:
                for tid, hp, ps, mq in [
                    (0, 1, None, 60), (0, None, 1, 60), (0, 2, 0, 60), (0, 3, 1, 60),
                    (0, "1", 1, 60), (0, 1, "1", 60), (0, 1.0, 1, 60), (0, 1, 1, 4),
                    (1, 2, 1, 60),
                ]:
                    read = pysam.AlignedSegment()
                    read.query_name = "read"
                    read.reference_id = tid
                    read.reference_start = 0
                    read.mapping_quality = mq
                    read.query_sequence = "A" * 80
                    read.cigarstring = "80M"
                    if hp is not None:
                        read.set_tag("HP", hp)
                    if ps is not None:
                        read.set_tag("PS", ps)
                    out.write(read)
            pysam.index(str(bam))
            argv = [
                "alicia", "call", "--platform", "ont_drna004", "--mode", "p", "--haplotagged",
                "--bam", str(bam), "--ref", str(ref), "--output", str(vcf),
            ]
            with (
                patch("sys.argv", argv + ["--contigs", "chr1"]),
                patch("alicia.caller.call_contig", return_value=0) as call_contig,
                redirect_stderr(StringIO()) as err,
            ):
                with self.assertRaises(SystemExit) as result:
                    main()
            load_model.assert_not_called()
            call_contig.assert_not_called()
            self.assertEqual(result.exception.code, 1)
            self.assertIn("No usable HP/PS tags found in the selected regions", err.getvalue())
            self.assertIn("Remove --haplotagged", err.getvalue())
            self.assertIn("--mode p (automatic phasing)", err.getvalue())
            self.assertIn("--mode b (Alicia-B)", err.getvalue())
            self.assertFalse(vcf.exists())

            with patch("sys.argv", argv), redirect_stderr(StringIO()):
                main()
            load_model.assert_called_once()
            self.assertTrue(vcf.is_file())
            log = vcf.with_suffix(".log").read_text()
            self.assertIn("chr2 | Alicia-P completed", log)
            self.assertNotIn("Alicia-B completed", log)
            self.assertNotIn("Phasing completed", log)

    def test_download_selects_platform_pair(self):
        for platform in PLATFORMS:
            argv = ["alicia", "download", "--platform", platform]
            with self.subTest(platform=platform), patch("sys.argv", argv):
                with patch("alicia.__main__.download") as download, redirect_stdout(StringIO()):
                    main()
                self.assertCountEqual(
                    [call.args[1] for call in download.call_args_list],
                    [identify(platform, "b"), identify(platform, "p")],
                )

    def test_download_selects_single_model(self):
        for platform in PLATFORMS:
            for mode in ("b", "p"):
                argv = [
                    "alicia", "download", "--platform", platform, "--mode", mode,
                    "--models", "weights",
                ]
                with self.subTest(platform=platform, mode=mode), patch("sys.argv", argv):
                    with patch("alicia.__main__.download") as download, redirect_stdout(StringIO()):
                        main()
                    download.assert_called_once_with(Path("weights"), identify(platform, mode))

    def test_download_selects_mode_across_platforms(self):
        for mode in ("b", "p"):
            argv = ["alicia", "download", "--mode", mode]
            with self.subTest(mode=mode), patch("sys.argv", argv):
                with patch("alicia.__main__.download") as download, redirect_stdout(StringIO()):
                    main()
                self.assertCountEqual(
                    [call.args[1] for call in download.call_args_list],
                    [identify(platform, mode) for platform in PLATFORMS],
                )

    def test_download_all_models(self):
        argv = ["alicia", "download"]
        with patch("sys.argv", argv), patch("alicia.__main__.download") as download:
            with redirect_stdout(StringIO()):
                main()
        self.assertCountEqual(
            [call.args[1]["file"] for call in download.call_args_list],
            [f"Alicia-{mode}-{platform}.pth" for platform in PLATFORMS for mode in ("B", "P")],
        )

    def test_interrupted_download_preserves_existing_weights(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            target = directory / identify("ont_drna004", "p")["file"]
            target.write_bytes(b"old weights")
            argv = [
                "alicia", "download", "--platform", "ont_drna004", "--mode", "p", "--models", d,
            ]
            for error in (IncompleteRead(b"partial"), TimeoutError("timed out")):
                with (
                    self.subTest(error=error),
                    patch("sys.argv", argv),
                    patch("alicia.weights.urlopen", return_value=BytesIO()) as request,
                    redirect_stderr(StringIO()) as err,
                ):
                    with patch.object(request.return_value, "read", side_effect=[b"chunk", error]):
                        with self.assertRaises(SystemExit) as result:
                            main()
                    self.assertEqual(result.exception.code, 1)
                    self.assertIn(target.name, err.getvalue())
                    self.assertNotIn("Traceback", err.getvalue())
                    self.assertEqual(target.read_bytes(), b"old weights")
                    self.assertEqual(list(directory.iterdir()), [target])

    def test_missing_or_invalid_model_suggests_custom_directory(self):
        info = identify("ont_drna004", "p")
        with TemporaryDirectory() as folder, patch("alicia.weights.urlopen") as request:
            directory = Path(folder) / "user's models"
            directory.mkdir()
            for error in (FileNotFoundError, ValueError):
                if error is ValueError:
                    (directory / info["file"]).write_bytes(b"corrupt")
                with self.assertRaises(error) as result:
                    load_model(directory, info, "cpu")
                command = str(result.exception).split(". Run ", 1)[1]
                self.assertEqual(
                    shlex.split(command),
                    ["alicia", "download", "--platform", info["platform"], "--models", str(directory)],
                )
            request.assert_not_called()
