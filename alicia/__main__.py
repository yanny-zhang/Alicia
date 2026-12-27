"""Command-line interface for Alicia."""

import argparse
import subprocess
import time
from pathlib import Path

from . import __version__
from .runlog import RunFailed
from .weights import DEFAULT_DIR, MODELS, PLATFORMS, download


def main():
    parser = argparse.ArgumentParser(prog="alicia", description=__doc__)
    parser.add_argument("--version", action="version", version=f"Alicia {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="Download and verify inference weights")
    call = commands.add_parser(
        "call", help="Call small variants from an indexed RNA BAM", allow_abbrev=False
    )
    for p in (get, call):
        p.add_argument(
            "--platform", choices=PLATFORMS, required=p is call, help="Sequencing configuration"
        )
        p.add_argument("--models", type=Path, default=DEFAULT_DIR, help="Model directory")
    get.add_argument(
        "--mode", choices=["b", "p"],
        help="Download only Alicia-B or Alicia-P (default: both). Automatic phasing needs both.",
    )
    call.add_argument(
        "--mode",
        choices=["b", "p"],
        default="b",
        help="b for unphased calling (default), p for automatic phasing and phase-aware calling",
    )
    call.add_argument(
        "--haplotagged",
        action="store_true",
        help="In mode p, use existing HP/PS tags in the input BAM and skip automatic phasing.",
    )
    call.add_argument(
        "--no-bam-output",
        action="store_true",
        help="Skip saving the haplotagged BAM and index after automatic phasing.",
    )
    call.add_argument(
        "-b", "--bam", type=Path, required=True, help="Coordinate-sorted, indexed RNA BAM"
    )
    call.add_argument("-r", "--ref", type=Path, required=True, help="Indexed reference FASTA")
    call.add_argument(
        "-o", "--output", type=Path, required=True,
        help="New uncompressed VCF file (.vcf) with a matching .log file",
    )
    call.add_argument(
        "--sample", default="SAMPLE",
        help="Nonempty VCF sample name without whitespace (default: %(default)s)",
    )
    targets = call.add_mutually_exclusive_group() #创建一个互斥参数组
    targets.add_argument(
        "--contigs",
        nargs="+",
        action="extend",
        metavar="CONTIG",
        help="Analyze whole contigs. Default without a selection: human autosomes (1-22).",
    )
    targets.add_argument(
        "--region", nargs="+", action="extend", metavar="CONTIG:START-END",
        help="Analyze one or more intervals (1-based, inclusive).",
    )
    targets.add_argument(
        "--bed", type=Path, metavar="FILE",
        help="Analyze intervals from a BED file (0-based, end exclusive).",
    )
    call.add_argument(
        "--device", choices=["cpu", "cuda"], default="cpu",
        help="Inference device (default: %(default)s)",
    )
    call.add_argument(
        "--batch-size", type=int, default=512,
        help="Candidate sites per inference batch (default: %(default)s)",
    )
    call.add_argument(
        "--threads", type=int,
        help="PyTorch CPU threads per inference process (default: 4 on CPU, 1 on CUDA)",
    )
    call.add_argument(
        "--workers", type=int, default=4,
        help="Concurrent pileup processes per contig, 1 disables splitting (default: %(default)s)",
    )
    call.add_argument(
        "--inference-workers", type=int,
        help="Inference processes on one device (default: 2 on CUDA, 1 on CPU or with --workers 1)",
    )
    call.add_argument(
        "--tmp-dir", type=Path,
        help="Existing directory for automatic phasing files (default: output VCF directory).",
    )
    args = parser.parse_args()
    try:
        if args.command == "download":
            for model in MODELS:
                if args.platform and model["platform"] != args.platform:
                    continue
                if args.mode and model["mode"] != args.mode:
                    continue
                print(download(args.models, model))
        else:
            if args.haplotagged and args.mode != "p":
                call.error("--haplotagged requires --mode p")
            if args.mode != "p" or args.haplotagged:
                if args.no_bam_output:
                    call.error("--no-bam-output requires --mode p without --haplotagged")
                if args.tmp_dir is not None:
                    call.error("--tmp-dir requires --mode p without --haplotagged")
            started = time.monotonic()
            from .caller import run

            if args.inference_workers is None:
                args.inference_workers = 2 if args.device == "cuda" and args.workers > 1 else 1
            if args.threads is None:
                args.threads = 1 if args.device == "cuda" else 4
            run(args, started)
    except RunFailed:
        parser.exit(1)
    except KeyboardInterrupt:
        parser.exit(130)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"alicia: {exc}\n")


if __name__ == "__main__":
    main()
