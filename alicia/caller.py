"""Run Alicia on coordinate-sorted, indexed BAMs."""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import pysam
import torch

from . import __version__
from .inference import load_model, predict
from .parallel import call_blocks, merge_parts, predict_parallel
from .phase import haplotag, save_haplotagged_bam, subset_bam
from .pileup import iter_blocks, multiple_blocks, ordered_rows, pileup_inputs, write_ranges
from .regions import select_regions
from .runlog import run_log
from .weights import BUNDLED, ROOT, TENSOR, identify, verify

NO_HAPLOTAGS = 3  # Exit status of the tag check in src/pileup.c.

HEADERS = """##fileformat=VCFv4.2
##source=Alicia-{mode}-{version}
##FILTER=<ID=PASS,Description="All filters passed">
##FILTER=<ID=LowQual,Description="Quality below 2">
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype quality">
##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">
##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">
##FORMAT=<ID=AF,Number=A,Type=Float,Description="Alternate allele frequencies">"""


def header(out, mode, contigs, sample):
    print(HEADERS.format(mode=mode.upper(), version=__version__), file=out)
    for name, length in contigs.items():
        print(f"##contig=<ID={name},length={length}>", file=out)
    print(
        "#CHROM",
        "POS",
        "ID",
        "REF",
        "ALT",
        "QUAL",
        "FILTER",
        "INFO",
        "FORMAT",
        sample,
        sep="\t",
        file=out,
    )


def ensure_tensor(log=None):
    if BUNDLED:
        if not TENSOR.is_file():
            raise FileNotFoundError("Missing bundled alicia_tensor. Reinstall Alicia.")
        return

    source = ROOT / "src/pileup.c"
    if not TENSOR.is_file() or source.stat().st_mtime_ns > TENSOR.stat().st_mtime_ns:
        subprocess.run(
            ["make", "-s", "build/alicia_tensor"], cwd=ROOT, check=True, stdout=log, stderr=log,
            env={"HTSLIB_DIR": sys.prefix, **os.environ},
        )


def check_haplotags(bam, contigs, intervals, folder, log):
    for chrom in contigs:
        cmd = [TENSOR, "--check-haplotags", bam, chrom]
        if chrom in intervals:
            cmd.append(write_ranges(folder / "check.ranges", intervals[chrom]))
        log.stage = f"{chrom} | Checking haplotags"
        with log.tools.pileup_stderr() as errors:
            result = subprocess.run(cmd, stdout=errors, stderr=errors)
            if result.returncode != NO_HAPLOTAGS:
                result.check_returncode()
                return
    raise ValueError(
        "No usable HP/PS tags found in the selected regions.\n"
        "Remove --haplotagged and use --mode p (automatic phasing) or --mode b (Alicia-B)."
    )


def call_contig(bam, ref, chrom, output, mode, chunks, workers, infer, log):
    cmd = [TENSOR, bam, ref, chrom, mode]
    commands = [cmd + [path] if path is not None else cmd for path in chunks]

    count = 0

    def emit(record):
        nonlocal count
        print(record, file=output)
        count += 1

    with log.pileup_stderr() as errors, closing(ordered_rows(commands, workers, stderr=errors)) as lines:
        infer(mode, lines, emit)
    return count


def configure_torch(threads):
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def inference_pool(args, modes):
    # Fail before pileup even on empty inputs. Workers load weights lazily.
    for mode in modes:
        info = identify(args.platform, mode)
        verify(args.models / info["file"], info)
    return ProcessPoolExecutor(
        max_workers=args.inference_workers,
        mp_context=get_context("spawn"),
        initializer=configure_torch,
        initargs=(args.threads,),
    )


@contextmanager
def inference_session(args, auto_phase):
    """Keep one set of models per inference process for the entire call."""
    modes = ("b", "p") if auto_phase else (args.mode,)
    if args.inference_workers > 1:
        with inference_pool(args, modes) as pool:
            yield partial(predict_parallel, pool, args)
        return

    configure_torch(args.threads)
    models = {}
    for mode in modes:
        info = identify(args.platform, mode)
        models[mode] = load_model(args.models, info, args.device), info["normalization"]

    def infer(mode, lines, emit):
        model, params = models[mode]
        predict(lines, model, params, args.device, mode == "p", args.batch_size, emit)

    yield infer


def phase_blocks(args, contigs, intervals, scratch, chrom, blocks, log):
    """Phase a whole contig once, retaining its indexed BAM for the P blocks."""
    length = contigs[chrom]
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        work = Path(folder)
        first = work / "markers_input.vcf"
        with first.open("w") as dest:
            header(dest, "b", contigs, args.sample)
            merge_parts(((key, path.with_suffix(".b.vcf")) for key, _, path in blocks), dest)
        bam = args.bam
        if chrom in intervals:
            bam = subset_bam(bam, chrom, length, intervals[chrom], work, log)
        tagged = haplotag(bam, args.ref, first, chrom, length, args.sample, args.platform, work, log)
        index, _ = blocks[0][0]
        target = Path(scratch) / f"{index}.bam"
        tagged.with_suffix(".bam.bai").rename(target.with_suffix(".bam.bai"))
        return tagged.rename(target)


def run(args, started=None):
    if args.output.suffix != ".vcf":
        raise ValueError("Output file must end with .vcf")
    auto_phase = args.mode == "p" and not args.haplotagged
    outputs = [args.output]
    if auto_phase and not args.no_bam_output:
        bam_output = args.output.with_suffix(".haplotagged.bam")
        outputs.extend([bam_output, bam_output.with_suffix(".bam.bai")])
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with run_log(args, started) as log:
        _run(args, auto_phase, outputs, log)


def _run(args, auto_phase, outputs, log):
    bam_output = outputs[1] if len(outputs) > 1 else None
    if not args.sample or any(c.isspace() for c in args.sample):
        raise ValueError("Sample names cannot be empty or contain whitespace")
    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("Batch size and thread count must be positive")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.inference_workers < 1:
        raise ValueError("--inference-workers must be positive")
    if not Path(str(args.ref) + ".fai").is_file():
        raise FileNotFoundError("Missing FASTA index. Run samtools faidx first.")
    with (
        pysam.AlignmentFile(str(args.bam), "rb", require_index=True) as bam,
        pysam.FastaFile(str(args.ref)) as ref,
    ):
        contigs, intervals = select_regions(args, bam, ref)
    ensure_tensor(log.stream)
    tmp_dir = args.tmp_dir or args.output.parent
    paired = 1 < args.inference_workers <= args.workers and multiple_blocks(contigs, intervals)
    with (
        tempfile.TemporaryDirectory(dir=args.output.parent) as result,
        (tempfile.TemporaryDirectory(dir=tmp_dir) if bam_output or (paired and auto_phase) else nullcontext()) as scratch,
    ):
        if args.haplotagged:
            check_haplotags(args.bam, contigs, intervals, Path(result), log)
        log.stage = "Preparing inference"
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. Use --device cpu.")
        tmp = Path(result) / args.output.name
        # Each independent block needs one pileup and one inference process.
        # Keep shared inference batches when there are fewer pileups than models.
        if paired:
            with (
                tempfile.TemporaryDirectory(dir=result) as chunk_dir,
                inference_pool(args, ("b", "p") if auto_phase else (args.mode,)) as pool,
                tmp.open("w") as out,
                closing(iter_blocks(Path(chunk_dir), args.bam, contigs, intervals)) as blocks,
            ):
                header(out, args.mode, contigs, args.sample)
                phase = partial(phase_blocks, args, contigs, intervals, scratch) if auto_phase else None
                tagged = call_blocks(pool, args, blocks, out, phase, log=log)
            log.stage = "Writing outputs"
            if bam_output:
                save_haplotagged_bam([tagged[c] for c in contigs], Path(result) / bam_output.name, log.tools)
            for path in reversed(outputs):
                (Path(result) / path.name).replace(path)
            return
        parts = []
        with inference_session(args, auto_phase) as infer, tmp.open("w") as out:
            header(out, args.mode, contigs, args.sample)
            for chrom, length in contigs.items():
                log.select(chrom, "b" if auto_phase else args.mode)
                workspace = tempfile.TemporaryDirectory(dir=tmp_dir) if auto_phase else nullcontext()
                with workspace as folder, tempfile.TemporaryDirectory(dir=result) as chunk_dir:
                    chunks = pileup_inputs(
                        Path(chunk_dir), args.bam, chrom, length, intervals.get(chrom), args.workers
                    )
                    bam_path = args.bam
                    if auto_phase:
                        work = Path(folder)
                        first = work / "markers_input.vcf"
                        with first.open("w") as dest:
                            header(dest, "b", contigs, args.sample)
                            call_contig(
                                args.bam,
                                args.ref,
                                chrom,
                                dest,
                                "b",
                                chunks,
                                args.workers,
                                infer,
                                log.tools,
                            )
                        log.completed()
                        log.select(chrom, "phase")
                        if chrom in intervals:
                            bam_path = subset_bam(args.bam, chrom, length, intervals[chrom], work, log.tools)
                        bam_path = haplotag(
                            bam_path,
                            args.ref,
                            first,
                            chrom,
                            length,
                            args.sample,
                            args.platform,
                            work,
                            log.tools,
                        )
                        log.completed(log.tools.summary)
                        log.select(chrom, "p")
                    log.variants += call_contig(
                        bam_path,
                        args.ref,
                        chrom,
                        out,
                        args.mode,
                        chunks,
                        args.workers,
                        infer,
                        log.tools,
                    )
                    log.completed()
                    if bam_output:
                        part = Path(scratch) / f"{len(parts)}.bam"
                        parts.append(bam_path.rename(part))
                        if len(contigs) == 1:
                            bam_path.with_suffix(".bam.bai").rename(part.with_suffix(".bam.bai"))
        log.stage = "Writing outputs"
        if bam_output:
            save_haplotagged_bam(parts, Path(result) / bam_output.name, log.tools)
        # Publish the VCF last, after the BAM and index are complete.
        for path in reversed(outputs):
            (Path(result) / path.name).replace(path)
