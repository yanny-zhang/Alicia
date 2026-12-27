"""Schedule paired pileup and inference blocks or batches on persistent workers."""

from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import closing
from functools import cache, partial
from itertools import islice

from .inference import load_model, predict
from .pileup import ordered_rows
from .runlog import ToolLog
from .weights import TENSOR, identify


@cache
def _worker_model(directory, platform, device, mode):
    # Each spawned process owns its models. Reuse them across contigs and passes.
    info = identify(platform, mode)
    return load_model(directory, info, device), info["normalization"]


def _run_logged(task, *args):
    """Send this task's diagnostics back with its result or exception."""
    log = ToolLog()
    try:
        result = task(*args, log)
    except Exception as exc:
        exc.tool_messages = log.messages
        raise
    return result, log.messages, log.summary


def _call_block(args, chrom, ranges, part, bam, mode, log):
    """Keep candidate tensors local to the process that consumes the C pipe."""
    model, params = _worker_model(args.models, args.platform, args.device, mode)
    cmd = [TENSOR, bam, args.ref, chrom, mode, ranges]
    with (
        part.open("x") as out,
        log.pileup_stderr() as errors,
        closing(ordered_rows([cmd], 1, stderr=errors)) as rows,
    ):
        predict(rows, model, params, args.device, mode == "p", args.batch_size,
                lambda record: print(record, file=out))


def call_blocks(pool, args, blocks, output, phase=None, *, log):
    """Refill one bounded pool across contigs, including both passes of automatic P."""
    pending = {}
    parts = []
    blocks = iter(blocks)
    planned = defaultdict(list)
    totals = {}
    finished = Counter()
    tagged = {}
    ready = deque()
    try:
        while True:
            log.stage = "Scheduling inference"
            while len(pending) < 2 * args.inference_workers:
                if ready:
                    key, chrom, ranges = ready.popleft()
                    mode, bam = "p", tagged[chrom]
                else:
                    block = next(blocks, None)
                    if block is None:
                        break
                    key, chrom, ranges, last = block
                    mode, bam = args.mode, args.bam
                    if phase:
                        mode = "b"
                        planned[chrom].append((key, chrom, ranges))
                    if last:
                        totals[chrom] = key[1] + 1
                part = ranges.with_suffix(f".{mode}.vcf")
                if mode == args.mode:
                    parts.append((key, part))
                task = pool.submit(_run_logged, _call_block, args, chrom, ranges, part, bam, mode)
                pending[task] = (mode, chrom)
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                mode, chrom = pending.pop(future)
                log.select(chrom, mode)
                result, messages, summary = future.result()
                for message in messages:
                    log.report(message)
                if mode == "phase":
                    tagged[chrom] = result
                    log.completed(summary)
                    ready.extend(planned.pop(chrom))
                    continue
                # A contig can go idle before its last range has even been planned.
                finished[mode, chrom] += 1
                if finished[mode, chrom] != totals.get(chrom):
                    continue
                log.completed()
                if not phase:
                    continue
                if mode == "b":
                    task = pool.submit(_run_logged, phase, chrom, planned[chrom])
                    pending[task] = ("phase", chrom)
                elif args.no_bam_output:
                    bam = tagged.pop(chrom)
                    bam.unlink()
                    bam.with_suffix(".bam.bai").unlink()
    finally:
        for future in pending:
            future.cancel()

    log.stage = "Merging VCF records"
    log.variants = merge_parts(parts, output)
    return tagged


def merge_parts(parts, output):
    """Merge complete blocks in BAM header and block order."""
    count = 0
    for _, part in sorted(parts):
        with part.open() as source:
            while chunk := source.read(65536):
                output.write(chunk)
                count += chunk.count("\n")
    return count


def _predict_batch(directory, platform, device, mode, rows):
    model, params = _worker_model(directory, platform, device, mode)
    records = []
    predict(rows, model, params, device, mode == "p", len(rows), records.append)
    return records


def ordered_batches(pool, task, rows, batch_size, limit):
    """Bound outstanding work even when a later batch finishes before the first."""
    pending = deque()
    stream = iter(rows)
    try:
        while batch := list(islice(stream, batch_size)):
            pending.append(pool.submit(task, batch))
            if len(pending) == limit:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()


def predict_parallel(pool, args, mode, rows, emit):
    # Batch the merged stream, not individual chunks. This keeps batch boundaries
    # identical to serial inference, including the final partial batch.
    task = partial(_predict_batch, args.models, args.platform, args.device, mode)
    for records in ordered_batches(pool, task, rows, args.batch_size, 2 * args.inference_workers):
        for record in records:
            emit(record)
