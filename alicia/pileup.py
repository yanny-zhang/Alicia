"""Run native pileups concurrently and feed one ordered stream to inference."""

import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Condition

import pysam

CHUNK_SIZE = 5_000_000
READ_BYTES = 512 * 1024
PREFETCH_BYTES = 128 * 1024 * 1024


def next_gap(bam, chrom, cut, end):
    """Never restart HTSlib's depth limit in a connected set of alignments."""
    # Include skipped introns: a spliced read is still active in the pileup.
    for read in bam.fetch(chrom, cut, end):
        if read.reference_start > cut:
            break
        cut = max(cut, read.reference_end or cut)
        if cut >= end:
            return end
    return cut


def split_ranges(bam, chrom, spans):
    """Split near 5 Mb boundaries without changing the requested centers."""
    first = spans[0][0]
    width = spans[-1][1] - first
    count = (width + CHUNK_SIZE - 1) // CHUNK_SIZE
    size = (width + count - 1) // count
    block = []
    limit = first + size
    for start, end in spans:
        while start < end:
            if start >= limit:
                yield block
                block = []
                # Skip empty blocks between distant BED intervals.
                limit = first + ((start - first) // size + 1) * size
            stop = end if end <= limit else next_gap(bam, chrom, limit, end)
            block.append((start, stop))
            start = stop
    if block:
        yield block


def write_ranges(path, spans):
    with path.open("w") as out:
        for start, end in spans:
            print(start, end, file=out)
    return path


def pileup_inputs(folder, bam_path, chrom, length, spans, workers):
    """The C generator adds the 32 bp context to each half-open range."""
    targets = spans or [(0, length)]
    if workers == 1 or targets[-1][1] - targets[0][0] <= CHUNK_SIZE:
        return [write_ranges(folder / "targets.ranges", spans) if spans else None]
    with pysam.AlignmentFile(str(bam_path), "rb", require_index=True) as bam:
        return [
            write_ranges(folder / f"{i}.ranges", block)
            for i, block in enumerate(split_ranges(bam, chrom, targets))
        ]


def multiple_blocks(contigs, intervals):
    """Avoid spawning a pool when the selection fits in one block."""
    if len(contigs) > 1:
        return True
    chrom, length = next(iter(contigs.items()))
    targets = intervals.get(chrom, [(0, length)])
    return targets[-1][1] - targets[0][0] > CHUNK_SIZE


def iter_blocks(folder, bam_path, contigs, intervals):
    """Yield one block per contig in turn, with a stable genomic sort key.

    Look up gaps lazily so workers can start before the last boundary is known.
    Only the planner reads this handle. Each next_gap query finishes before
    another contig uses it.
    """
    with pysam.AlignmentFile(str(bam_path), "rb", require_index=True) as bam:
        active = deque()
        for index, (chrom, length) in enumerate(contigs.items()):
            targets = intervals.get(chrom, [(0, length)])
            active.append((index, chrom, enumerate(split_ranges(bam, chrom, targets))))
        while active:
            index, chrom, blocks = active.popleft()
            item = next(blocks, None)
            if item is None:
                continue
            number, spans = item
            # Never embed user-supplied contig names in file paths.
            path = write_ranges(folder / f"{index}.{number}.ranges", spans)
            end = intervals[chrom][-1][1] if chrom in intervals else contigs[chrom]
            yield (index, number), chrom, path, spans[-1][1] == end
            active.append((index, chrom, blocks))


def ordered_rows(commands, workers, stderr=None):
    """Read concurrently, buffering ahead within one budget in genomic order."""
    if len(commands) == 1:
        with subprocess.Popen(commands[0], stdout=subprocess.PIPE, stderr=stderr, text=True) as proc:
            try:
                yield from proc.stdout
            except BaseException:
                proc.terminate()
                raise
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, proc.args)
        return

    ready = Condition()
    running = set()
    buffered = 0
    current = 0
    stopped = False
    failure = None

    def produce(index, cmd, blocks):
        nonlocal buffered
        with ready:
            if stopped or failure:
                return
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr, text=True)
            running.add(proc)
        try:
            with proc, proc.stdout as lines:
                while rows := lines.readlines(READ_BYTES):
                    size = sum(map(sys.getsizeof, rows), sys.getsizeof(rows))
                    with ready:
                        # Later chunks can fill the shared budget. Always let the
                        # consumer's current chunk deliver one block to make progress.
                        ready.wait_for(lambda: stopped or buffered + size <= PREFETCH_BYTES
                                       or (index == current and not blocks))
                        if stopped:
                            return
                        buffered += size
                        blocks.append((rows, size))
                        ready.notify_all()
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        finally:
            with ready:
                running.remove(proc)

    def finished(task):
        nonlocal failure
        with ready:
            if not stopped and not failure:
                failure = task.exception()
            ready.notify_all()

    pending = deque()
    commands = enumerate(commands)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while True:
                while len(pending) < 2 * workers:
                    item = next(commands, None)
                    if item is None:
                        break
                    blocks = deque()
                    task = pool.submit(produce, *item, blocks)
                    task.add_done_callback(finished)
                    pending.append((blocks, task))
                if not pending:
                    break
                blocks, task = pending[0]
                with ready:
                    ready.wait_for(lambda: failure or blocks or task.done())
                    if failure:
                        raise failure
                    if not blocks:
                        task.result()
                        pending.popleft()
                        current += 1
                        ready.notify_all()
                        continue
                    rows, size = blocks.popleft()
                    buffered -= size
                    ready.notify_all()
                yield from rows
        finally:
            with ready:
                stopped = True
                ready.notify_all()
                for proc in running:
                    proc.terminate()
