"""Normalize target intervals to sorted, disjoint, zero-based half-open ranges."""

import gzip
import re
from collections import defaultdict


def read_bed(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as bed:
        for number, line in enumerate(bed, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#") or fields[0] in ("track", "browser"):
                continue
            if len(fields) < 3 or not fields[1].isdecimal() or not fields[2].isdecimal():
                raise ValueError(f"{path}:{number}: expected BED columns CHROM START END")
            yield fields[0], int(fields[1]), int(fields[2]), f"{path}:{number}"


def read_regions(regions):
    for region in regions:
        match = re.fullmatch(r"(.+):([0-9]+)-([0-9]+)", region)
        if not match:
            raise ValueError(f"Invalid --region {region!r}. Expected CONTIG:START-END.")
        chrom, start, end = match.groups()
        yield chrom, int(start) - 1, int(end), region


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def select_regions(args, bam, ref):
    """Return full contig lengths in BAM order and intervals for partial contigs."""
    lengths = dict(zip(bam.references, bam.lengths))
    intervals = defaultdict(list)
    if args.bed is not None or args.region is not None:
        rows = read_bed(args.bed) if args.bed is not None else read_regions(args.region)
        for chrom, start, end, source in rows:
            if chrom not in lengths:
                raise ValueError(f"{source}: contig {chrom!r} not found in BAM")
            if not 0 <= start < end <= lengths[chrom]:
                raise ValueError(f"{source}: invalid interval for {chrom} (length {lengths[chrom]})")
            intervals[chrom].append((start, end))
        if not intervals:
            raise ValueError(f"No intervals in BED file: {args.bed}")
        requested = set(intervals)
    elif args.contigs is not None:
        requested = set(args.contigs)
        missing = requested.difference(lengths)
        if missing:
            raise ValueError(f"Contigs not found in BAM: {', '.join(sorted(missing))}")
    else:
        autosomes = {str(i) for i in range(1, 23)}
        requested = {c for c in lengths if c.removeprefix("chr") in autosomes}
        if not requested:
            raise ValueError("No human autosomes found in BAM. Specify names with --contigs.")

    contigs = {c: length for c, length in lengths.items() if c in requested}
    partial = {}
    for chrom, length in contigs.items():
        if ref.get_reference_length(chrom) != length:
            raise ValueError(f"BAM and FASTA lengths differ for {chrom}")
        if chrom in intervals:
            merged = merge_intervals(intervals[chrom])
            if merged != [(0, length)]:
                partial[chrom] = merged
    return contigs, partial
