"""Build prediction-only phase markers from Alicia-B calls."""

import shutil
import subprocess
import sys

import pysam


def run(*cmd):
    subprocess.run(cmd, check=True)


def subset_bam(bam, chrom, length, intervals, work):
    """Retain each alignment once, including context for the 65-position P input."""
    flank = 32
    bed = work / "context.bed"
    subset = work / "context.bam"
    with bed.open("w") as out:
        for start, end in intervals:
            print(chrom, max(0, start - flank), min(length, end + flank), sep="\t", file=out)
    run("samtools", "view", "-M", "-L", bed, "-b", "-o", subset, bam)
    run("samtools", "index", subset)
    return subset


def save_haplotagged_bam(parts, output):
    """Keep a single contig as-is or concatenate disjoint contigs in BAM header order."""
    if len(parts) == 1:
        shutil.move(parts[0], output)
        shutil.move(parts[0].with_suffix(".bam.bai"), output.with_suffix(".bam.bai"))
    else:
        run("samtools", "cat", "-o", output, *parts)
        run("samtools", "index", output)


def haplotag(bam, reference, vcf, chrom, length, sample, platform, work):
    region = f"{chrom}:1-{length}"
    markers = work / "markers.vcf"
    fragments = work / "fragments"
    phase = work / "phase"
    phased = work / "phase.phased.VCF"
    tagged = work / "tagged.bam"

    run(
        "bcftools",
        "view",
        "-t",
        chrom,
        "-f",
        "PASS",
        "-m2",
        "-M2",
        "-v",
        "snps",
        "-g",
        "het",
        "-Ov",
        "-o",
        markers,
        vcf,
    )
    with pysam.VariantFile(str(markers)) as records:
        has_markers = next(records, None) is not None and next(records, None) is not None
    if has_markers:
        flag = "--ont" if platform.startswith("ont_") else "--pacbio"
        run(
            "extractHAIRS",
            "--bam",
            bam,
            "--VCF",
            markers,
            "--ref",
            reference,
            flag,
            "1",
            "--region",
            region,
            "--out",
            fragments,
        )
    if not has_markers or not fragments.stat().st_size:
        print(f"{chrom}: no linked markers. Using empty haplotype groups.", file=sys.stderr)
        run("samtools", "view", "-b", "-x", "HP", "-x", "PS", "-o", tagged, bam, chrom)
    else:
        run(
            "HAPCUT2",
            "--fragments",
            fragments,
            "--VCF",
            markers,
            "--output",
            phase,
            "--outvcf",
            "1",
        )
        compressed = str(phased) + ".gz"
        pysam.tabix_compress(str(phased), compressed)
        pysam.tabix_index(compressed, preset="vcf")
        run(
            "whatshap",
            "haplotag",
            "--reference",
            reference,
            "--ignore-read-groups",
            "--sample",
            sample,
            "--regions",
            region,
            "-o",
            tagged,
            compressed,
            bam,
        )
    run("samtools", "index", tagged)
    return tagged
