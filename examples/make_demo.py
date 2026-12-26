"""Generate a synthetic contig, BAM and truth VCF for a local smoke test."""

import argparse
import random
from pathlib import Path

import pysam

CONTIG = "demo_contig"


def make_demo(out):
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(42)
    seq = "".join(rng.choices("ACGT", k=2200))
    reference = out / "ref.fa"
    reference.write_text(f">{CONTIG}\n{seq}\n")
    pysam.faidx(str(reference))
    variants = {
        i: "ACGT"[("ACGT".index(seq[i]) + 1) % 4] for i in [404, 605, 820, 1105, 1273, 1421]
    }
    with (out / "truth.vcf").open("w") as vcf:
        print("##fileformat=VCFv4.2", file=vcf)
        print(f"##contig=<ID={CONTIG},length={len(seq)}>", file=vcf)
        print('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">', file=vcf)
        print("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tDEMO", file=vcf)
        for i, alt in variants.items():
            print(f"{CONTIG}\t{i + 1}\t.\t{seq[i]}\t{alt}\t60\tPASS\t.\tGT\t0/1", file=vcf)
    (out / "regions.bed").write_text(f"{CONTIG}\t100\t1900\n")
    bam = out / "reads.bam"
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": CONTIG, "LN": len(seq)}]}
    with pysam.AlignmentFile(str(bam), "wb", header=header) as f:
        for n in range(32):
            read = pysam.AlignedSegment()
            read.query_name = f"read{n}"
            offset = 100 + n
            bases = list(seq[offset : offset + 1700])
            if n % 2:
                for i, alt in variants.items():
                    bases[i - offset] = alt
            read.query_sequence = "".join(bases)
            read.query_qualities = pysam.qualitystring_to_array("I" * len(bases))
            read.mapping_quality = 60
            read.reference_id = 0
            read.reference_start = offset
            read.flag = 16 if n % 4 < 2 else 0
            read.cigarstring = "1700M"
            f.write(read)
    pysam.index(str(bam))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "output", type=Path, metavar="OUTPUT_DIR", help="New directory for the demo files"
    )
    args = parser.parse_args(argv)
    try:
        make_demo(args.output.absolute())
    except FileExistsError:
        parser.exit(1, f"{parser.prog}: '{args.output}' already exists. Choose a new directory.\n")
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
