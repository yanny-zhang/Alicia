<h1 align="center">
  <img src="assets/logo.png" alt="Alicia" width="220">
</h1>

Alicia calls single-nucleotide polymorphisms (SNPs) and short insertions and deletions (INDELs) from ONT and PacBio long-read RNA sequencing alignments.

**[Installation](#installation) · [Models](#models) · [Quick start](#quick-start) · [Calling variants](#calling-variants)**

Start with a coordinate-sorted, indexed BAM for one sample and a matching indexed reference FASTA.

Alicia-B uses a pileup of all reads. Alicia-P adds two haplotype-specific pileups. By default, Alicia-P uses HapCUT2 to phase heterozygous SNPs called by Alicia-B and WhatsHap to assign haplotype tags to reads. Alternatively, Alicia-P can use existing HP and PS tags in the input BAM.

| Calling mode | `alicia call` options | Required models |
| --- | --- | --- |
| **Alicia-B** without phasing (default) | `--mode b` | Alicia-B |
| **Alicia-P** with [automatic phasing](#automatic-phasing-and-bam-output) | `--mode p` | Alicia-B and Alicia-P |
| **Alicia-P** with [existing HP and PS tags](#using-an-already-haplotagged-bam) | `--mode p --haplotagged` | Alicia-P |

All three calling modes write a single-sample VCF with **unphased genotypes** (for example, `0/1`). Automatic phasing also saves a haplotagged BAM and its index by default.

## Installation

Choose [Conda](#conda), [Docker](#docker) or [GitHub Codespaces](#github-codespaces). All three include [HapCUT2](https://github.com/vibansal/HapCUT2) and [WhatsHap](https://whatshap.readthedocs.io/) for automatic phasing. Download the [pretrained models](#models) separately using `alicia download`.

For Conda or Docker installation, clone the repository if you have not already done so.

```bash
git clone https://github.com/yanny-zhang/Alicia.git
```

### Conda

On Linux, create and activate the [environment](environment.yml).

```bash
cd Alicia
conda env create -f environment.yml
conda activate alicia
alicia --version
```

Installation compiles the C feature generator and installs it with Alicia in the Conda environment.

### Docker

The Linux x86-64 image supports both CPU and NVIDIA GPU inference. Build the image using the following commands.

```bash
cd Alicia
docker build -t alicia:1.0 .
docker run --rm alicia:1.0 --version
```

Open a shell in the container to run the [quick start](#quick-start). Downloaded models and output files remain on the host after you exit the container.

```bash
mkdir -p "$HOME/.cache/alicia"
docker run --rm -it --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" -v "$HOME/.cache/alicia:/tmp/.cache/alicia" \
  --entrypoint bash alicia:1.0
```

Alicia uses the CPU by default. We recommend using an NVIDIA GPU for large datasets. GPU inference requires a compatible NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on the host. Add `--gpus all` after `docker run` above and `--device cuda` to `alicia call` inside the container. The image includes PyTorch with CUDA 12.8.

### GitHub Codespaces

The [development container](.devcontainer/devcontainer.json) installs Alicia in editable mode with CPU-only PyTorch.

On the GitHub repository page, open **Code → Codespaces** and create a codespace on `main`. Once setup finishes, run `alicia --version` in the terminal and follow the [quick start](#quick-start).

## Models

Each sequencing configuration has two pretrained models, Alicia-B and Alicia-P. Choose the `--platform` value that matches your sequencing data and use it for both `alicia download` and `alicia call`.

| Sequencing configuration | `--platform` |
| --- | --- |
| ONT direct RNA (RNA004) | `ont_drna004` |
| ONT cDNA, R9 | `ont_cdna_r9` |
| ONT cDNA, R10 | `ont_cdna_r10` |
| PacBio Iso-Seq | `pacbio_iso_seq` |
| PacBio MAS-Seq | `pacbio_mas_seq` |

For example, download both models for ONT direct RNA (RNA004) using the following command.

```bash
alicia download --platform ont_drna004
```

These two models support all three calling modes.

To download all ten models (about 127 MiB), run `alicia download` without any options.

### Using local weights

To run offline, place the matching files in the default directory or pass `--models DIR` to `alicia call`. To download weights to a custom directory, pass the same `--models DIR` to `alicia download`.

| Installation | Default model directory |
| --- | --- |
| Conda or non-editable pip install | `~/.cache/alicia/models/` |
| Docker shell shown above | `/tmp/.cache/alicia/models/` in the container, mapped to `~/.cache/alicia/models/` on the host |
| Codespaces (editable install) | `models/` in the repository |

## Quick start

Run the following commands from the repository root or from `/work` in the Docker shell. Make sure `demo/` does not already exist.

This example runs Alicia-P with automatic phasing on 32 synthetic reads. Alicia analyzes only human autosomes by default. Use `--contigs demo_contig` to analyze the synthetic reference sequence in this example.

`alicia download` reuses matching [local weights](#using-local-weights) in the default directory.

```bash
alicia download --platform ont_drna004
python examples/make_demo.py demo
alicia call --mode p --platform ont_drna004 --sample DEMO --contigs demo_contig \
  --bam demo/reads.bam --ref demo/ref.fa --output demo/calls.vcf
bcftools view -H demo/calls.vcf
```

Expect six heterozygous `PASS` SNPs in `demo/calls.vcf` at positions 405, 606, 821, 1106, 1274 and 1422 on `demo_contig`. The example checks the installation and is too small to measure accuracy.

The same run creates `demo/calls.haplotagged.bam` and its `.bai` index. You can [reuse the tags](#using-an-already-haplotagged-bam) in a second call.

## Calling variants

Use the same genome assembly for the BAM and reference FASTA. The names and lengths of the selected contigs must match in both files. If needed, index the reference with `samtools faidx` and the coordinate-sorted BAM with `samtools index`.

### Using your own data

This example runs Alicia-P with automatic phasing on a 30 kb region of chromosome 20 using ONT direct RNA (RNA004) reads aligned to GRCh38. Replace `sample.bam` and `GRCh38.fa` with the paths to your own files.

```bash
alicia call --mode p --platform ont_drna004 \
  --bam sample.bam --ref GRCh38.fa --sample SAMPLE \
  --region chr20:270001-300000 --output sample.chr20.vcf
```

This produces `sample.chr20.vcf`, `sample.chr20.log`, `sample.chr20.haplotagged.bam` and `sample.chr20.haplotagged.bam.bai`.

To view only `PASS` calls, run the following command.

```bash
bcftools view -f PASS sample.chr20.vcf
```

### Selecting regions

By default, Alicia analyzes only human autosomes present in the BAM (`chr1`–`chr22` or `1`–`22`).

Use one of the following mutually exclusive options to replace the default selection. Alicia uses diploid genotypes even on explicitly selected sex chromosomes.

| Option | Example | Selection |
| --- | --- | --- |
| `--contigs` | `--contigs chr20 chrX` | One or more whole contigs |
| `--region` | `--region chr20:270001-300000 chr20:310001-310001` | One or more intervals, 1-based with both endpoints included |
| `--bed` | `--bed targets.bed` | BED or BED.gz, 0-based with the end excluded |

The following BED file selects the same positions as the `--region` example in the table. Alicia uses the first three columns. To include a whole contig in a BED file, use 0 as the start and its full length as the end.

```text
chr20   270000   300000
chr20   310000   310001
```

Alicia merges overlapping and adjacent intervals per contig and processes them in BAM header order, then by position. Only candidate sites whose VCF position falls inside the selected intervals are evaluated. Alicia exits with an error if any interval is empty, reversed or out of bounds.

### VCF output and filters

Alicia writes variant calls to the path specified by `--output`. The filename must end in `.vcf`. Alicia refuses to overwrite an existing output VCF, BAM or index.

Set the sample name with `--sample` (default `SAMPLE`). The name must be nonempty and contain no whitespace.

Candidate generation requires a minimum depth of 4 and a minimum mapping quality of 5. Alicia reports insertions up to 15 bases and deletions up to 16 bases.

Alicia marks calls with `QUAL` below 2 as `LowQual` and all other calls as `PASS`.

### Automatic phasing and BAM output

With `--mode p`, Alicia first runs Alicia-B and selects biallelic heterozygous SNPs marked `PASS`. HapCUT2 phases these markers across all selected intervals on each contig. WhatsHap then assigns haplotype tags to reads for Alicia-P.

Automatic phasing uses only markers within the selected regions, so variant calls may differ from those obtained by analyzing the entire chromosome.

If no reads can be assigned to a haplotype on a contig, Alicia-P continues calling variants using the pileup of all reads.

By default, Alicia saves the haplotagged BAM and its index in the same directory as the VCF. The BAM contains full alignments overlapping the selected intervals or their 32-base flanks, including reads without HP and PS tags.

Two options apply only to automatic phasing.

- `--no-bam-output` writes only the VCF without saving the haplotagged BAM or its index.
- `--tmp-dir DIR` specifies an existing directory for temporary phasing files. The default is the VCF directory. Alicia automatically removes temporary files when the run finishes.

When saving a BAM for multiple contigs, allow space in the temporary directory for the individual BAMs and in the VCF directory for the merged BAM.

### Using an already haplotagged BAM

Use `--mode p --haplotagged` to skip Alicia-B, HapCUT2 and WhatsHap. This example reuses the BAM from the [quick start](#quick-start).

```bash
alicia call --mode p --haplotagged --platform ont_drna004 --sample DEMO \
  --contigs demo_contig --bam demo/calls.haplotagged.bam \
  --ref demo/ref.fa --output demo/reused.vcf
```

Alicia requires at least one primary alignment that overlaps a selected region, has a mapping quality of at least 5 and carries both a haplotype tag (`HP`, integer 1 or 2) and a phase set tag (`PS`, positive integer). If no such alignment is found, Alicia exits without creating a VCF. Otherwise, Alicia-P uses the existing tags and writes only the VCF.

### CPU and GPU settings

Inference uses FP32. The default device is `--device cpu`. Use `--device cuda` with a CUDA-enabled PyTorch installation.

| Option | CPU default | CUDA default | Controls |
| --- | --- | --- | --- |
| `--batch-size` | 512 | 512 | Candidate sites per inference batch |
| `--workers` | 4 | 4 | Maximum number of concurrent pileup processes |
| `--inference-workers` | 1 | 2 | Inference processes on the same device |
| `--threads` | 4 | 1 | PyTorch CPU threads per inference process |

Each inference process loads its own models. Use `--inference-workers 1` to reduce GPU memory use. Setting `--workers 1` disables splitting and changes the default number of inference processes to 1 on CUDA.

Alicia splits long targets into roughly 5 Mb blocks, moving boundaries to gaps between alignments. Both passes of automatic phasing use the same blocks. If multiple inference processes have at least one pileup worker each, they take new blocks as they finish. Alicia writes results in genomic order.

For a complete list of variant calling options, run `alicia call --help`.

## Acknowledgements

We are grateful to the developers of [Clair3-RNA](https://github.com/HKU-BAL/Clair3-RNA), [DeepVariant](https://github.com/google/deepvariant/blob/r1.10/docs/deepvariant-masseq-case-study.md), [longcallR](https://github.com/huangnengCSU/longcallR) and [NanoTS](https://github.com/Xinglab/NanoTS). Their work was a constant source of inspiration throughout the development of Alicia.

We thank Zheng et al. (2025) for making [Clair3-RNA](https://github.com/HKU-BAL/Clair3-RNA) available. Alicia follows Clair3-RNA's GT21 and zygosity output conventions and adapts its VCF postprocessing code.

## License

Alicia’s source code is distributed under the [BSD 3-Clause License](LICENSE). Code adapted from Clair3-RNA retains its [original copyright notices and BSD 3-Clause License](licenses/BSD-3-Clause-Clair3-RNA.txt).
