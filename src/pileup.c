/* Alicia pileup features for all reads and haplotype groups. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <ctype.h>
#include <math.h>

#include <htslib/sam.h>
#include <htslib/faidx.h>
#include <htslib/hts.h>

#define MIN_MQ       5
#define MAX_DEPTH    8000
#define MIN_COVERAGE 4
#define SNP_MIN_AF   0.08
#define INDEL_MIN_AF 0.10
#define FLANK        32
#define WINDOW       (2 * FLANK + 1)
#define HP_MAX       15
#define EXCL_FLAGS   0x90C
#define GROUPS       3  /* All reads, HP1 and HP2. */
#define NO_HAPLOTAGS 3  /* No matching read on any selected contig. */

enum {
    CH_A_FWD = 0, CH_C_FWD, CH_G_FWD, CH_T_FWD,
    CH_I_FWD, CH_D_FWD,
    CH_DELCONT_FWD,
    CH_A_REV, CH_C_REV, CH_G_REV, CH_T_REV,
    CH_I_REV, CH_D_REV,
    CH_DELCONT_REV,
    CH_MQ_FWD, CH_MQ_REV,
    CH_BQ_FWD, CH_BQ_REV,
    CH_HP, NUM_CHANNELS
};

static const int SEQ4_TO_ACGT[16] = {
    -1, 0, 1, -1, 2, -1, -1, -1, 3, -1, -1, -1, -1, -1, -1, -1
};

static const char ACGT_CHAR[4] = {'A', 'C', 'G', 'T'};

static int ref_base_to_idx(char c)
{
    switch (c) {
    case 'A': case 'a': return 0;
    case 'C': case 'c': return 1;
    case 'G': case 'g': return 2;
    case 'T': case 't': return 3;
    default:             return 0;
    }
}

static int py_round(double x)
{
    double r = round(x);
    if (fabs(x - r) == 0.0) return (int)r;
    double frac = x - floor(x);
    if (fabs(frac - 0.5) < 1e-9) {
        double down = floor(x);
        double up   = down + 1.0;
        return ((int)down % 2 == 0) ? (int)down : (int)up;
    }
    return (int)r;
}

#define MAX_ALLELE_LEN 256
#define MAX_ALT_ENTRIES 128
#define MAX_ALT_KEY_LEN (MAX_ALLELE_LEN + 4)

typedef struct {
    char key[MAX_ALT_KEY_LEN];
    int  count;
} alt_entry_t;

typedef struct {
    alt_entry_t entries[MAX_ALT_ENTRIES];
    int n;
} alt_dict_t;

static void alt_dict_add(alt_dict_t *ad, const char *key, int count)
{
    for (int i = 0; i < ad->n; i++) {
        if (strcmp(ad->entries[i].key, key) == 0) {
            ad->entries[i].count += count;
            return;
        }
    }
    if (ad->n >= MAX_ALT_ENTRIES) return;
    alt_entry_t *e = &ad->entries[ad->n++];
    snprintf(e->key, sizeof(e->key), "%s", key);
    e->count = count;
}

typedef struct {
    int features[GROUPS][NUM_CHANNELS];
    alt_dict_t alleles;
    int depth;
    int candidate;
} site_t;

typedef struct {
    int count[2], mq[2], bq[2];
} quality_t;

typedef struct {
    htsFile *fp;
    hts_itr_t *iter;
} input_t;

static int haplotype(const bam1_t *b)
{
    const uint8_t *hp = bam_aux_get(b, "HP");
    if (!hp || !strchr("cCsSiI", *hp)) return 0;
    int64_t group = bam_aux2i(hp);
    if (group != 1 && group != 2) return 0;
    const uint8_t *ps = bam_aux_get(b, "PS");
    if (!ps || !strchr("cCsSiI", *ps) || bam_aux2i(ps) <= 0) return 0;
    return (int)group;
}

static int read_bam(void *data, bam1_t *b)
{
    input_t *input = data;
    int ret;
    while ((ret = sam_itr_next(input->fp, input->iter, b)) >= 0) {
        if (!(b->core.flag & EXCL_FLAGS) && b->core.qual >= MIN_MQ) break;
    }
    return ret;
}

/* BAM indexes include skipped introns in the span of a spliced alignment.
   As in collect_site(), a CIGAR N alone contributes no pileup data. */
static int overlaps_pileup(const bam1_t *read, hts_pos_t start, hts_pos_t end)
{
    hts_pos_t pos = read->core.pos;
    const uint32_t *cigar = bam_get_cigar(read);
    for (uint32_t i = 0; i < read->core.n_cigar && pos < end; i++) {
        int op = bam_cigar_op(cigar[i]);
        if (!(bam_cigar_type(op) & 2)) continue;  /* Does not consume reference. */
        pos += bam_cigar_oplen(cigar[i]);
        if (op != BAM_CREF_SKIP && pos > start) return 1;
    }
    return 0;
}

static int check_haplotags(input_t *input, hts_pos_t start, hts_pos_t end)
{
    bam1_t *read = bam_init1();
    if (!read) return EXIT_FAILURE;
    int ret;
    while ((ret = read_bam(input, read)) >= 0) {
        if (haplotype(read) && overlaps_pileup(read, start, end)) break;
    }
    bam_destroy1(read);
    if (ret < -1) {
        fprintf(stderr, "Error: cannot read BAM during tag check\n");
        return EXIT_FAILURE;
    }
    return ret >= 0 ? EXIT_SUCCESS : NO_HAPLOTAGS;
}

static int homopolymer_length(hts_pos_t roff, const char *ref_seq, hts_pos_t ref_len)
{
    char base = toupper((unsigned char)ref_seq[roff]);
    if (base != 'A' && base != 'C' && base != 'G' && base != 'T') return 0;

    int left = 0;
    for (hts_pos_t i = roff - 1; i >= 0 && left < HP_MAX; i--) {
        if (toupper((unsigned char)ref_seq[i]) == base) left++;
        else break;
    }

    int right = 0;
    for (hts_pos_t i = roff + 1; i < ref_len && right < HP_MAX; i++) {
        if (toupper((unsigned char)ref_seq[i]) == base) right++;
        else break;
    }
    int hp = left + right;
    return hp > HP_MAX ? HP_MAX : hp;
}

/* Equal counts favor the first event in A,C,G,T,insertion,deletion order. */
static int passes_threshold(const int counts[6], int ref, int depth)
{
    if (depth < MIN_COVERAGE) return 0;
    int top = -1;
    for (int j = 0; j < 6; j++) {
        if (counts[j] == 0) continue;
        if (top < 0 || counts[j] > counts[top]) top = j;
        if (j == ref) continue;
        double cutoff = j < 4 ? SNP_MIN_AF : INDEL_MIN_AF;
        if ((double)counts[j] / depth >= cutoff) return 1;
    }
    return top >= 0 && top != ref;
}

static void add_indel(alt_dict_t *alleles, const bam_pileup1_t *p,
                      const char *ref, hts_pos_t pos, hts_pos_t len, char base)
{
    char key[MAX_ALT_KEY_LEN];
    if (p->indel > 0) {
        int n = p->indel;
        if (n >= MAX_ALLELE_LEN) n = MAX_ALLELE_LEN - 1;
        if (n > p->b->core.l_qseq - p->qpos - 1) return;
        const uint8_t *seq = bam_get_seq(p->b);
        key[0] = 'I';
        key[1] = base;
        for (int k = 0; k < n; k++)
            key[k + 2] = seq_nt16_str[bam_seqi(seq, p->qpos + 1 + k)];
        key[n + 2] = '\0';
    } else {
        int n = -p->indel;
        if (n >= MAX_ALLELE_LEN) n = MAX_ALLELE_LEN - 1;
        key[0] = 'D';
        for (int k = 1; k <= n; k++)
            key[k] = pos + k < len ? toupper((unsigned char)ref[pos + k]) : 'N';
        key[n + 1] = '\0';
    }
    alt_dict_add(alleles, key, 1);
}

static void collect_site(site_t *site, const bam_pileup1_t *plp, int n,
                         const char *ref, hts_pos_t pos, hts_pos_t len, int groups)
{
    char base = toupper((unsigned char)ref[pos]);
    int ref_idx = ref_base_to_idx(base);
    quality_t qualities[GROUPS] = {0};
    int counts[6] = {0};
    int depth = 0, alt_count = 0, continuations = 0;
    memset(site->features, 0, sizeof(site->features));
    site->alleles.n = 0;

    for (int i = 0; i < n; i++) {
        const bam_pileup1_t *p = &plp[i];
        if (p->is_refskip) continue;
        const bam1_t *b = p->b;
        int strand = bam_is_rev(b) ? 1 : 0;
        int hp = groups > 1 ? haplotype(b) : 0;
        int has_base = p->qpos >= 0 && p->qpos < b->core.l_qseq;
        int bq = has_base ? bam_get_qual(b)[p->qpos] : 0;
        int idx = -1;
        if (!p->is_del && has_base)
            idx = SEQ4_TO_ACGT[bam_seqi(bam_get_seq(b), p->qpos)];

        /* Untagged reads contribute only to the all-read group. */
        for (int j = 0; j < (hp ? 2 : 1); j++) {
            int group = j ? hp : 0;
            int *x = site->features[group];
            quality_t *q = &qualities[group];
            q->mq[strand] += b->core.qual;
            q->bq[strand] += bq;
            q->count[strand]++;
            if (p->is_del) {
                x[strand ? CH_DELCONT_REV : CH_DELCONT_FWD]++;
            } else if (idx >= 0) {
                x[(strand ? CH_A_REV : CH_A_FWD) + idx]++;
                if (p->indel > 0) x[strand ? CH_I_REV : CH_I_FWD]++;
                if (p->indel < 0) x[strand ? CH_D_REV : CH_D_FWD]++;
            }
        }

        if (p->is_del) {
            depth++;
            continuations++;
            continue;
        }
        if (idx < 0) continue;
        depth++;
        counts[idx]++;
        if (idx != ref_idx) {
            char key[] = {'X', ACGT_CHAR[idx], '\0'};
            alt_dict_add(&site->alleles, key, 1);
            alt_count++;
        }
        if (p->indel) {
            counts[p->indel > 0 ? 4 : 5]++;
            add_indel(&site->alleles, p, ref, pos, len, ACGT_CHAR[ref_idx]);
        }
    }

    int hp_len = homopolymer_length(pos, ref, len);
    for (int g = 0; g < groups; g++) {
        int *x = site->features[g];
        const quality_t *q = &qualities[g];
        for (int s = 0; s < 2; s++) {
            if (!q->count[s]) continue;
            x[CH_MQ_FWD + s] = py_round((double)q->mq[s] / q->count[s]);
            x[CH_BQ_FWD + s] = py_round((double)q->bq[s] / q->count[s]);
        }
        x[CH_HP] = hp_len;
        x[CH_A_FWD + ref_idx] *= -1;
        x[CH_A_REV + ref_idx] *= -1;
    }
    site->depth = depth;
    site->candidate = base == ACGT_CHAR[ref_idx] && passes_threshold(counts, ref_idx, depth);
    int ref_count = depth - continuations - counts[4] - counts[5] - alt_count;
    if (site->candidate && ref_count > 0) {
        char key[] = {'R', base, '\0'};
        alt_dict_add(&site->alleles, key, ref_count);
    }
}

static void output_group(const site_t *window, int start, int group)
{
    fputc('\t', stdout);
    for (int i = 0; i < WINDOW; i++) {
        const int *x = window[(start + i) % WINDOW].features[group];
        for (int j = 0; j < NUM_CHANNELS; j++) {
            if (i || j) fputc(' ', stdout);
            printf("%d", x[j]);
        }
    }
}

static void output_candidate(const char *chrom, const char *ref, hts_pos_t pos,
                             hts_pos_t ref_start, const site_t *window, int start, int groups)
{
    const site_t *center = &window[(start + FLANK) % WINDOW];
    if (!center->candidate) return;
    printf("%s\t%"PRIhts_pos"\t", chrom, pos + 1);
    for (int i = -FLANK; i <= FLANK; i++)
        fputc(toupper((unsigned char)ref[pos - ref_start + i]), stdout);
    output_group(window, start, 0);
    printf("\t%d-", center->depth);
    for (int i = 0; i < center->alleles.n; i++) {
        const alt_entry_t *e = &center->alleles.entries[i];
        if (i) fputc(' ', stdout);
        printf("%s %d", e->key, e->count);
    }
    for (int g = 1; g < groups; g++) output_group(window, start, g);
    fputc('\n', stdout);
}

static int pileup_range(input_t *input, faidx_t *fai, const char *chrom, hts_pos_t length,
                        hts_pos_t left, hts_pos_t right, int groups, site_t *window)
{
    /* Homopolymer runs and deletion alleles may extend beyond the pileup window. */
    hts_pos_t ref_start = left > HP_MAX ? left - HP_MAX : 0;
    hts_pos_t ref_end = right + MAX_ALLELE_LEN < length ? right + MAX_ALLELE_LEN : length;
    hts_pos_t ref_len;
    char *ref = faidx_fetch_seq64(fai, chrom, ref_start, ref_end - 1, &ref_len);
    if (!ref || ref_len != ref_end - ref_start) {
        fprintf(stderr, "Error: reference missing or too short for '%s'\n", chrom);
        free(ref);
        return EXIT_FAILURE;
    }
    bam_plp_t plp_iter = bam_plp_init(read_bam, input);
    if (!plp_iter) {
        fprintf(stderr, "Error: cannot initialize pileup\n");
        free(ref);
        return EXIT_FAILURE;
    }
    bam_plp_set_maxcnt(plp_iter, MAX_DEPTH);

    /* Keep only complete windows. The first and last possible centers are the
       requested endpoints because left and right include exactly FLANK bases. */
    int next = 0, filled = 0, plp_tid, n_plp = 0;
    hts_pos_t pos, last = -1;
    const bam_pileup1_t *plp;
    while ((plp = bam_plp64_auto(plp_iter, &plp_tid, &pos, &n_plp))) {
        if (pos < left) continue;
        if (pos >= right) break;
        if (pos != last + 1) filled = 0;
        last = pos;
        collect_site(&window[next], plp, n_plp, ref, pos - ref_start, ref_len, groups);
        next = (next + 1) % WINDOW;
        if (filled < WINDOW) filled++;
        if (filled == WINDOW)
            output_candidate(chrom, ref, pos - FLANK, ref_start, window, next, groups);
    }
    bam_plp_destroy(plp_iter);
    free(ref);
    if (n_plp < 0 || ferror(stdout)) {
        fprintf(stderr, "Error: pileup failed for '%s'\n", chrom);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    int check_only = argc >= 4 && !strcmp(argv[1], "--check-haplotags");
    int required = check_only ? 4 : 5;
    if ((argc != required && argc != required + 1) ||
        (!check_only && strcmp(argv[4], "b") && strcmp(argv[4], "p"))) {
        fprintf(stderr, "Run alicia call --help for usage.\n");
        return EXIT_FAILURE;
    }
    const char *bam = check_only ? argv[2] : argv[1], *chrom = argv[3];
    int status = EXIT_FAILURE;
    FILE *ranges = NULL;
    site_t *window = NULL;
    htsFile *bam_fp = hts_open(bam, "r");
    sam_hdr_t *hdr = NULL;
    hts_idx_t *idx = NULL;
    faidx_t *fai = NULL;
    if (!bam_fp) {
        fprintf(stderr, "Error: cannot open BAM file '%s'\n", bam);
        goto cleanup;
    }
    hdr = sam_hdr_read(bam_fp);
    if (!hdr) { fprintf(stderr, "Error: cannot read BAM header\n"); goto cleanup; }
    idx = sam_index_load(bam_fp, bam);
    if (!idx) {
        fprintf(stderr, "Error: cannot load BAM index for '%s'\n", bam);
        goto cleanup;
    }
    int tid = sam_hdr_name2tid(hdr, chrom);
    if (tid < 0) {
        fprintf(stderr, "Error: contig '%s' not found in BAM header\n", chrom);
        goto cleanup;
    }
    if (!check_only) {
        fai = fai_load(argv[2]);
        if (!fai || !faidx_has_seq(fai, chrom)) {
            fprintf(stderr, "Error: cannot find '%s' in FASTA index\n", chrom);
            goto cleanup;
        }
        window = calloc(WINDOW, sizeof(*window));
        if (!window) goto cleanup;
    }

    /* Python supplies sorted, merged [start,end) pairs for a partial contig.
       Whole contigs need no range file. Tag checks exclude the flanks. */
    if (argc > required) {
        ranges = fopen(argv[required], "r");
        if (!ranges) { perror(argv[required]); goto cleanup; }
    }
    hts_pos_t length = sam_hdr_tid2len(hdr, tid);
    hts_pos_t start = 0, end = length;
    int flank = check_only ? 0 : FLANK;
    do {
        if (ranges) {
            int n = fscanf(ranges, "%"SCNd64" %"SCNd64, &start, &end);
            if (n == EOF && feof(ranges)) break;
            if (n != 2 || start < 0 || start >= end || end > length) {
                fprintf(stderr, "Error: invalid range for '%s'\n", chrom);
                status = EXIT_FAILURE;
                break;
            }
        }
        hts_pos_t left = start > flank ? start - flank : 0;
        hts_pos_t right = end + flank < length ? end + flank : length;
        input_t input = {bam_fp, sam_itr_queryi(idx, tid, left, right)};
        if (!input.iter) {
            fprintf(stderr, "Error: cannot query '%s'\n", chrom);
            status = EXIT_FAILURE;
            break;
        }
        if (check_only)
            status = check_haplotags(&input, start, end);
        else
            status = pileup_range(&input, fai, chrom, length, left, right,
                                  argv[4][0] == 'p' ? GROUPS : 1, window);
        hts_itr_destroy(input.iter);
        if (status != (check_only ? NO_HAPLOTAGS : EXIT_SUCCESS)) break;
    } while (ranges);
    if (fflush(stdout)) status = EXIT_FAILURE;

cleanup:
    if (ranges) fclose(ranges);
    free(window);
    if (fai) fai_destroy(fai);
    if (idx) hts_idx_destroy(idx);
    if (hdr) sam_hdr_destroy(hdr);
    if (bam_fp) hts_close(bam_fp);
    return status;
}
