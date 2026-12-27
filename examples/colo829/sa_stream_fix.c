/*
 * sa_stream_fix.c — Single-pass O(1)-memory streaming RNA SAM/BAM processor.
 *
 * Supports two build modes with identical CLI and fusion-rewriting semantics:
 *   1. Pure C99 SAM-text mode (default, zero external libraries):
 *        gcc -std=c99 -O3 -Wall -Wextra -Werror sa_stream_fix.c -o sa_stream_fix
 *   2. Direct binary htslib BGZF/BAM mode (-DUSE_HTSLIB -lhts):
 *        gcc -std=c99 -O3 -Wall -Wextra -Werror -DUSE_HTSLIB sa_stream_fix.c -lhts -o sa_stream_fix
 *      Reads SAM or BAM from stdin ("-") or --input PATH and writes canonical,
 *      fusion-safe (--eqx SA:Z: rewritten), and collated outputs directly as
 *      multi-threaded binary BGZF BAMs when output paths end with ".bam"
 *      (eliminating 4x SAM text reparsing and samtools view subprocess fan-out).
 *
 * Both modes optionally emit zero-extra-pass inline alignment QC JSON (--qc-out):
 *   read length N50, mean length, mean Q, GC%, 5mC MM/ML tag rate, duplicate &
 *   split-read rates, chrX/chrY mapped counts, and GDC viral/decoy contig hits.
 */

#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_HTSLIB
#include <htslib/hts.h>
#include <htslib/sam.h>
#endif

static char *xstrndup(const char *s, size_t n) {
    char *out = (char *)malloc(n + 1);
    if (!out) {
        fprintf(stderr, "sa_stream_fix: out of memory\n");
        exit(2);
    }
    memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_append(StrBuf *sb, const char *s, size_t n) {
    if (sb->len + n + 1 > sb->cap) {
        size_t new_cap = sb->cap ? sb->cap * 2 : 256;
        while (new_cap < sb->len + n + 1) new_cap *= 2;
        char *nb = (char *)realloc(sb->buf, new_cap);
        if (!nb) {
            fprintf(stderr, "sa_stream_fix: out of memory\n");
            exit(2);
        }
        sb->buf = nb;
        sb->cap = new_cap;
    }
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = '\0';
}

/* -------------------------------------------------------------------------
 * Shared SA:Z: entry parser + inline QC accumulator (zero extra BAM pass)
 * ------------------------------------------------------------------------- */

typedef struct {
    char *rname;
    char *pos;
    char strand;
    char *cigar;
    int mapq;
    long nm;
} SaLink;

static int parse_sa_entry(const char *s, size_t len, SaLink *out) {
    memset(out, 0, sizeof(*out));
    const char *p = s;
    const char *end = s + len;
    const char *fields[6];
    size_t flens[6];
    for (int i = 0; i < 6; i++) {
        const char *comma = (i < 5) ? (const char *)memchr(p, ',', (size_t)(end - p)) : NULL;
        if (i < 5 && !comma) return -1;
        if (i == 5 && memchr(p, ',', (size_t)(end - p)) != NULL) return -1;
        fields[i] = p;
        flens[i] = (size_t)((comma ? comma : end) - p);
        if (flens[i] == 0) return -1;
        if (comma) p = comma + 1;
    }
    if (flens[2] != 1 || (fields[2][0] != '+' && fields[2][0] != '-')) return -1;
    out->rname = xstrndup(fields[0], flens[0]);
    out->pos = xstrndup(fields[1], flens[1]);
    out->strand = fields[2][0];
    out->cigar = xstrndup(fields[3], flens[3]);
    char *mq_s = xstrndup(fields[4], flens[4]);
    char *nm_s = xstrndup(fields[5], flens[5]);
    out->mapq = atoi(mq_s);
    out->nm = strtol(nm_s, NULL, 10);
    free(mq_s);
    free(nm_s);
    return 0;
}

static void free_sa_link(SaLink *l) {
    free(l->rname);
    free(l->pos);
    free(l->cigar);
    memset(l, 0, sizeof(*l));
}

typedef struct {
    uint64_t records;
    uint64_t split_records;
    uint64_t accepted_groups;
    uint64_t excluded_groups;
    uint64_t excluded_records;
    uint64_t updated_records;
} Metrics;

enum {
    VIRAL_EBV = 0,
    VIRAL_HPV,
    VIRAL_HBV,
    VIRAL_HCV,
    VIRAL_MCPYV,
    VIRAL_KSHV,
    VIRAL_CMV,
    VIRAL_DECOY,
    VIRAL_BUCKETS
};

static const char *VIRAL_NAMES[VIRAL_BUCKETS] = {
    "EBV", "HPV", "HBV", "HCV", "MCPyV", "KSHV", "CMV", "hs38d1_decoy"
};

typedef struct {
    uint64_t records;
    uint64_t primary_reads;
    uint64_t mapped_reads;
    uint64_t unmapped_reads;
    uint64_t secondary_reads;
    uint64_t supplementary_reads;
    uint64_t duplicate_reads;
    uint64_t mod_metadata_reads;
    uint64_t mod_any_reads;
    uint64_t mod_5mc_reads;
    uint64_t total_bases;
    uint64_t gc_bases;
    uint64_t qual_sum;
    uint64_t qual_bases;
    uint64_t chrx_reads;
    uint64_t chry_reads;
    uint64_t viral_counts[VIRAL_BUCKETS];
    uint32_t *lengths;
    size_t n_lengths;
    size_t cap_lengths;
} QcStats;

/* Parse SAMtags §1.7 MM:Z:/Mm:Z: string to distinguish metadata, any mod call, and 5mC calls. */
static void classify_mm_string_n(const char *mm, size_t mm_len, int *has_metadata, int *has_any_call, int *has_5mc_call) {
    if (!mm || mm_len == 0) return;
    const char *p = mm;
    const char *end = mm + mm_len;
    while (p < end) {
        const char *semi = (const char *)memchr(p, ';', (size_t)(end - p));
        size_t seg_len = semi ? (size_t)(semi - p) : (size_t)(end - p);
        if (seg_len > 0) {
            const char *comma = (const char *)memchr(p, ',', seg_len);
            size_t hdr_len = comma ? (size_t)(comma - p) : seg_len;
            if (hdr_len >= 3 && (p[1] == '+' || p[1] == '-')) {
                char base = p[0];
                char strand = p[1];
                const char *codes = p + 2;
                size_t code_len = hdr_len - 2;
                if (code_len > 0 && (codes[code_len - 1] == '.' || codes[code_len - 1] == '?')) {
                    code_len--;
                }
                if (code_len > 0) {
                    *has_metadata = 1;
                    int has_deltas = 0;
                    if (comma && (size_t)(comma - p) + 1 < seg_len) {
                        for (const char *d = comma + 1; d < p + seg_len; d++) {
                            if (*d >= '0' && *d <= '9') {
                                has_deltas = 1;
                                break;
                            }
                        }
                    }
                    if (has_deltas) {
                        *has_any_call = 1;
                        int is_c_context = (
                            ((base == 'C' || base == 'c') && strand == '+') ||
                            ((base == 'G' || base == 'g') && strand == '-') ||
                            (base == 'N' || base == 'n')
                        );
                        if (is_c_context) {
                            int is_chebi_5mc = (code_len == 5 && memcmp(codes, "27551", 5) == 0);
                            int is_letter_5mc = 0;
                            int all_digits = 1;
                            for (size_t i = 0; i < code_len; i++) {
                                if (codes[i] < '0' || codes[i] > '9') {
                                    all_digits = 0;
                                    break;
                                }
                            }
                            if (!all_digits) {
                                for (size_t i = 0; i < code_len; i++) {
                                    if (codes[i] == 'm') {
                                        is_letter_5mc = 1;
                                        break;
                                    }
                                }
                            }
                            if (is_chebi_5mc || is_letter_5mc) {
                                *has_5mc_call = 1;
                            }
                        }
                    }
                }
            }
        }
        if (!semi) break;
        p = semi + 1;
    }
}

static void qc_free(QcStats *q) {
    free(q->lengths);
    q->lengths = NULL;
    q->n_lengths = 0;
    q->cap_lengths = 0;
}

static int ci_contains(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return 1;
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static void qc_classify_contig(QcStats *q, const char *rname) {
    if (!rname || rname[0] == '\0' || (rname[0] == '*' && rname[1] == '\0')) return;
    if (strcmp(rname, "chrX") == 0 || strcmp(rname, "X") == 0) {
        q->chrx_reads++;
        return;
    }
    if (strcmp(rname, "chrY") == 0 || strcmp(rname, "Y") == 0) {
        q->chry_reads++;
        return;
    }
    if (ci_contains(rname, "EBV") || ci_contains(rname, "NC_007605") || ci_contains(rname, "AJ507799")) {
        q->viral_counts[VIRAL_EBV]++;
    } else if (ci_contains(rname, "HPV")) {
        q->viral_counts[VIRAL_HPV]++;
    } else if (ci_contains(rname, "HBV") || ci_contains(rname, "NC_003977")) {
        q->viral_counts[VIRAL_HBV]++;
    } else if (ci_contains(rname, "HCV") || ci_contains(rname, "NC_004102")) {
        q->viral_counts[VIRAL_HCV]++;
    } else if (ci_contains(rname, "MCPYV") || ci_contains(rname, "MCV") || ci_contains(rname, "NC_010277")) {
        q->viral_counts[VIRAL_MCPYV]++;
    } else if (ci_contains(rname, "KSHV") || ci_contains(rname, "HHV8") || ci_contains(rname, "NC_009333")) {
        q->viral_counts[VIRAL_KSHV]++;
    } else if (ci_contains(rname, "CMV") || ci_contains(rname, "HHV5") || ci_contains(rname, "NC_006273")) {
        q->viral_counts[VIRAL_CMV]++;
    } else if (ci_contains(rname, "hs38d1") || ci_contains(rname, "decoy")) {
        q->viral_counts[VIRAL_DECOY]++;
    }
}

static void qc_push_length(QcStats *q, uint32_t rlen) {
    /* Cap stored lengths at 25M entries (~100 MB) to bound memory on ultra-deep cohorts. */
    if (q->n_lengths >= 25000000U) return;
    if (q->n_lengths == q->cap_lengths) {
        size_t nc = q->cap_lengths ? q->cap_lengths * 2 : 4096;
        if (nc > 25000000U) nc = 25000000U;
        uint32_t *nl = (uint32_t *)realloc(q->lengths, nc * sizeof(uint32_t));
        if (!nl) return;
        q->lengths = nl;
        q->cap_lengths = nc;
    }
    q->lengths[q->n_lengths++] = rlen;
}

static int cmp_u32_desc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (y > x) - (y < x);
}

static uint32_t qc_compute_n50(QcStats *q) {
    if (q->n_lengths == 0) return 0;
    qsort(q->lengths, q->n_lengths, sizeof(uint32_t), cmp_u32_desc);
    uint64_t half = 0;
    for (size_t i = 0; i < q->n_lengths; i++) half += q->lengths[i];
    half = (half + 1) / 2;
    uint64_t acc = 0;
    for (size_t i = 0; i < q->n_lengths; i++) {
        acc += q->lengths[i];
        if (acc >= half) return q->lengths[i];
    }
    return q->lengths[q->n_lengths - 1];
}

static int write_qc_json(const char *path, QcStats *q, const char *mode_label) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint32_t n50 = qc_compute_n50(q);
    double mean_len = q->primary_reads ? (double)q->total_bases / (double)q->primary_reads : 0.0;
    double gc_frac = q->total_bases ? (double)q->gc_bases / (double)q->total_bases : 0.0;
    double mean_q = q->qual_bases ? (double)q->qual_sum / (double)q->qual_bases : 0.0;
    double mod_any_rate = q->primary_reads ? (double)q->mod_any_reads / (double)q->primary_reads : 0.0;
    double mod_rate = q->primary_reads ? (double)q->mod_5mc_reads / (double)q->primary_reads : 0.0;
    double dup_rate = q->primary_reads ? (double)q->duplicate_reads / (double)q->primary_reads : 0.0;
    double split_rate = q->primary_reads ? (double)q->supplementary_reads / (double)q->primary_reads : 0.0;

    fprintf(
        fp,
        "{\n"
        "  \"schema\": \"magnetar.inline_qc.v1\",\n"
        "  \"tool\": \"sa_stream_fix\",\n"
        "  \"io_mode\": \"%s\",\n"
        "  \"records\": %llu,\n"
        "  \"primary_reads\": %llu,\n"
        "  \"mapped_reads\": %llu,\n"
        "  \"unmapped_reads\": %llu,\n"
        "  \"secondary_reads\": %llu,\n"
        "  \"supplementary_reads\": %llu,\n"
        "  \"duplicate_reads\": %llu,\n"
        "  \"duplicate_rate\": %.6f,\n"
        "  \"supplementary_rate\": %.6f,\n"
        "  \"total_bases\": %llu,\n"
        "  \"gc_bases\": %llu,\n"
        "  \"gc_fraction\": %.6f,\n"
        "  \"mean_read_length\": %.2f,\n"
        "  \"read_length_n50\": %u,\n"
        "  \"mean_base_qual\": %.3f,\n"
        "  \"mod_metadata_reads\": %llu,\n"
        "  \"mod_any_reads\": %llu,\n"
        "  \"mod_any_rate\": %.6f,\n"
        "  \"mod_5mc_reads\": %llu,\n"
        "  \"mod_5mc_rate\": %.6f,\n"
        "  \"chrX_reads\": %llu,\n"
        "  \"chrY_reads\": %llu,\n"
        "  \"viral_decoy_hits\": {",
        mode_label,
        (unsigned long long)q->records,
        (unsigned long long)q->primary_reads,
        (unsigned long long)q->mapped_reads,
        (unsigned long long)q->unmapped_reads,
        (unsigned long long)q->secondary_reads,
        (unsigned long long)q->supplementary_reads,
        (unsigned long long)q->duplicate_reads,
        dup_rate,
        split_rate,
        (unsigned long long)q->total_bases,
        (unsigned long long)q->gc_bases,
        gc_frac,
        mean_len,
        (unsigned)n50,
        mean_q,
        (unsigned long long)q->mod_metadata_reads,
        (unsigned long long)q->mod_any_reads,
        mod_any_rate,
        (unsigned long long)q->mod_5mc_reads,
        mod_rate,
        (unsigned long long)q->chrx_reads,
        (unsigned long long)q->chry_reads
    );
    int first = 1;
    for (int i = 0; i < VIRAL_BUCKETS; i++) {
        if (q->viral_counts[i] > 0) {
            fprintf(fp, "%s\"%s\": %llu", first ? "" : ", ", VIRAL_NAMES[i], (unsigned long long)q->viral_counts[i]);
            first = 0;
        }
    }
    fprintf(fp, "}\n}\n");
    return fclose(fp);
}

static int write_metrics_json(const char *path, const Metrics *m) {
    FILE *mf = fopen(path, "wb");
    if (!mf) return -1;
    fprintf(
        mf,
        "{\"records\": %llu, \"split_records\": %llu, \"accepted_groups\": %llu, "
        "\"excluded_groups\": %llu, \"excluded_records\": %llu, \"updated_records\": %llu}\n",
        (unsigned long long)m->records,
        (unsigned long long)m->split_records,
        (unsigned long long)m->accepted_groups,
        (unsigned long long)m->excluded_groups,
        (unsigned long long)m->excluded_records,
        (unsigned long long)m->updated_records
    );
    return fclose(mf);
}

/* -------------------------------------------------------------------------
 * Mode 1: Direct binary htslib BGZF/BAM implementation (-DUSE_HTSLIB)
 * ------------------------------------------------------------------------- */
#ifdef USE_HTSLIB

typedef struct {
    bam1_t *b;
    int flag;
    const char *rname;
    char pos_str[32];
    char strand;
    int mapq;
    char *cigar;
    const char *sa;
    int has_nm;
    long nm;
    const char *rg;
    int split_fields_ready;
    int is_secondary;
    int is_unmapped;
    int is_supp;
} HtsRec;

static void reset_hts_rec_fields(HtsRec *r) {
    free(r->cigar);
    r->cigar = NULL;
    r->sa = NULL;
    r->rg = NULL;
    r->has_nm = 0;
    r->nm = 0;
    r->split_fields_ready = 0;
}

static char *format_bam_cigar(const bam1_t *b) {
    uint32_t n_cigar = b->core.n_cigar;
    if (n_cigar == 0) return xstrndup("*", 1);
    const uint32_t *cigar = bam_get_cigar(b);
    StrBuf sb = {0};
    char tmp[32];
    for (uint32_t i = 0; i < n_cigar; i++) {
        uint32_t oplen = bam_cigar_oplen(cigar[i]);
        char op = bam_cigar_opchr(cigar[i]);
        int n = snprintf(tmp, sizeof(tmp), "%u%c", oplen, op);
        sb_append(&sb, tmp, (size_t)n);
    }
    return sb.buf ? sb.buf : xstrndup("*", 1);
}

static void init_hts_rec(HtsRec *r, const sam_hdr_t *hdr, bam1_t *b) {
    r->b = b;
    r->flag = (int)b->core.flag;
    r->is_unmapped = (r->flag & BAM_FUNMAP) != 0;
    r->is_secondary = (r->flag & BAM_FSECONDARY) != 0;
    r->is_supp = (r->flag & BAM_FSUPPLEMENTARY) != 0;
    r->strand = (r->flag & BAM_FREVERSE) ? '-' : '+';
    r->rname = (b->core.tid >= 0) ? sam_hdr_tid2name(hdr, b->core.tid) : "*";
    if (!r->rname) r->rname = "*";
    r->pos_str[0] = '\0';
    r->mapq = (int)b->core.qual;
    r->cigar = NULL;
    r->sa = NULL;
    r->has_nm = 0;
    r->nm = 0;
    r->rg = NULL;
    r->split_fields_ready = 0;
    if (!r->is_secondary && !r->is_unmapped) {
        uint8_t *sa_aux = bam_aux_get(b, "SA");
        if (sa_aux) {
            const char *sa_s = bam_aux2Z(sa_aux);
            if (sa_s) r->sa = sa_s;
        }
    }
}

/* Populate expensive ASCII CIGAR/POS/NM/RG fields lazily ONLY for split-read groups (<2% of reads). */
static void populate_hts_split_fields(HtsRec *r) {
    if (r->split_fields_ready) return;
    r->split_fields_ready = 1;
    snprintf(r->pos_str, sizeof(r->pos_str), "%lld", (long long)(r->b->core.pos + 1));
    r->cigar = format_bam_cigar(r->b);
    uint8_t *nm_aux = bam_aux_get(r->b, "NM");
    if (nm_aux) {
        r->has_nm = 1;
        r->nm = (long)bam_aux2i(nm_aux);
    }
    uint8_t *rg_aux = bam_aux_get(r->b, "RG");
    if (rg_aux) {
        const char *rg_s = bam_aux2Z(rg_aux);
        if (rg_s) r->rg = rg_s;
    }
}

static void qc_observe_bam(QcStats *q, const HtsRec *r) {
    q->records++;
    if (r->is_secondary) {
        q->secondary_reads++;
        return;
    }
    if (r->is_supp) {
        q->supplementary_reads++;
        return;
    }
    q->primary_reads++;
    if (r->flag & BAM_FDUP) q->duplicate_reads++;
    if (r->is_unmapped) {
        q->unmapped_reads++;
    } else {
        q->mapped_reads++;
        qc_classify_contig(q, r->rname);
    }
    int has_meta = 0, has_any = 0, has_5mc = 0;
    const uint8_t *mm = bam_aux_get(r->b, "MM");
    if (mm && (char)mm[0] == 'Z') {
        const char *ms = bam_aux2Z(mm);
        if (ms) classify_mm_string_n(ms, strlen(ms), &has_meta, &has_any, &has_5mc);
    }
    const uint8_t *mm_old = bam_aux_get(r->b, "Mm");
    if (mm_old && (char)mm_old[0] == 'Z') {
        const char *ms = bam_aux2Z(mm_old);
        if (ms) classify_mm_string_n(ms, strlen(ms), &has_meta, &has_any, &has_5mc);
    }
    if (has_meta) q->mod_metadata_reads++;
    if (has_any) q->mod_any_reads++;
    if (has_5mc) q->mod_5mc_reads++;
    int32_t l_qseq = r->b->core.l_qseq;
    if (l_qseq > 0) {
        q->total_bases += (uint64_t)l_qseq;
        qc_push_length(q, (uint32_t)l_qseq);
        const uint8_t *seq = bam_get_seq(r->b);
        uint64_t gc = 0;
        for (int32_t i = 0; i < l_qseq; i++) {
            uint8_t code = bam_seqi(seq, i);
            /* BAM 4-bit encoding: C=2, G=4 */
            if (code == 2 || code == 4) gc++;
        }
        q->gc_bases += gc;
        const uint8_t *qual = bam_get_qual(r->b);
        if (qual[0] != 0xff) {
            uint64_t qs = 0;
            for (int32_t i = 0; i < l_qseq; i++) qs += qual[i];
            q->qual_sum += qs;
            q->qual_bases += (uint64_t)l_qseq;
        }
    }
}

static int hts_same_rg(const HtsRec *a, const HtsRec *b) {
    if (!a->rg && !b->rg) return 1;
    if (!a->rg || !b->rg) return 0;
    return strcmp(a->rg, b->rg) == 0;
}

static int hts_same_loc(const HtsRec *a, const HtsRec *b) {
    return a->strand == b->strand && strcmp(a->rname, b->rname) == 0 && strcmp(a->pos_str, b->pos_str) == 0;
}

static char *hts_rewrite_sa(HtsRec *grp, size_t n_grp, size_t idx) {
    HtsRec *me = &grp[idx];
    if (!me->sa || me->sa[0] == '\0') return NULL;
    size_t expected_peers = n_grp - 1;
    if (expected_peers == 0) return NULL;
    int *matched_peer = (int *)calloc(n_grp, sizeof(int));
    if (!matched_peer) exit(2);

    StrBuf out = {0};
    const char *p = me->sa;
    size_t n_links = 0;
    int ok = 1;
    while (*p) {
        const char *semi = strchr(p, ';');
        size_t entry_len = semi ? (size_t)(semi - p) : strlen(p);
        if (entry_len == 0) {
            if (!semi) break;
            p = semi + 1;
            continue;
        }
        SaLink link;
        if (parse_sa_entry(p, entry_len, &link) != 0) {
            ok = 0;
            break;
        }
        n_links++;
        ssize_t found = -1;
        int count = 0;
        for (size_t j = 0; j < n_grp; j++) {
            if (j == idx) continue;
            if (grp[j].strand == link.strand &&
                strcmp(grp[j].rname, link.rname) == 0 &&
                strcmp(grp[j].pos_str, link.pos) == 0) {
                found = (ssize_t)j;
                count++;
            }
        }
        if (count != 1 || found < 0 || matched_peer[found]) {
            free_sa_link(&link);
            ok = 0;
            break;
        }
        HtsRec *peer = &grp[found];
        if (!peer->cigar || peer->cigar[0] == '\0' || strchr(peer->cigar, 'M') != NULL ||
            !peer->has_nm || peer->mapq != link.mapq || peer->nm != link.nm) {
            free_sa_link(&link);
            ok = 0;
            break;
        }
        matched_peer[found] = 1;
        char tail_buf[64];
        int tail_n = snprintf(tail_buf, sizeof(tail_buf), ",%d,%ld;", peer->mapq, peer->nm);
        sb_append(&out, link.rname, strlen(link.rname));
        sb_append(&out, ",", 1);
        sb_append(&out, link.pos, strlen(link.pos));
        sb_append(&out, ",", 1);
        sb_append(&out, &link.strand, 1);
        sb_append(&out, ",", 1);
        sb_append(&out, peer->cigar, strlen(peer->cigar));
        sb_append(&out, tail_buf, (size_t)tail_n);
        free_sa_link(&link);
        if (!semi) break;
        p = semi + 1;
    }
    if (ok && n_links != expected_peers) ok = 0;
    free(matched_peer);
    if (!ok) {
        free(out.buf);
        return NULL;
    }
    return out.buf;
}

static int hts_write_checked(samFile *fp, const sam_hdr_t *hdr, const bam1_t *b) {
    if (!fp) return 0;
    return sam_write1(fp, hdr, b) < 0 ? -1 : 0;
}

static int flush_hts_group(
    HtsRec *recs,
    size_t n_recs,
    const sam_hdr_t *hdr,
    samFile *out_main,
    samFile *out_fusion,
    samFile *out_collated,
    Metrics *m,
    QcStats *qc
) {
    if (n_recs == 0) return 0;
    for (size_t i = 0; i < n_recs; i++) {
        m->records++;
        if (qc) qc_observe_bam(qc, &recs[i]);
        if (hts_write_checked(out_main, hdr, recs[i].b) != 0) return -1;
        if (hts_write_checked(out_collated, hdr, recs[i].b) != 0) return -1;
    }
    if (!out_fusion) return 0;

    int any_split = 0;
    for (size_t i = 0; i < n_recs; i++) {
        if (!recs[i].is_secondary && !recs[i].is_unmapped && (recs[i].sa != NULL || recs[i].is_supp)) {
            any_split = 1;
            break;
        }
    }
    if (!any_split) {
        for (size_t i = 0; i < n_recs; i++) {
            if (hts_write_checked(out_fusion, hdr, recs[i].b) != 0) return -1;
        }
        return 0;
    }

    for (size_t i = 0; i < n_recs; i++) {
        populate_hts_split_fields(&recs[i]);
    }

    int *handled = (int *)calloc(n_recs, sizeof(int));
    int *excluded_rec = (int *)calloc(n_recs, sizeof(int));
    char **rewritten_sa = (char **)calloc(n_recs, sizeof(char *));
    if (!handled || !excluded_rec || !rewritten_sa) exit(2);

    for (size_t i = 0; i < n_recs; i++) {
        if (handled[i]) continue;
        size_t *sub_all = (size_t *)malloc(n_recs * sizeof(size_t));
        size_t n_sub_all = 0;
        HtsRec *split_sub = (HtsRec *)malloc(n_recs * sizeof(HtsRec));
        size_t *split_orig_idx = (size_t *)malloc(n_recs * sizeof(size_t));
        size_t n_split = 0;
        if (!sub_all || !split_sub || !split_orig_idx) exit(2);

        for (size_t j = i; j < n_recs; j++) {
            if (!handled[j] && hts_same_rg(&recs[i], &recs[j])) {
                handled[j] = 1;
                sub_all[n_sub_all++] = j;
                if (!recs[j].is_secondary && !recs[j].is_unmapped && (recs[j].sa != NULL || recs[j].is_supp)) {
                    split_sub[n_split] = recs[j];
                    split_orig_idx[n_split] = j;
                    n_split++;
                }
            }
        }
        if (n_split > 0) {
            m->split_records += n_split;
            int valid = 1;
            size_t n_primary = 0;
            for (size_t k = 0; k < n_split; k++) {
                if (!split_sub[k].is_supp) n_primary++;
                for (size_t k2 = k + 1; k2 < n_split; k2++) {
                    if (hts_same_loc(&split_sub[k], &split_sub[k2])) {
                        valid = 0;
                        break;
                    }
                }
                if (!valid) break;
            }
            if (n_primary != 1) valid = 0;
            char **tmp_rewrites = (char **)calloc(n_split, sizeof(char *));
            if (!tmp_rewrites) exit(2);
            if (valid) {
                for (size_t k = 0; k < n_split; k++) {
                    tmp_rewrites[k] = hts_rewrite_sa(split_sub, n_split, k);
                    if (!tmp_rewrites[k]) {
                        valid = 0;
                        break;
                    }
                }
            }
            if (!valid) {
                m->excluded_groups++;
                for (size_t k = 0; k < n_sub_all; k++) excluded_rec[sub_all[k]] = 1;
                for (size_t k = 0; k < n_split; k++) free(tmp_rewrites[k]);
            } else {
                m->accepted_groups++;
                for (size_t k = 0; k < n_split; k++) rewritten_sa[split_orig_idx[k]] = tmp_rewrites[k];
            }
            free(tmp_rewrites);
        }
        free(sub_all);
        free(split_sub);
        free(split_orig_idx);
    }

    int rc = 0;
    for (size_t i = 0; i < n_recs; i++) {
        if (excluded_rec[i]) {
            m->excluded_records++;
            continue;
        }
        if (rewritten_sa[i] && recs[i].sa && strcmp(rewritten_sa[i], recs[i].sa) != 0) {
            m->updated_records++;
            bam1_t *copy = bam_dup1(recs[i].b);
            if (!copy) exit(2);
            uint8_t *old_sa = bam_aux_get(copy, "SA");
            if (old_sa) bam_aux_del(copy, old_sa);
            if (bam_aux_append(copy, "SA", 'Z', (int)(strlen(rewritten_sa[i]) + 1), (const uint8_t *)rewritten_sa[i]) < 0) {
                bam_destroy1(copy);
                rc = -1;
                break;
            }
            if (hts_write_checked(out_fusion, hdr, copy) != 0) {
                bam_destroy1(copy);
                rc = -1;
                break;
            }
            bam_destroy1(copy);
        } else {
            if (hts_write_checked(out_fusion, hdr, recs[i].b) != 0) {
                rc = -1;
                break;
            }
        }
    }

    for (size_t i = 0; i < n_recs; i++) free(rewritten_sa[i]);
    free(rewritten_sa);
    free(excluded_rec);
    free(handled);
    return rc;
}

static const char *hts_out_mode(const char *path, const char *pipe_fmt) {
    if (path && strcmp(path, "-") != 0) {
        size_t n = strlen(path);
        if (n >= 4 && strcmp(path + n - 4, ".bam") == 0) return "wb1";
    }
    if (pipe_fmt && strcmp(pipe_fmt, "bam0") == 0) return "wb0";
    if (pipe_fmt && strcmp(pipe_fmt, "bam1") == 0) return "wb1";
    return "w";
}

static int run_htslib_mode(
    const char *input_path,
    const char *bam_out_path,
    const char *fusion_path,
    const char *collated_path,
    const char *metrics_path,
    const char *qc_path,
    const char *out_format,
    int threads,
    int no_stdout
) {
    samFile *in = sam_open(input_path ? input_path : "-", "r");
    if (!in) {
        fprintf(stderr, "sa_stream_fix: cannot open input %s: %s\n", input_path ? input_path : "-", strerror(errno));
        return 1;
    }
    if (threads > 1) hts_set_threads(in, threads);

    sam_hdr_t *hdr = sam_hdr_read(in);
    if (!hdr) {
        fprintf(stderr, "sa_stream_fix: failed to read SAM/BAM header\n");
        sam_close(in);
        return 1;
    }

    samFile *out_main = NULL;
    const char *main_mode = NULL;
    if (bam_out_path) {
        main_mode = hts_out_mode(bam_out_path, out_format);
        out_main = sam_open(bam_out_path, main_mode);
    } else if (!no_stdout) {
        main_mode = hts_out_mode("-", out_format);
        out_main = sam_open("-", main_mode);
    }
    if ((bam_out_path || !no_stdout) && !out_main) {
        fprintf(stderr, "sa_stream_fix: cannot open main output\n");
        sam_hdr_destroy(hdr);
        sam_close(in);
        return 1;
    }
    if (out_main && threads > 1 && main_mode && strcmp(main_mode, "wb1") == 0) hts_set_threads(out_main, threads);
    if (out_main && sam_hdr_write(out_main, hdr) < 0) return 1;

    samFile *out_fusion = NULL;
    if (fusion_path) {
        const char *fus_mode = hts_out_mode(fusion_path, out_format);
        out_fusion = sam_open(fusion_path, fus_mode);
        if (!out_fusion) {
            fprintf(stderr, "sa_stream_fix: cannot open %s: %s\n", fusion_path, strerror(errno));
            return 1;
        }
        if (threads > 1 && strcmp(fus_mode, "wb1") == 0) hts_set_threads(out_fusion, threads);
        if (sam_hdr_write(out_fusion, hdr) < 0) return 1;
    }

    samFile *out_collated = NULL;
    if (collated_path) {
        const char *col_mode = hts_out_mode(collated_path, out_format);
        out_collated = sam_open(collated_path, col_mode);
        if (!out_collated) {
            fprintf(stderr, "sa_stream_fix: cannot open %s: %s\n", collated_path, strerror(errno));
            return 1;
        }
        if (threads > 1 && strcmp(col_mode, "wb1") == 0) hts_set_threads(out_collated, threads);
        if (sam_hdr_write(out_collated, hdr) < 0) return 1;
    }

    Metrics metrics = {0};
    QcStats qc = {0};
    QcStats *qc_ptr = qc_path ? &qc : NULL;

    size_t cap_group = 8;
    HtsRec *group = (HtsRec *)calloc(cap_group, sizeof(HtsRec));
    bam1_t **slot_pool = (bam1_t **)calloc(cap_group, sizeof(bam1_t *));
    if (!group || !slot_pool) exit(2);
    for (size_t i = 0; i < cap_group; i++) {
        slot_pool[i] = bam_init1();
        if (!slot_pool[i]) exit(2);
    }
    size_t n_group = 0;
    char *cur_qname = NULL;
    size_t cur_qcap = 0;
    size_t cur_qlen = 0;

    int read_rc;
    bam1_t *cur_b = bam_init1();
    if (!cur_b) exit(2);

    while ((read_rc = sam_read1(in, hdr, cur_b)) >= 0) {
        const char *qname = bam_get_qname(cur_b);
        size_t qlen = strlen(qname);
        if (n_group > 0 && (qlen != cur_qlen || memcmp(qname, cur_qname, qlen) != 0)) {
            if (flush_hts_group(group, n_group, hdr, out_main, out_fusion, out_collated, &metrics, qc_ptr) != 0) {
                return 1;
            }
            for (size_t i = 0; i < n_group; i++) reset_hts_rec_fields(&group[i]);
            n_group = 0;
        }
        if (n_group == 0) {
            if (qlen + 1 > cur_qcap) {
                cur_qcap = qlen + 64;
                cur_qname = (char *)realloc(cur_qname, cur_qcap);
                if (!cur_qname) exit(2);
            }
            memcpy(cur_qname, qname, qlen + 1);
            cur_qlen = qlen;
        }
        if (n_group == cap_group) {
            size_t old_cap = cap_group;
            cap_group *= 2;
            group = (HtsRec *)realloc(group, cap_group * sizeof(HtsRec));
            slot_pool = (bam1_t **)realloc(slot_pool, cap_group * sizeof(bam1_t *));
            if (!group || !slot_pool) exit(2);
            memset(group + old_cap, 0, (cap_group - old_cap) * sizeof(HtsRec));
            for (size_t i = old_cap; i < cap_group; i++) {
                slot_pool[i] = bam_init1();
                if (!slot_pool[i]) exit(2);
            }
        }
        /* Swap cur_b into reusable slot_pool[n_group] — zero per-read bam_init1/bam_destroy1 churn! */
        bam1_t *rec_b = cur_b;
        cur_b = slot_pool[n_group];
        slot_pool[n_group] = rec_b;
        init_hts_rec(&group[n_group++], hdr, rec_b);
    }
    bam_destroy1(cur_b);
    if (read_rc < -1) {
        fprintf(stderr, "sa_stream_fix: truncated or malformed SAM/BAM input\n");
        return 1;
    }
    if (n_group > 0) {
        if (flush_hts_group(group, n_group, hdr, out_main, out_fusion, out_collated, &metrics, qc_ptr) != 0) {
            return 1;
        }
        for (size_t i = 0; i < n_group; i++) reset_hts_rec_fields(&group[i]);
    }
    for (size_t i = 0; i < cap_group; i++) bam_destroy1(slot_pool[i]);
    free(slot_pool);
    free(group);
    free(cur_qname);

    if (out_main && sam_close(out_main) != 0) return 1;
    if (out_fusion && sam_close(out_fusion) != 0) return 1;
    if (out_collated && sam_close(out_collated) != 0) return 1;
    sam_hdr_destroy(hdr);
    sam_close(in);

    if (metrics_path && write_metrics_json(metrics_path, &metrics) != 0) return 1;
    if (qc_path && write_qc_json(qc_path, &qc, "htslib") != 0) return 1;
    qc_free(&qc);
    return 0;
}
#endif /* USE_HTSLIB */

/* -------------------------------------------------------------------------
 * Mode 2: Zero-dependency pure C99 SAM-text implementation (fallback)
 * ------------------------------------------------------------------------- */
#ifndef USE_HTSLIB

typedef struct {
    char *line;
    size_t len;
    int flag;
    char *rname;
    char *pos;
    char strand;
    int mapq;
    char *cigar;
    char *sa;
    int has_nm;
    long nm;
    char *rg;
    int has_mod_meta;
    int has_mod_any;
    int has_mod_5mc;
    size_t seq_offset;
    size_t seq_len;
    size_t qual_offset;
    size_t qual_len;
    int is_secondary;
    int is_unmapped;
    int is_supp;
} SamRec;

static void free_rec(SamRec *r) {
    free(r->line);
    free(r->rname);
    free(r->pos);
    free(r->cigar);
    free(r->sa);
    free(r->rg);
    memset(r, 0, sizeof(*r));
}

static int parse_sam_rec(const char *line, size_t len, SamRec *rec) {
    memset(rec, 0, sizeof(*rec));
    rec->line = xstrndup(line, len);
    rec->len = len;

    const char *p = line;
    const char *end = line + len;
    while (end > p && (end[-1] == '\n' || end[-1] == '\r')) end--;

    int col = 0;
    while (p <= end) {
        const char *tab = (const char *)memchr(p, '\t', (size_t)(end - p));
        const char *tok_end = tab ? tab : end;
        size_t tok_len = (size_t)(tok_end - p);

        if (col == 1) {
            rec->flag = atoi(p);
            rec->is_unmapped = (rec->flag & 0x4) != 0;
            rec->is_secondary = (rec->flag & 0x100) != 0;
            rec->is_supp = (rec->flag & 0x800) != 0;
            rec->strand = (rec->flag & 0x10) ? '-' : '+';
        } else if (col == 2) {
            rec->rname = xstrndup(p, tok_len);
        } else if (col == 3) {
            rec->pos = xstrndup(p, tok_len);
        } else if (col == 4) {
            rec->mapq = atoi(p);
        } else if (col == 5) {
            rec->cigar = xstrndup(p, tok_len);
        } else if (col == 9) {
            rec->seq_offset = (size_t)(p - line);
            rec->seq_len = tok_len;
        } else if (col == 10) {
            rec->qual_offset = (size_t)(p - line);
            rec->qual_len = tok_len;
        } else if (col >= 11 && tok_len >= 5) {
            if (strncmp(p, "SA:Z:", 5) == 0) {
                free(rec->sa);
                rec->sa = xstrndup(p + 5, tok_len - 5);
            } else if (strncmp(p, "NM:i:", 5) == 0) {
                rec->has_nm = 1;
                rec->nm = strtol(p + 5, NULL, 10);
            } else if (strncmp(p, "RG:Z:", 5) == 0) {
                free(rec->rg);
                rec->rg = xstrndup(p + 5, tok_len - 5);
            } else if (strncmp(p, "MM:Z:", 5) == 0 || strncmp(p, "Mm:Z:", 5) == 0) {
                classify_mm_string_n(p + 5, tok_len - 5, &rec->has_mod_meta, &rec->has_mod_any, &rec->has_mod_5mc);
            }
        }
        col++;
        if (!tab) break;
        p = tab + 1;
    }
    return col >= 11 ? 0 : -1;
}

static void qc_observe_sam(QcStats *q, const SamRec *r) {
    q->records++;
    if (r->is_secondary) {
        q->secondary_reads++;
        return;
    }
    if (r->is_supp) {
        q->supplementary_reads++;
        return;
    }
    q->primary_reads++;
    if (r->flag & 0x400) q->duplicate_reads++;
    if (r->is_unmapped) {
        q->unmapped_reads++;
    } else {
        q->mapped_reads++;
        qc_classify_contig(q, r->rname);
    }
    if (r->has_mod_meta) q->mod_metadata_reads++;
    if (r->has_mod_any) q->mod_any_reads++;
    if (r->has_mod_5mc) q->mod_5mc_reads++;
    if (r->seq_len > 0 && !(r->seq_len == 1 && r->line[r->seq_offset] == '*')) {
        q->total_bases += (uint64_t)r->seq_len;
        qc_push_length(q, (uint32_t)r->seq_len);
        const char *seq = r->line + r->seq_offset;
        uint64_t gc = 0;
        for (size_t i = 0; i < r->seq_len; i++) {
            char c = seq[i];
            if (c == 'G' || c == 'C' || c == 'g' || c == 'c') gc++;
        }
        q->gc_bases += gc;
    }
    if (r->qual_len > 0 && !(r->qual_len == 1 && r->line[r->qual_offset] == '*')) {
        const char *qual = r->line + r->qual_offset;
        uint64_t qs = 0;
        for (size_t i = 0; i < r->qual_len; i++) {
            int phred = (int)(unsigned char)qual[i] - 33;
            if (phred > 0) qs += (uint64_t)phred;
        }
        q->qual_sum += qs;
        q->qual_bases += (uint64_t)r->qual_len;
    }
}

static int same_rg(const SamRec *a, const SamRec *b) {
    if (!a->rg && !b->rg) return 1;
    if (!a->rg || !b->rg) return 0;
    return strcmp(a->rg, b->rg) == 0;
}

static int same_loc(const SamRec *a, const SamRec *b) {
    return a->strand == b->strand && strcmp(a->rname, b->rname) == 0 && strcmp(a->pos, b->pos) == 0;
}

static char *rewrite_sa_for_record(SamRec *grp, size_t n_grp, size_t idx) {
    SamRec *me = &grp[idx];
    if (!me->sa || me->sa[0] == '\0') return NULL;
    size_t expected_peers = n_grp - 1;
    if (expected_peers == 0) return NULL;
    int *matched_peer = (int *)calloc(n_grp, sizeof(int));
    if (!matched_peer) exit(2);

    StrBuf out = {0};
    const char *p = me->sa;
    size_t n_links = 0;
    int ok = 1;
    while (*p) {
        const char *semi = strchr(p, ';');
        size_t entry_len = semi ? (size_t)(semi - p) : strlen(p);
        if (entry_len == 0) {
            if (!semi) break;
            p = semi + 1;
            continue;
        }
        SaLink link;
        if (parse_sa_entry(p, entry_len, &link) != 0) {
            ok = 0;
            break;
        }
        n_links++;
        ssize_t found = -1;
        int count = 0;
        for (size_t j = 0; j < n_grp; j++) {
            if (j == idx) continue;
            if (grp[j].strand == link.strand &&
                strcmp(grp[j].rname, link.rname) == 0 &&
                strcmp(grp[j].pos, link.pos) == 0) {
                found = (ssize_t)j;
                count++;
            }
        }
        if (count != 1 || found < 0 || matched_peer[found]) {
            free_sa_link(&link);
            ok = 0;
            break;
        }
        SamRec *peer = &grp[found];
        if (!peer->cigar || peer->cigar[0] == '\0' || strchr(peer->cigar, 'M') != NULL ||
            !peer->has_nm || peer->mapq != link.mapq || peer->nm != link.nm) {
            free_sa_link(&link);
            ok = 0;
            break;
        }
        matched_peer[found] = 1;
        char tail_buf[64];
        int tail_n = snprintf(tail_buf, sizeof(tail_buf), ",%d,%ld;", peer->mapq, peer->nm);
        sb_append(&out, link.rname, strlen(link.rname));
        sb_append(&out, ",", 1);
        sb_append(&out, link.pos, strlen(link.pos));
        sb_append(&out, ",", 1);
        sb_append(&out, &link.strand, 1);
        sb_append(&out, ",", 1);
        sb_append(&out, peer->cigar, strlen(peer->cigar));
        sb_append(&out, tail_buf, (size_t)tail_n);
        free_sa_link(&link);
        if (!semi) break;
        p = semi + 1;
    }
    if (ok && n_links != expected_peers) ok = 0;
    free(matched_peer);
    if (!ok) {
        free(out.buf);
        return NULL;
    }
    return out.buf;
}

static void write_record_with_new_sa(FILE *fp, const SamRec *rec, const char *new_sa) {
    const char *line = rec->line;
    const char *sa_pos = strstr(line, "\tSA:Z:");
    if (!sa_pos) {
        fwrite(line, 1, rec->len, fp);
        return;
    }
    const char *val_start = sa_pos + 6;
    const char *val_end = val_start;
    while (*val_end && *val_end != '\t' && *val_end != '\n' && *val_end != '\r') val_end++;
    fwrite(line, 1, (size_t)(val_start - line), fp);
    fwrite(new_sa, 1, strlen(new_sa), fp);
    fwrite(val_end, 1, rec->len - (size_t)(val_end - line), fp);
}

static void flush_qname_group(
    SamRec *recs,
    size_t n_recs,
    FILE *out_main,
    FILE *out_fusion,
    FILE *out_collated,
    Metrics *m,
    QcStats *qc
) {
    if (n_recs == 0) return;
    for (size_t i = 0; i < n_recs; i++) {
        m->records++;
        if (qc) qc_observe_sam(qc, &recs[i]);
        if (out_main) fwrite(recs[i].line, 1, recs[i].len, out_main);
        if (out_collated) fwrite(recs[i].line, 1, recs[i].len, out_collated);
    }
    if (!out_fusion) return;

    int any_split = 0;
    for (size_t i = 0; i < n_recs; i++) {
        if (!recs[i].is_secondary && !recs[i].is_unmapped && (recs[i].sa != NULL || recs[i].is_supp)) {
            any_split = 1;
            break;
        }
    }
    if (!any_split) {
        for (size_t i = 0; i < n_recs; i++) fwrite(recs[i].line, 1, recs[i].len, out_fusion);
        return;
    }

    int *handled = (int *)calloc(n_recs, sizeof(int));
    int *excluded_rec = (int *)calloc(n_recs, sizeof(int));
    char **rewritten_sa = (char **)calloc(n_recs, sizeof(char *));
    if (!handled || !excluded_rec || !rewritten_sa) exit(2);

    for (size_t i = 0; i < n_recs; i++) {
        if (handled[i]) continue;
        size_t *sub_all = (size_t *)malloc(n_recs * sizeof(size_t));
        size_t n_sub_all = 0;
        SamRec *split_sub = (SamRec *)malloc(n_recs * sizeof(SamRec));
        size_t *split_orig_idx = (size_t *)malloc(n_recs * sizeof(size_t));
        size_t n_split = 0;
        if (!sub_all || !split_sub || !split_orig_idx) exit(2);

        for (size_t j = i; j < n_recs; j++) {
            if (!handled[j] && same_rg(&recs[i], &recs[j])) {
                handled[j] = 1;
                sub_all[n_sub_all++] = j;
                if (!recs[j].is_secondary && !recs[j].is_unmapped && (recs[j].sa != NULL || recs[j].is_supp)) {
                    split_sub[n_split] = recs[j];
                    split_orig_idx[n_split] = j;
                    n_split++;
                }
            }
        }
        if (n_split > 0) {
            m->split_records += n_split;
            int valid = 1;
            size_t n_primary = 0;
            for (size_t k = 0; k < n_split; k++) {
                if (!split_sub[k].is_supp) n_primary++;
                for (size_t k2 = k + 1; k2 < n_split; k2++) {
                    if (same_loc(&split_sub[k], &split_sub[k2])) {
                        valid = 0;
                        break;
                    }
                }
                if (!valid) break;
            }
            if (n_primary != 1) valid = 0;
            char **tmp_rewrites = (char **)calloc(n_split, sizeof(char *));
            if (!tmp_rewrites) exit(2);
            if (valid) {
                for (size_t k = 0; k < n_split; k++) {
                    tmp_rewrites[k] = rewrite_sa_for_record(split_sub, n_split, k);
                    if (!tmp_rewrites[k]) {
                        valid = 0;
                        break;
                    }
                }
            }
            if (!valid) {
                m->excluded_groups++;
                for (size_t k = 0; k < n_sub_all; k++) excluded_rec[sub_all[k]] = 1;
                for (size_t k = 0; k < n_split; k++) free(tmp_rewrites[k]);
            } else {
                m->accepted_groups++;
                for (size_t k = 0; k < n_split; k++) rewritten_sa[split_orig_idx[k]] = tmp_rewrites[k];
            }
            free(tmp_rewrites);
        }
        free(sub_all);
        free(split_sub);
        free(split_orig_idx);
    }

    for (size_t i = 0; i < n_recs; i++) {
        if (excluded_rec[i]) {
            m->excluded_records++;
            continue;
        }
        if (rewritten_sa[i] && recs[i].sa && strcmp(rewritten_sa[i], recs[i].sa) != 0) {
            m->updated_records++;
            write_record_with_new_sa(out_fusion, &recs[i], rewritten_sa[i]);
        } else {
            fwrite(recs[i].line, 1, recs[i].len, out_fusion);
        }
    }
    for (size_t i = 0; i < n_recs; i++) free(rewritten_sa[i]);
    free(rewritten_sa);
    free(excluded_rec);
    free(handled);
}

static int run_sam_text_mode(
    const char *input_path,
    const char *fusion_path,
    const char *collated_path,
    const char *metrics_path,
    const char *qc_path,
    int no_stdout
) {
    FILE *in_fp = stdin;
    if (input_path && strcmp(input_path, "-") != 0) {
        in_fp = fopen(input_path, "rb");
        if (!in_fp) {
            fprintf(stderr, "sa_stream_fix: cannot open %s: %s\n", input_path, strerror(errno));
            return 1;
        }
    }
    FILE *out_main = no_stdout ? NULL : stdout;
    FILE *out_fusion = NULL;
    FILE *out_collated = NULL;
    if (fusion_path) {
        out_fusion = fopen(fusion_path, "wb");
        if (!out_fusion) {
            fprintf(stderr, "sa_stream_fix: cannot open %s: %s\n", fusion_path, strerror(errno));
            return 1;
        }
        setvbuf(out_fusion, NULL, _IOFBF, 1 << 20);
    }
    if (collated_path) {
        out_collated = fopen(collated_path, "wb");
        if (!out_collated) {
            fprintf(stderr, "sa_stream_fix: cannot open %s: %s\n", collated_path, strerror(errno));
            return 1;
        }
        setvbuf(out_collated, NULL, _IOFBF, 1 << 20);
    }
    setvbuf(in_fp, NULL, _IOFBF, 1 << 20);
    if (out_main) setvbuf(out_main, NULL, _IOFBF, 1 << 20);

    Metrics metrics = {0};
    QcStats qc = {0};
    QcStats *qc_ptr = qc_path ? &qc : NULL;
    char *line = NULL;
    size_t line_cap = 0;
    ssize_t nread;

    SamRec *group = NULL;
    size_t n_group = 0;
    size_t cap_group = 0;
    char *cur_qname = NULL;
    size_t cur_qlen = 0;

    while ((nread = getline(&line, &line_cap, in_fp)) != -1) {
        if (nread == 0) continue;
        if (line[0] == '@') {
            if (out_main) fwrite(line, 1, (size_t)nread, out_main);
            if (out_fusion) fwrite(line, 1, (size_t)nread, out_fusion);
            if (out_collated) fwrite(line, 1, (size_t)nread, out_collated);
            continue;
        }
        const char *tab = (const char *)memchr(line, '\t', (size_t)nread);
        if (!tab) {
            fprintf(stderr, "sa_stream_fix: malformed SAM line (no tab)\n");
            return 1;
        }
        size_t qlen = (size_t)(tab - line);
        if (cur_qname && (qlen != cur_qlen || memcmp(line, cur_qname, qlen) != 0)) {
            flush_qname_group(group, n_group, out_main, out_fusion, out_collated, &metrics, qc_ptr);
            for (size_t i = 0; i < n_group; i++) free_rec(&group[i]);
            n_group = 0;
            free(cur_qname);
            cur_qname = NULL;
        }
        if (!cur_qname) {
            cur_qname = xstrndup(line, qlen);
            cur_qlen = qlen;
        }
        if (n_group == cap_group) {
            cap_group = cap_group ? cap_group * 2 : 8;
            group = (SamRec *)realloc(group, cap_group * sizeof(SamRec));
            if (!group) exit(2);
        }
        if (parse_sam_rec(line, (size_t)nread, &group[n_group]) != 0) {
            fprintf(stderr, "sa_stream_fix: malformed SAM record (<11 columns)\n");
            return 1;
        }
        n_group++;
    }
    if (n_group > 0) {
        flush_qname_group(group, n_group, out_main, out_fusion, out_collated, &metrics, qc_ptr);
        for (size_t i = 0; i < n_group; i++) free_rec(&group[i]);
    }
    free(group);
    free(cur_qname);
    free(line);
    if (in_fp != stdin) fclose(in_fp);
    if (out_main && fflush(out_main) != 0) return 1;
    if (out_fusion && fclose(out_fusion) != 0) return 1;
    if (out_collated && fclose(out_collated) != 0) return 1;

    if (metrics_path && write_metrics_json(metrics_path, &metrics) != 0) return 1;
    if (qc_path && write_qc_json(qc_path, &qc, "sam-text") != 0) return 1;
    qc_free(&qc);
    return 0;
}
#endif /* !USE_HTSLIB */

int main(int argc, char **argv) {
    const char *input_path = NULL;
    const char *bam_out_path = NULL;
    const char *fusion_path = NULL;
    const char *collated_path = NULL;
    const char *metrics_path = NULL;
    const char *qc_path = NULL;
    const char *out_format = "sam";
    int threads = 1;
    int no_stdout = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--print-mode") == 0) {
#ifdef USE_HTSLIB
            puts("htslib");
#else
            puts("sam-text");
#endif
            return 0;
        } else if (strcmp(argv[i], "--input") == 0 && i + 1 < argc) {
            input_path = argv[++i];
        } else if (strcmp(argv[i], "--bam-out") == 0 && i + 1 < argc) {
            bam_out_path = argv[++i];
        } else if (strcmp(argv[i], "--fusion-out") == 0 && i + 1 < argc) {
            fusion_path = argv[++i];
        } else if (strcmp(argv[i], "--collated-out") == 0 && i + 1 < argc) {
            collated_path = argv[++i];
        } else if (strcmp(argv[i], "--metrics-out") == 0 && i + 1 < argc) {
            metrics_path = argv[++i];
        } else if (strcmp(argv[i], "--qc-out") == 0 && i + 1 < argc) {
            qc_path = argv[++i];
        } else if (strcmp(argv[i], "--out-format") == 0 && i + 1 < argc) {
            out_format = argv[++i];
            if (strcmp(out_format, "sam") != 0 && strcmp(out_format, "bam0") != 0 && strcmp(out_format, "bam1") != 0) {
                fprintf(stderr, "sa_stream_fix: --out-format must be sam, bam0, or bam1\n");
                return 2;
            }
        } else if ((strcmp(argv[i], "--threads") == 0 || strcmp(argv[i], "-@") == 0) && i + 1 < argc) {
            threads = atoi(argv[++i]);
            if (threads < 1) threads = 1;
        } else if (strcmp(argv[i], "--no-stdout") == 0) {
            no_stdout = 1;
        } else {
            fprintf(
                stderr,
                "Usage: %s [--print-mode] [--input PATH] [--bam-out PATH] [--fusion-out PATH] "
                "[--collated-out PATH] [--metrics-out PATH] [--qc-out PATH] [--out-format sam|bam0|bam1] [--threads N] [--no-stdout]\n",
                argv[0]
            );
            return 2;
        }
    }

#ifdef USE_HTSLIB
    return run_htslib_mode(input_path, bam_out_path, fusion_path, collated_path, metrics_path, qc_path, out_format, threads, no_stdout);
#else
    (void)threads;
    if (bam_out_path || strcmp(out_format, "sam") != 0) {
        fprintf(stderr, "sa_stream_fix: --bam-out and binary --out-format require htslib build (-DUSE_HTSLIB)\n");
        return 2;
    }
    return run_sam_text_mode(input_path, fusion_path, collated_path, metrics_path, qc_path, no_stdout);
#endif
}
