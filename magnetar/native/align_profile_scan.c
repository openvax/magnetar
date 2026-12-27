/*
 * align_profile_scan.c - Single-pass C99 + htslib BAM/CRAM alignment profiler.
 *
 * Replaces multi-pass pysam.pileup, samtools idxstats, samtools mpileup, and
 * separate QC passes with ONE streaming pass over tumor, optional normal, and
 * optional RNA BAM or CRAM alignments:
 *   - Fixed-size genomic depth bins (mean tumor/normal depth) + callable bp (>=10x, >=20x)
 *   - Germline het-SNP minor BAFs per bin + cross-sample genotype identity concordance (swap detection)
 *   - Somatic SNV tumor/normal/RNA ref+alt read counts (for clonality + Tumor-in-Normal TiN leakage)
 *   - Karyotype (chrX / chrY depth ratio) + GDC oncoviral/decoy contig counts
 *   - POSIX_FADV_DONTNEED sequential page-cache avoidance on Linux
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror $(pkg-config --cflags htslib) \
 *       align_profile_scan.c $(pkg-config --libs htslib) -lm -o align_profile_scan
 */

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <htslib/hts.h>
#include <htslib/sam.h>

#define MIN_BASEQ 13
#define MAX_VIRAL_BUCKETS 8

static const char *VIRAL_LABELS[MAX_VIRAL_BUCKETS] = {
    "EBV", "HPV", "HBV", "HCV", "MCPyV", "KSHV", "CMV", "hs38d1_decoy"
};

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "align_profile_scan: out of memory (%zu)\n", n);
        exit(2);
    }
    return p;
}

static void *xcalloc(size_t nmemb, size_t size) {
    void *p = calloc(nmemb ? nmemb : 1, size ? size : 1);
    if (!p) {
        fprintf(stderr, "align_profile_scan: out of memory (%zu x %zu)\n", nmemb, size);
        exit(2);
    }
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = (char *)xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static void advise_dontneed_path(const char *path) {
#if defined(POSIX_FADV_DONTNEED) && defined(__linux__)
    if (!path || strcmp(path, "-") == 0) return;
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
#else
    (void)path;
#endif
}

static int ci_contains(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return 1;
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return 1;
    }
    return 0;
}

static int classify_viral_contig(const char *rname) {
    if (!rname || rname[0] == '*') return -1;
    if (ci_contains(rname, "ebv") || ci_contains(rname, "nc_007605") || ci_contains(rname, "human_herpesvirus_4")) return 0;
    if (ci_contains(rname, "hpv") || ci_contains(rname, "papillomavirus")) return 1;
    if (ci_contains(rname, "hbv") || ci_contains(rname, "hepatitis_b") || ci_contains(rname, "nc_003977")) return 2;
    if (ci_contains(rname, "hcv") || ci_contains(rname, "hepatitis_c")) return 3;
    if (ci_contains(rname, "mcpyv") || ci_contains(rname, "merkel") || ci_contains(rname, "nc_010277")) return 4;
    if (ci_contains(rname, "kshv") || ci_contains(rname, "hhv8") || ci_contains(rname, "human_herpesvirus_8")) return 5;
    if (ci_contains(rname, "cmv") || ci_contains(rname, "cytomegalovirus") || ci_contains(rname, "nc_006273")) return 6;
    if (ci_contains(rname, "decoy") || ci_contains(rname, "hs38d1")) return 7;
    return -1;
}

static char bam_base_char(uint8_t code) {
    static const char tbl[17] = "=ACMGRSVTWYHKDBN";
    return tbl[code & 0x0f];
}

/* Target locus (germline het-SNP or somatic SNV) */
typedef struct {
    char *chrom;
    int32_t tid;
    int64_t pos0;
    char ref;
    char alt;
    uint32_t ref_count[3]; /* 0=tumor, 1=normal, 2=rna */
    uint32_t alt_count[3];
} Locus;

typedef struct {
    Locus *items;
    size_t n;
    size_t cap;
    /* per-tid [start, end) slice in sorted items */
    size_t *tid_start;
    size_t *tid_end;
    int n_tids;
} LocusSet;

static int cmp_locus(const void *a, const void *b) {
    const Locus *la = (const Locus *)a;
    const Locus *lb = (const Locus *)b;
    if (la->tid != lb->tid) return (la->tid < lb->tid) ? -1 : 1;
    if (la->pos0 != lb->pos0) return (la->pos0 < lb->pos0) ? -1 : 1;
    if (la->alt != lb->alt) return (la->alt < lb->alt) ? -1 : 1;
    return 0;
}

static void load_loci_tsv(LocusSet *ls, const char *path, const sam_hdr_t *hdr) {
    memset(ls, 0, sizeof(*ls));
    if (!path) return;
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "align_profile_scan: cannot open loci file %s: %s\n", path, strerror(errno));
        exit(1);
    }
    char line[1024];
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        char chrom[256];
        long long pos1 = 0;
        char ref_s[64], alt_s[64];
        if (sscanf(line, "%255s\t%lld\t%63s\t%63s", chrom, &pos1, ref_s, alt_s) < 4) continue;
        if (pos1 <= 0 || strlen(ref_s) != 1 || strlen(alt_s) != 1) continue;
        int tid = sam_hdr_name2tid((sam_hdr_t *)hdr, chrom);
        if (tid < 0) continue;
        if (ls->n == ls->cap) {
            ls->cap = ls->cap ? ls->cap * 2 : 1024;
            ls->items = (Locus *)realloc(ls->items, ls->cap * sizeof(Locus));
            if (!ls->items) exit(2);
        }
        Locus *loc = &ls->items[ls->n++];
        memset(loc, 0, sizeof(*loc));
        loc->chrom = xstrdup(chrom);
        loc->tid = tid;
        loc->pos0 = (int64_t)(pos1 - 1);
        loc->ref = (char)toupper((unsigned char)ref_s[0]);
        loc->alt = (char)toupper((unsigned char)alt_s[0]);
    }
    fclose(fp);

    if (ls->n > 1) qsort(ls->items, ls->n, sizeof(Locus), cmp_locus);
    ls->n_tids = sam_hdr_nref(hdr);
    ls->tid_start = (size_t *)xcalloc((size_t)(ls->n_tids + 1), sizeof(size_t));
    ls->tid_end = (size_t *)xcalloc((size_t)(ls->n_tids + 1), sizeof(size_t));
    size_t i = 0;
    for (int t = 0; t < ls->n_tids; t++) {
        ls->tid_start[t] = i;
        while (i < ls->n && ls->items[i].tid == t) i++;
        ls->tid_end[t] = i;
    }
}

static void free_loci(LocusSet *ls) {
    for (size_t i = 0; i < ls->n; i++) free(ls->items[i].chrom);
    free(ls->items);
    free(ls->tid_start);
    free(ls->tid_end);
    memset(ls, 0, sizeof(*ls));
}

/* First index in [lo, hi) with items[idx].pos0 >= target */
static size_t lower_bound_locus(const Locus *items, size_t lo, size_t hi, int64_t target) {
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (items[mid].pos0 < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

typedef struct {
    uint64_t primary_reads;
    uint64_t mapped_reads;
    uint64_t total_mapped_bases;
    uint64_t chrx_reads;
    uint64_t chry_reads;
    uint64_t chrx_bases;
    uint64_t chry_bases;
    int64_t chrx_len;
    int64_t chry_len;
    uint64_t viral_hits[MAX_VIRAL_BUCKETS];
} SampleStats;

typedef struct {
    int n_tids;
    int64_t bin_size;
    int64_t *tid_len;
    size_t *tid_n_bins;
    uint64_t **bases; /* bases[tid][bin_idx] */
    int *allowed_tid;
} DepthGrid;

static void init_depth_grid(DepthGrid *g, const sam_hdr_t *hdr, int64_t bin_size, const char *chrom_csv) {
    memset(g, 0, sizeof(*g));
    g->n_tids = sam_hdr_nref(hdr);
    g->bin_size = bin_size;
    g->tid_len = (int64_t *)xcalloc((size_t)(g->n_tids + 1), sizeof(int64_t));
    g->tid_n_bins = (size_t *)xcalloc((size_t)(g->n_tids + 1), sizeof(size_t));
    g->bases = (uint64_t **)xcalloc((size_t)(g->n_tids + 1), sizeof(uint64_t *));
    g->allowed_tid = (int *)xcalloc((size_t)(g->n_tids + 1), sizeof(int));

    for (int t = 0; t < g->n_tids; t++) {
        int64_t len = sam_hdr_tid2len(hdr, t);
        g->tid_len[t] = len;
        if (len <= 0) continue;
        int ok = 1;
        if (chrom_csv && chrom_csv[0]) {
            ok = 0;
            const char *rname = sam_hdr_tid2name(hdr, t);
            size_t rlen = strlen(rname);
            const char *p = chrom_csv;
            while (*p) {
                const char *comma = strchr(p, ',');
                size_t tok_len = comma ? (size_t)(comma - p) : strlen(p);
                if (tok_len == rlen && strncmp(p, rname, rlen) == 0) {
                    ok = 1;
                    break;
                }
                if (!comma) break;
                p = comma + 1;
            }
        }
        g->allowed_tid[t] = ok;
        if (ok) {
            size_t nb = (size_t)((len + bin_size - 1) / bin_size);
            g->tid_n_bins[t] = nb;
            g->bases[t] = (uint64_t *)xcalloc(nb, sizeof(uint64_t));
        }
    }
}

static void free_depth_grid(DepthGrid *g) {
    for (int t = 0; t < g->n_tids; t++) free(g->bases[t]);
    free(g->bases);
    free(g->tid_len);
    free(g->tid_n_bins);
    free(g->allowed_tid);
    memset(g, 0, sizeof(*g));
}

static void count_read_on_loci(
    const bam1_t *b,
    LocusSet *ls,
    int sample_idx,
    int32_t tid,
    int64_t rstart,
    int64_t rend
) {
    if (!ls || ls->n == 0 || tid < 0 || tid >= ls->n_tids) return;
    size_t t_lo = ls->tid_start[tid];
    size_t t_hi = ls->tid_end[tid];
    if (t_lo >= t_hi) return;
    size_t idx = lower_bound_locus(ls->items, t_lo, t_hi, rstart);
    if (idx >= t_hi || ls->items[idx].pos0 >= rend) return;

    const uint32_t *cigar = bam_get_cigar(b);
    uint32_t n_cigar = b->core.n_cigar;
    const uint8_t *seq = bam_get_seq(b);
    const uint8_t *qual = bam_get_qual(b);
    int32_t l_qseq = b->core.l_qseq;
    int has_qual = (l_qseq > 0 && qual[0] != 0xff);

    int64_t rpos = rstart;
    int32_t qpos = 0;
    for (uint32_t c = 0; c < n_cigar && idx < t_hi && ls->items[idx].pos0 < rend; c++) {
        uint32_t op = bam_cigar_op(cigar[c]);
        uint32_t len = bam_cigar_oplen(cigar[c]);
        int cons_r = (bam_cigar_type(op) & 2) != 0;
        int cons_q = (bam_cigar_type(op) & 1) != 0;
        if (cons_r && cons_q) {
            int64_t block_end = rpos + (int64_t)len;
            while (idx < t_hi && ls->items[idx].pos0 < block_end) {
                int64_t lp = ls->items[idx].pos0;
                if (lp >= rpos) {
                    int32_t qi = qpos + (int32_t)(lp - rpos);
                    if (qi >= 0 && qi < l_qseq) {
                        if (!has_qual || qual[qi] >= MIN_BASEQ) {
                            char base = bam_base_char(bam_seqi(seq, qi));
                            if (base == ls->items[idx].ref) ls->items[idx].ref_count[sample_idx]++;
                            else if (base == ls->items[idx].alt) ls->items[idx].alt_count[sample_idx]++;
                        }
                    }
                }
                idx++;
            }
            rpos = block_end;
            qpos += (int32_t)len;
        } else if (cons_r) {
            rpos += (int64_t)len;
            while (idx < t_hi && ls->items[idx].pos0 < rpos) idx++;
        } else if (cons_q) {
            qpos += (int32_t)len;
        }
    }
}

static int scan_one_alignment(
    const char *path,
    const char *ref_fa,
    int threads,
    int sample_idx,
    const sam_hdr_t *master_hdr,
    DepthGrid *grid,
    LocusSet *hets,
    LocusSet *soms,
    SampleStats *stats
) {
    memset(stats, 0, sizeof(*stats));
    samFile *fp = sam_open(path, "r");
    if (!fp) {
        fprintf(stderr, "align_profile_scan: cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (ref_fa && ref_fa[0]) {
        if (hts_set_fai_filename(fp, ref_fa) != 0) {
            fprintf(stderr, "align_profile_scan: warning: failed setting reference %s for %s\n", ref_fa, path);
        }
    }
    if (threads > 1) hts_set_threads(fp, threads);

    sam_hdr_t *hdr = sam_hdr_read(fp);
    if (!hdr) {
        fprintf(stderr, "align_profile_scan: cannot read header of %s\n", path);
        sam_close(fp);
        return -1;
    }

    int n_local = sam_hdr_nref(hdr);
    int *tid_map = (int *)xmalloc((size_t)(n_local + 1) * sizeof(int));
    int *viral_map = (int *)xmalloc((size_t)(n_local + 1) * sizeof(int));
    int *sex_map = (int *)xcalloc((size_t)(n_local + 1), sizeof(int)); /* 1=chrX, 2=chrY */
    for (int t = 0; t < n_local; t++) {
        const char *rn = sam_hdr_tid2name(hdr, t);
        tid_map[t] = sam_hdr_name2tid((sam_hdr_t *)master_hdr, rn);
        viral_map[t] = classify_viral_contig(rn);
        if (strcmp(rn, "chrX") == 0 || strcmp(rn, "X") == 0) {
            sex_map[t] = 1;
            stats->chrx_len = sam_hdr_tid2len(hdr, t);
        } else if (strcmp(rn, "chrY") == 0 || strcmp(rn, "Y") == 0) {
            sex_map[t] = 2;
            stats->chry_len = sam_hdr_tid2len(hdr, t);
        }
    }

    bam1_t *b = bam_init1();
    if (!b) exit(2);
    int rc;
    while ((rc = sam_read1(fp, hdr, b)) >= 0) {
        uint16_t flag = b->core.flag;
        if (flag & (BAM_FSECONDARY | BAM_FSUPPLEMENTARY | BAM_FQCFAIL)) continue;
        stats->primary_reads++;
        if (flag & (BAM_FUNMAP | BAM_FDUP)) continue;
        stats->mapped_reads++;
        int32_t ltid = b->core.tid;
        if (ltid < 0 || ltid >= n_local) continue;

        int vb = viral_map[ltid];
        if (vb >= 0 && vb < MAX_VIRAL_BUCKETS) stats->viral_hits[vb]++;

        int64_t rstart = b->core.pos;
        int64_t rend = bam_endpos(b);
        if (rend <= rstart) continue;
        int64_t rspan = rend - rstart;
        stats->total_mapped_bases += (uint64_t)rspan;

        if (sex_map[ltid] == 1) {
            stats->chrx_reads++;
            stats->chrx_bases += (uint64_t)rspan;
        } else if (sex_map[ltid] == 2) {
            stats->chry_reads++;
            stats->chry_bases += (uint64_t)rspan;
        }

        int mtid = tid_map[ltid];
        if (mtid < 0) continue;

        if (grid && mtid < grid->n_tids && grid->allowed_tid[mtid]) {
            int64_t bs = grid->bin_size;
            size_t b0 = (size_t)(rstart / bs);
            size_t b1 = (size_t)((rend - 1) / bs);
            size_t max_b = grid->tid_n_bins[mtid];
            if (b1 >= max_b) b1 = max_b - 1;
            for (size_t bi = b0; bi <= b1; bi++) {
                int64_t ws = (int64_t)bi * bs;
                int64_t we = ws + bs;
                int64_t ov_s = rstart > ws ? rstart : ws;
                int64_t ov_e = rend < we ? rend : we;
                if (ov_e > ov_s) grid->bases[mtid][bi] += (uint64_t)(ov_e - ov_s);
            }
        }

        count_read_on_loci(b, hets, sample_idx, mtid, rstart, rend);
        count_read_on_loci(b, soms, sample_idx, mtid, rstart, rend);
    }

    bam_destroy1(b);
    free(tid_map);
    free(viral_map);
    free(sex_map);
    sam_hdr_destroy(hdr);
    sam_close(fp);
    advise_dontneed_path(path);
    return (rc < -1) ? -1 : 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_double(double *vals, size_t n) {
    if (n == 0) return 0.0;
    qsort(vals, n, sizeof(double), cmp_double);
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

static int is_primary_autosome_or_sex(const char *name) {
    if (!name) return 0;
    const char *p = name;
    if (strncmp(p, "chr", 3) == 0) p += 3;
    if (strcmp(p, "X") == 0 || strcmp(p, "Y") == 0) return 1;
    if (!isdigit((unsigned char)p[0])) return 0;
    char *end = NULL;
    long v = strtol(p, &end, 10);
    return (end && *end == '\0' && v >= 1 && v <= 22);
}

static int genotype_bucket(uint32_t r, uint32_t a) {
    uint32_t dp = r + a;
    if (dp < 10) return -1;
    double vaf = (double)a / (double)dp;
    if (vaf <= 0.15) return 0;
    if (vaf >= 0.85) return 2;
    return 1;
}

static void write_json_str(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const char *p = s; *p; p++) {
        if (*p == '"' || *p == '\\') fputc('\\', fp);
        fputc(*p, fp);
    }
    fputc('"', fp);
}

static void write_sample_stats_json(FILE *fp, const SampleStats *st) {
    double x_depth = st->chrx_len > 0 ? (double)st->chrx_bases / (double)st->chrx_len : 0.0;
    double y_depth = st->chry_len > 0 ? (double)st->chry_bases / (double)st->chry_len : 0.0;
    fprintf(fp,
        "{\"primary_reads\":%llu,\"mapped_reads\":%llu,\"total_mapped_bases\":%llu,"
        "\"chrX_reads\":%llu,\"chrY_reads\":%llu,\"chrX_mean_depth\":%.4f,\"chrY_mean_depth\":%.4f,"
        "\"viral_decoy_hits\":{",
        (unsigned long long)st->primary_reads,
        (unsigned long long)st->mapped_reads,
        (unsigned long long)st->total_mapped_bases,
        (unsigned long long)st->chrx_reads,
        (unsigned long long)st->chry_reads,
        x_depth,
        y_depth
    );
    int first = 1;
    for (int i = 0; i < MAX_VIRAL_BUCKETS; i++) {
        if (st->viral_hits[i] > 0) {
            if (!first) fputc(',', fp);
            first = 0;
            fprintf(fp, "\"%s\":%llu", VIRAL_LABELS[i], (unsigned long long)st->viral_hits[i]);
        }
    }
    fputs("}}", fp);
}

static int run_count_primary_contigs(
    const char *align_path,
    const char *ref_fa,
    int threads,
    const char *out_path
) {
    samFile *fp = sam_open(align_path, "r");
    if (!fp) {
        fprintf(stderr, "align_profile_scan: cannot open %s: %s\n", align_path, strerror(errno));
        return 1;
    }
    if (ref_fa && ref_fa[0]) {
        (void)hts_set_fai_filename(fp, ref_fa);
    }
    if (threads > 1) hts_set_threads(fp, threads);

    sam_hdr_t *hdr = sam_hdr_read(fp);
    if (!hdr) {
        fprintf(stderr, "align_profile_scan: failed reading header of %s\n", align_path);
        sam_close(fp);
        return 1;
    }

    int n_tids = sam_hdr_nref(hdr);
    uint64_t *mapped_by_tid = (uint64_t *)xcalloc((size_t)(n_tids > 0 ? n_tids : 1), sizeof(uint64_t));
    uint64_t *bases_by_tid = (uint64_t *)xcalloc((size_t)(n_tids > 0 ? n_tids : 1), sizeof(uint64_t));
    uint64_t total_primary = 0;
    uint64_t mapped_primary = 0;
    uint64_t unmapped_primary = 0;
    uint64_t secondary_reads = 0;
    uint64_t supplementary_reads = 0;
    uint64_t total_aligned_bases = 0;

    bam1_t *b = bam_init1();
    if (!b) exit(2);

    int rc;
    while ((rc = sam_read1(fp, hdr, b)) >= 0) {
        uint16_t flag = b->core.flag;
        if (flag & BAM_FSECONDARY) {
            secondary_reads++;
            continue;
        }
        if (flag & BAM_FSUPPLEMENTARY) {
            supplementary_reads++;
            continue;
        }
        total_primary++;
        int32_t tid = b->core.tid;
        if ((flag & BAM_FUNMAP) || tid < 0 || tid >= n_tids) {
            unmapped_primary++;
            continue;
        }
        mapped_primary++;
        mapped_by_tid[tid]++;
        const uint32_t *cigar = bam_get_cigar(b);
        uint32_t n_cigar = b->core.n_cigar;
        uint64_t aln_bp = 0;
        for (uint32_t ci = 0; ci < n_cigar; ci++) {
            uint32_t op = bam_cigar_op(cigar[ci]);
            if (op == BAM_CMATCH || op == BAM_CDEL || op == BAM_CEQUAL || op == BAM_CDIFF) {
                aln_bp += (uint64_t)bam_cigar_oplen(cigar[ci]);
            }
        }
        bases_by_tid[tid] += aln_bp;
        total_aligned_bases += aln_bp;
    }

    bam_destroy1(b);
    sam_close(fp);
    advise_dontneed_path(align_path);

    if (rc < -1) {
        fprintf(stderr, "align_profile_scan: truncated or malformed alignment %s\n", align_path);
        free(mapped_by_tid);
        free(bases_by_tid);
        sam_hdr_destroy(hdr);
        return 1;
    }

    FILE *out = stdout;
    if (out_path && out_path[0] && strcmp(out_path, "-") != 0) {
        out = fopen(out_path, "w");
        if (!out) {
            fprintf(stderr, "align_profile_scan: cannot write %s: %s\n", out_path, strerror(errno));
            free(mapped_by_tid);
            free(bases_by_tid);
            sam_hdr_destroy(hdr);
            return 1;
        }
    }

    fprintf(
        out,
        "{\n"
        "  \"schema\": \"magnetar.primary_counts.v1\",\n"
        "  \"tool\": \"align_profile_scan\",\n"
        "  \"io_mode\": \"htslib\",\n"
        "  \"total_primary\": %llu,\n"
        "  \"mapped_primary\": %llu,\n"
        "  \"unmapped_primary\": %llu,\n"
        "  \"secondary_reads\": %llu,\n"
        "  \"supplementary_reads\": %llu,\n"
        "  \"total_aligned_bases\": %llu,\n"
        "  \"mapped_by_contig\": {",
        (unsigned long long)total_primary,
        (unsigned long long)mapped_primary,
        (unsigned long long)unmapped_primary,
        (unsigned long long)secondary_reads,
        (unsigned long long)supplementary_reads,
        (unsigned long long)total_aligned_bases
    );
    int first = 1;
    for (int t = 0; t < n_tids; t++) {
        if (mapped_by_tid[t] == 0) continue;
        if (!first) fputc(',', out);
        first = 0;
        write_json_str(out, sam_hdr_tid2name(hdr, t));
        fprintf(out, ":%llu", (unsigned long long)mapped_by_tid[t]);
    }
    fputs("},\n  \"aligned_bases_by_contig\": {", out);
    first = 1;
    for (int t = 0; t < n_tids; t++) {
        if (bases_by_tid[t] == 0) continue;
        if (!first) fputc(',', out);
        first = 0;
        write_json_str(out, sam_hdr_tid2name(hdr, t));
        fprintf(out, ":%llu", (unsigned long long)bases_by_tid[t]);
    }
    fputs("},\n  \"contig_lengths\": {", out);
    first = 1;
    for (int t = 0; t < n_tids; t++) {
        int64_t clen = sam_hdr_tid2len(hdr, t);
        if (clen <= 0) continue;
        if (!first) fputc(',', out);
        first = 0;
        write_json_str(out, sam_hdr_tid2name(hdr, t));
        fprintf(out, ":%lld", (long long)clen);
    }
    fputs("}\n}\n", out);

    int close_rc = (out != stdout) ? fclose(out) : fflush(out);
    free(mapped_by_tid);
    free(bases_by_tid);
    sam_hdr_destroy(hdr);
    if (close_rc != 0) {
        fprintf(stderr, "align_profile_scan: failed writing primary counts JSON\n");
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *count_path = NULL;
    const char *tumor_path = NULL;
    const char *normal_path = NULL;
    const char *rna_path = NULL;
    const char *ref_fa = NULL;
    const char *het_tsv = NULL;
    const char *som_tsv = NULL;
    const char *chrom_csv = NULL;
    const char *out_path = NULL;
    int64_t bin_size = 1000000;
    int threads = 4;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--print-mode") == 0) {
            puts("htslib");
            return 0;
        } else if (strcmp(argv[i], "--count-primary-contigs") == 0 && i + 1 < argc) {
            count_path = argv[++i];
        } else if (strcmp(argv[i], "--tumor") == 0 && i + 1 < argc) {
            tumor_path = argv[++i];
        } else if (strcmp(argv[i], "--normal") == 0 && i + 1 < argc) {
            normal_path = argv[++i];
        } else if (strcmp(argv[i], "--rna") == 0 && i + 1 < argc) {
            rna_path = argv[++i];
        } else if (strcmp(argv[i], "--reference") == 0 && i + 1 < argc) {
            ref_fa = argv[++i];
        } else if (strcmp(argv[i], "--het-snps") == 0 && i + 1 < argc) {
            het_tsv = argv[++i];
        } else if (strcmp(argv[i], "--somatic-snvs") == 0 && i + 1 < argc) {
            som_tsv = argv[++i];
        } else if (strcmp(argv[i], "--chroms") == 0 && i + 1 < argc) {
            chrom_csv = argv[++i];
        } else if (strcmp(argv[i], "--bin-size") == 0 && i + 1 < argc) {
            bin_size = strtoll(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            fprintf(stderr, "Usage: align_profile_scan --tumor <bam|cram> [--normal <bam|cram>] [--rna <bam|cram>] [--reference <ref.fa>] [--het-snps <tsv>] [--somatic-snvs <tsv>] [--bin-size N] [--chroms csv] [--threads N] --out <json>\n");
            return 2;
        }
    }
    if (count_path && count_path[0]) {
        return run_count_primary_contigs(count_path, ref_fa, threads, out_path);
    }
    if (!tumor_path || !out_path || bin_size <= 0) {
        fprintf(stderr, "align_profile_scan: --tumor, --out, and positive --bin-size are required\n");
        return 2;
    }

    /* Read master header from tumor alignment */
    samFile *tfp = sam_open(tumor_path, "r");
    if (!tfp) {
        fprintf(stderr, "align_profile_scan: cannot open tumor %s: %s\n", tumor_path, strerror(errno));
        return 1;
    }
    if (ref_fa && ref_fa[0]) (void)hts_set_fai_filename(tfp, ref_fa);
    sam_hdr_t *master_hdr = sam_hdr_read(tfp);
    sam_close(tfp);
    if (!master_hdr) {
        fprintf(stderr, "align_profile_scan: failed reading header of %s\n", tumor_path);
        return 1;
    }

    DepthGrid tumor_grid, normal_grid;
    init_depth_grid(&tumor_grid, master_hdr, bin_size, chrom_csv);
    init_depth_grid(&normal_grid, master_hdr, bin_size, chrom_csv);

    LocusSet hets, soms;
    load_loci_tsv(&hets, het_tsv, master_hdr);
    load_loci_tsv(&soms, som_tsv, master_hdr);

    SampleStats t_stats, n_stats, r_stats;
    memset(&t_stats, 0, sizeof(t_stats));
    memset(&n_stats, 0, sizeof(n_stats));
    memset(&r_stats, 0, sizeof(r_stats));

    if (scan_one_alignment(tumor_path, ref_fa, threads, 0, master_hdr, &tumor_grid, &hets, &soms, &t_stats) != 0) {
        return 1;
    }
    if (normal_path && normal_path[0]) {
        if (scan_one_alignment(normal_path, ref_fa, threads, 1, master_hdr, &normal_grid, &hets, &soms, &n_stats) != 0) {
            return 1;
        }
    }
    if (rna_path && rna_path[0]) {
        if (scan_one_alignment(rna_path, ref_fa, threads, 2, master_hdr, NULL, &hets, &soms, &r_stats) != 0) {
            return 1;
        }
    }

    /* Compute cross-sample genotype concordance at het-SNP sites */
    uint64_t tn_compared = 0, tn_matched = 0;
    uint64_t rn_compared = 0, rn_matched = 0;
    uint64_t rt_compared = 0, rt_matched = 0;
    for (size_t i = 0; i < hets.n; i++) {
        int gt_t = genotype_bucket(hets.items[i].ref_count[0], hets.items[i].alt_count[0]);
        int gt_n = genotype_bucket(hets.items[i].ref_count[1], hets.items[i].alt_count[1]);
        int gt_r = genotype_bucket(hets.items[i].ref_count[2], hets.items[i].alt_count[2]);
        /* For tumor vs normal identity, allele presence matches even under LOH (hom-alt or hom-ref in tumor vs het in normal stays consistent, while swapped hom-ref vs hom-alt is discordant). */
        if (gt_t >= 0 && gt_n >= 0) {
            tn_compared++;
            if (gt_t == gt_n || (gt_n == 1 && (gt_t == 0 || gt_t == 2))) tn_matched++;
        }
        if (gt_r >= 0 && gt_n >= 0) {
            rn_compared++;
            if (gt_r == gt_n || (gt_n == 1 && (gt_r == 0 || gt_r == 2))) rn_matched++;
        }
        if (gt_r >= 0 && gt_t >= 0) {
            rt_compared++;
            if (gt_r == gt_t || (gt_t == 1 && (gt_r == 0 || gt_r == 2))) rt_matched++;
        }
    }

    /* Compute Tumor-in-Normal (TiN) leakage across clonal tumor somatic SNVs */
    double *tin_ratios = (double *)xmalloc((soms.n ? soms.n : 1) * sizeof(double));
    size_t n_tin = 0;
    for (size_t i = 0; i < soms.n; i++) {
        uint32_t t_dp = soms.items[i].ref_count[0] + soms.items[i].alt_count[0];
        uint32_t n_dp = soms.items[i].ref_count[1] + soms.items[i].alt_count[1];
        if (t_dp >= 15 && n_dp >= 15) {
            double t_vaf = (double)soms.items[i].alt_count[0] / (double)t_dp;
            if (t_vaf >= 0.20) {
                double n_vaf = (double)soms.items[i].alt_count[1] / (double)n_dp;
                double ratio = n_vaf / t_vaf;
                if (ratio > 1.0) ratio = 1.0;
                tin_ratios[n_tin++] = ratio;
            }
        }
    }
    double tin_median = n_tin > 0 ? median_double(tin_ratios, n_tin) : 0.0;
    free(tin_ratios);

    /* Write JSON report */
    FILE *out = fopen(out_path, "w");
    if (!out) {
        fprintf(stderr, "align_profile_scan: cannot write %s: %s\n", out_path, strerror(errno));
        return 1;
    }

    uint64_t callable_10x = 0, callable_20x = 0, evaluated_bp = 0;
    fputs("{\n  \"schema\": \"magnetar.align_scan.v1\",\n  \"tool\": \"align_profile_scan\",\n  \"io_mode\": \"htslib\",\n", out);
    fprintf(out, "  \"bin_size_bp\": %lld,\n", (long long)bin_size);
    fputs("  \"tumor_stats\": ", out);
    write_sample_stats_json(out, &t_stats);
    fputs(",\n", out);
    if (normal_path && normal_path[0]) {
        fputs("  \"normal_stats\": ", out);
        write_sample_stats_json(out, &n_stats);
        fputs(",\n", out);
    } else {
        fputs("  \"normal_stats\": null,\n", out);
    }
    if (rna_path && rna_path[0]) {
        fputs("  \"rna_stats\": ", out);
        write_sample_stats_json(out, &r_stats);
        fputs(",\n", out);
    } else {
        fputs("  \"rna_stats\": null,\n", out);
    }

    /* Depth + BAF bins */
    fputs("  \"bins\": [\n", out);
    int first_bin = 1;
    double *baf_scratch = (double *)xmalloc(4096 * sizeof(double));
    size_t baf_cap = 4096;

    for (int t = 0; t < tumor_grid.n_tids; t++) {
        if (!tumor_grid.allowed_tid[t]) continue;
        const char *rname = sam_hdr_tid2name(master_hdr, t);
        if ((!chrom_csv || !chrom_csv[0]) && !is_primary_autosome_or_sex(rname)) continue;

        size_t h_lo = (hets.n && t < hets.n_tids) ? hets.tid_start[t] : 0;
        size_t h_hi = (hets.n && t < hets.n_tids) ? hets.tid_end[t] : 0;
        size_t h_cursor = h_lo;

        int64_t clen = tumor_grid.tid_len[t];
        size_t nb = tumor_grid.tid_n_bins[t];
        for (size_t bi = 0; bi < nb; bi++) {
            int64_t ws = (int64_t)bi * bin_size;
            int64_t we = ws + bin_size;
            if (we > clen) we = clen;
            int64_t wlen = we - ws;
            if (wlen <= 0) continue;

            double t_depth = (double)tumor_grid.bases[t][bi] / (double)wlen;
            double n_depth = (normal_path && normal_path[0]) ? ((double)normal_grid.bases[t][bi] / (double)wlen) : 0.0;
            evaluated_bp += (uint64_t)wlen;
            int pass_10 = (normal_path && normal_path[0]) ? (t_depth >= 10.0 && n_depth >= 10.0) : (t_depth >= 10.0);
            int pass_20 = (normal_path && normal_path[0]) ? (t_depth >= 20.0 && n_depth >= 20.0) : (t_depth >= 20.0);
            if (pass_10) callable_10x += (uint64_t)wlen;
            if (pass_20) callable_20x += (uint64_t)wlen;

            size_t n_baf = 0;
            while (h_cursor < h_hi && hets.items[h_cursor].pos0 < ws) h_cursor++;
            size_t hk = h_cursor;
            while (hk < h_hi && hets.items[hk].pos0 < we) {
                uint32_t tr = hets.items[hk].ref_count[0];
                uint32_t ta = hets.items[hk].alt_count[0];
                uint32_t tdp = tr + ta;
                /* Require normal het confirmation when normal BAM/CRAM is present */
                int norm_ok = 1;
                if (normal_path && normal_path[0]) {
                    uint32_t nr = hets.items[hk].ref_count[1];
                    uint32_t na = hets.items[hk].alt_count[1];
                    uint32_t ndp = nr + na;
                    if (ndp >= 10) {
                        double nvaf = (double)na / (double)ndp;
                        if (nvaf < 0.20 || nvaf > 0.80) norm_ok = 0;
                    }
                }
                if (norm_ok && tdp >= 10) {
                    double vaf = (double)ta / (double)tdp;
                    double mbaf = vaf <= 0.5 ? vaf : (1.0 - vaf);
                    if (n_baf == baf_cap) {
                        baf_cap *= 2;
                        baf_scratch = (double *)realloc(baf_scratch, baf_cap * sizeof(double));
                        if (!baf_scratch) exit(2);
                    }
                    baf_scratch[n_baf++] = mbaf;
                }
                hk++;
            }
            h_cursor = hk;

            if (!first_bin) fputs(",\n", out);
            first_bin = 0;
            fputs("    {\"chrom\":", out);
            write_json_str(out, rname);
            fprintf(out, ",\"start\":%lld,\"end\":%lld,\"tumor_depth\":%.4f,\"normal_depth\":%.4f,\"n_het_snps\":%zu",
                (long long)ws, (long long)we, t_depth, n_depth, n_baf);
            if (n_baf > 0) {
                fprintf(out, ",\"minor_baf\":%.4f}", median_double(baf_scratch, n_baf));
            } else {
                fputs(",\"minor_baf\":null}", out);
            }
        }
    }
    free(baf_scratch);
    fputs("\n  ],\n", out);

    fprintf(out,
        "  \"callable_territory\": {\"evaluated_bp\":%llu,\"callable_bp_10x\":%llu,\"callable_bp_20x\":%llu},\n",
        (unsigned long long)evaluated_bp,
        (unsigned long long)callable_10x,
        (unsigned long long)callable_20x
    );
    fprintf(out,
        "  \"identity_concordance\": {"
        "\"tumor_normal_sites\":%llu,\"tumor_normal_matched\":%llu,\"tumor_normal_rate\":%.6f,"
        "\"rna_normal_sites\":%llu,\"rna_normal_matched\":%llu,\"rna_normal_rate\":%.6f,"
        "\"rna_tumor_sites\":%llu,\"rna_tumor_matched\":%llu,\"rna_tumor_rate\":%.6f},\n",
        (unsigned long long)tn_compared, (unsigned long long)tn_matched,
        tn_compared ? (double)tn_matched / (double)tn_compared : 1.0,
        (unsigned long long)rn_compared, (unsigned long long)rn_matched,
        rn_compared ? (double)rn_matched / (double)rn_compared : 1.0,
        (unsigned long long)rt_compared, (unsigned long long)rt_matched,
        rt_compared ? (double)rt_matched / (double)rt_compared : 1.0
    );
    fprintf(out,
        "  \"tumor_in_normal\": {\"evaluated_clonal_snvs\":%zu,\"median_tin_fraction\":%.6f},\n",
        n_tin, tin_median
    );

    /* Somatic SNV counts table */
    fputs("  \"somatic_counts\": [\n", out);
    for (size_t i = 0; i < soms.n; i++) {
        if (i > 0) fputs(",\n", out);
        fputs("    {\"chrom\":", out);
        write_json_str(out, soms.items[i].chrom);
        fprintf(out,
            ",\"pos\":%lld,\"ref\":\"%c\",\"alt\":\"%c\","
            "\"tumor_ref\":%u,\"tumor_alt\":%u,"
            "\"normal_ref\":%u,\"normal_alt\":%u,"
            "\"rna_ref\":%u,\"rna_alt\":%u}",
            (long long)(soms.items[i].pos0 + 1),
            soms.items[i].ref,
            soms.items[i].alt,
            soms.items[i].ref_count[0], soms.items[i].alt_count[0],
            soms.items[i].ref_count[1], soms.items[i].alt_count[1],
            soms.items[i].ref_count[2], soms.items[i].alt_count[2]
        );
    }
    fputs("\n  ]\n}\n", out);
    int close_rc = fclose(out);

    free_loci(&hets);
    free_loci(&soms);
    free_depth_grid(&tumor_grid);
    free_depth_grid(&normal_grid);
    sam_hdr_destroy(master_hdr);
    if (close_rc != 0) {
        fprintf(stderr, "align_profile_scan: failed writing output JSON\n");
        return 1;
    }
    return 0;
}
