/*
 * sa_stream_fix.c — Single-pass O(1)-memory streaming SAM filter for long-read RNA.
 *
 * Reads name-grouped SAM from stdin (directly from minimap2 --eqx), writes:
 *   - stdout: unmodified canonical SAM (for coordinate-sorted rna.bam)
 *   - --collated-out PATH: unmodified name-grouped SAM (for zero-collate oarfish)
 *   - --fusion-out PATH: fusion-safe SAM with SA:Z: CIGARs rewritten to exact peers'
 *     --eqx CIGARs (excluding ambiguous/mismatched split-read groups, matching
 *     fusion_input.py semantics with zero extra BAM pass)
 *   - --metrics-out PATH: JSON counters matching fusion_input.py
 */

#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *line;
    size_t len;
    int flag;
    char *rname;
    char *pos;
    char strand;
    int mapq;
    char *cigar;
    char *sa;     /* value after SA:Z: or NULL */
    int has_nm;
    long nm;
    char *rg;     /* value after RG:Z: or NULL */
    int is_secondary;
    int is_unmapped;
    int is_supp;
} SamRec;

typedef struct {
    char *rname;
    char *pos;
    char strand;
    char *cigar;
    int mapq;
    long nm;
} SaLink;

static void free_rec(SamRec *r) {
    free(r->line);
    free(r->rname);
    free(r->pos);
    free(r->cigar);
    free(r->sa);
    free(r->rg);
    memset(r, 0, sizeof(*r));
}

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

static int parse_sam_rec(const char *line, size_t len, SamRec *rec) {
    memset(rec, 0, sizeof(*rec));
    rec->line = xstrndup(line, len);
    rec->len = len;

    /* Walk tab-delimited columns without mutating rec->line */
    const char *p = line;
    const char *end = line + len;
    while (end > p && (end[-1] == '\n' || end[-1] == '\r')) {
        end--;
    }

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
            }
        }
        col++;
        if (!tab) break;
        p = tab + 1;
    }
    return col >= 11 ? 0 : -1;
}

static int same_rg(const SamRec *a, const SamRec *b) {
    if (!a->rg && !b->rg) return 1;
    if (!a->rg || !b->rg) return 0;
    return strcmp(a->rg, b->rg) == 0;
}

static int same_loc(const SamRec *a, const SamRec *b) {
    return a->strand == b->strand && strcmp(a->rname, b->rname) == 0 && strcmp(a->pos, b->pos) == 0;
}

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

/*
 * Rewrite SA:Z: for record idx using peers in group[0..n_grp-1].
 * Returns newly allocated rewritten SA value on success, or NULL if invalid/ambiguous.
 */
static char *rewrite_sa_for_record(SamRec *grp, size_t n_grp, size_t idx) {
    SamRec *me = &grp[idx];
    if (!me->sa || me->sa[0] == '\0') return NULL;

    /* Count expected peers (all other records in the subgroup) */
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
        /* Find unique peer in grp with matching (rname, pos, strand) and (mapq, nm) */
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

    if (ok && n_links != expected_peers) {
        ok = 0;
    }
    free(matched_peer);
    if (!ok) {
        free(out.buf);
        return NULL;
    }
    return out.buf;
}

static void write_record_with_new_sa(FILE *fp, const SamRec *rec, const char *new_sa) {
    /* Replace the SA:Z:... tag token inside rec->line without touching other columns/tags. */
    const char *line = rec->line;
    const char *sa_pos = strstr(line, "\tSA:Z:");
    if (!sa_pos) {
        fwrite(line, 1, rec->len, fp);
        return;
    }
    const char *val_start = sa_pos + 6; /* after "\tSA:Z:" */
    const char *val_end = val_start;
    while (*val_end && *val_end != '\t' && *val_end != '\n' && *val_end != '\r') {
        val_end++;
    }
    fwrite(line, 1, (size_t)(val_start - line), fp);
    fwrite(new_sa, 1, strlen(new_sa), fp);
    fwrite(val_end, 1, rec->len - (size_t)(val_end - line), fp);
}

typedef struct {
    uint64_t records;
    uint64_t split_records;
    uint64_t accepted_groups;
    uint64_t excluded_groups;
    uint64_t excluded_records;
    uint64_t updated_records;
} Metrics;

static void flush_qname_group(
    SamRec *recs,
    size_t n_recs,
    FILE *out_main,
    FILE *out_fusion,
    FILE *out_collated,
    Metrics *m
) {
    if (n_recs == 0) return;

    /* Always emit untouched canonical records to stdout and --collated-out */
    for (size_t i = 0; i < n_recs; i++) {
        m->records++;
        fwrite(recs[i].line, 1, recs[i].len, out_main);
        if (out_collated) {
            fwrite(recs[i].line, 1, recs[i].len, out_collated);
        }
    }

    if (!out_fusion) return;

    /* Fast path: no split/supplementary records at all */
    int any_split = 0;
    for (size_t i = 0; i < n_recs; i++) {
        if (!recs[i].is_secondary && !recs[i].is_unmapped && (recs[i].sa != NULL || recs[i].is_supp)) {
            any_split = 1;
            break;
        }
    }
    if (!any_split) {
        for (size_t i = 0; i < n_recs; i++) {
            fwrite(recs[i].line, 1, recs[i].len, out_fusion);
        }
        return;
    }

    /* Group by RG within this QNAME (matching fusion_input.py identity = (qname, RG)) */
    int *handled = (int *)calloc(n_recs, sizeof(int));
    int *excluded_rec = (int *)calloc(n_recs, sizeof(int));
    char **rewritten_sa = (char **)calloc(n_recs, sizeof(char *));
    if (!handled || !excluded_rec || !rewritten_sa) exit(2);

    for (size_t i = 0; i < n_recs; i++) {
        if (handled[i]) continue;
        /* Collect all records sharing RG with recs[i] */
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
                for (size_t k = 0; k < n_sub_all; k++) {
                    excluded_rec[sub_all[k]] = 1;
                }
                for (size_t k = 0; k < n_split; k++) free(tmp_rewrites[k]);
            } else {
                m->accepted_groups++;
                for (size_t k = 0; k < n_split; k++) {
                    rewritten_sa[split_orig_idx[k]] = tmp_rewrites[k];
                }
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

int main(int argc, char **argv) {
    const char *fusion_path = NULL;
    const char *collated_path = NULL;
    const char *metrics_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--fusion-out") == 0 && i + 1 < argc) {
            fusion_path = argv[++i];
        } else if (strcmp(argv[i], "--collated-out") == 0 && i + 1 < argc) {
            collated_path = argv[++i];
        } else if (strcmp(argv[i], "--metrics-out") == 0 && i + 1 < argc) {
            metrics_path = argv[++i];
        } else {
            fprintf(stderr, "Usage: %s [--fusion-out PATH] [--collated-out PATH] [--metrics-out PATH]\n", argv[0]);
            return 2;
        }
    }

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
    setvbuf(stdin, NULL, _IOFBF, 1 << 20);
    setvbuf(stdout, NULL, _IOFBF, 1 << 20);

    Metrics metrics = {0};
    char *line = NULL;
    size_t line_cap = 0;
    ssize_t nread;

    SamRec *group = NULL;
    size_t n_group = 0;
    size_t cap_group = 0;
    char *cur_qname = NULL;
    size_t cur_qlen = 0;

    while ((nread = getline(&line, &line_cap, stdin)) != -1) {
        if (nread == 0) continue;
        if (line[0] == '@') {
            fwrite(line, 1, (size_t)nread, stdout);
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
            flush_qname_group(group, n_group, stdout, out_fusion, out_collated, &metrics);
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
        flush_qname_group(group, n_group, stdout, out_fusion, out_collated, &metrics);
        for (size_t i = 0; i < n_group; i++) free_rec(&group[i]);
    }
    free(group);
    free(cur_qname);
    free(line);

    if (fflush(stdout) != 0) return 1;
    if (out_fusion && fclose(out_fusion) != 0) return 1;
    if (out_collated && fclose(out_collated) != 0) return 1;

    if (metrics_path) {
        FILE *mf = fopen(metrics_path, "wb");
        if (!mf) return 1;
        fprintf(
            mf,
            "{\"records\": %llu, \"split_records\": %llu, \"accepted_groups\": %llu, "
            "\"excluded_groups\": %llu, \"excluded_records\": %llu, \"updated_records\": %llu}\n",
            (unsigned long long)metrics.records,
            (unsigned long long)metrics.split_records,
            (unsigned long long)metrics.accepted_groups,
            (unsigned long long)metrics.excluded_groups,
            (unsigned long long)metrics.excluded_records,
            (unsigned long long)metrics.updated_records
        );
        fclose(mf);
    }
    return 0;
}
