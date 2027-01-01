/*
 * bam_reset_fastq.c — Single-pass C99 + htslib BAM/uBAM reset + FASTQ emitter + inline QC.
 *
 * Eliminates the 2-process uncompressed BAM pipe:
 *   samtools reset -O bam,level=0 --no-PG IN | samtools fastq -T MM,ML,Mm,Ml -
 *
 * Reads aligned or unaligned BAM/uBAM/CRAM from stdin ("-") or --input PATH with
 * multi-threaded BGZF decode (hts_set_threads), skips secondary/supplementary
 * alignments, reverse-complements reverse-mapped primary reads back to original
 * sequenced orientation (leaving SAMtags §1.7 MM/ML/Mm/Ml intact), writes FASTQ
 * with MM/ML header comments directly into a 4 MiB output buffer, and optionally
 * emits zero-extra-pass raw-read QC JSON (--qc-out: N50, mean length, GC%, mean Q,
 * 5mC tag rate, already-unaligned vs reset read counts).
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror bam_reset_fastq.c -lhts -o bam_reset_fastq
 */

#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <htslib/hts.h>
#include <htslib/sam.h>

static const char SEQ_FWD[17] = "=ACMGRSVTWYHKDBN";
static const char SEQ_COMP[17] = "=TGKCYSBAWRDMHVN";

typedef struct {
    uint64_t total_records;
    uint64_t total_primary_seen;
    uint64_t emitted_reads;
    uint64_t skipped_secondary;
    uint64_t skipped_supplementary;
    uint64_t skipped_stride;
    uint64_t already_unaligned_reads;
    uint64_t unmapped_reverse_reads;
    uint64_t reset_forward_reads;
    uint64_t reset_reverse_reads;
    uint64_t mod_metadata_reads;
    uint64_t mod_any_reads;
    uint64_t mod_5mc_reads;
    uint64_t total_bases;
    uint64_t gc_bases;
    uint64_t qual_sum;
    uint64_t qual_bases;
    uint32_t *lengths;
    size_t n_lengths;
    size_t cap_lengths;
} ResetQc;

/* Parse SAMtags §1.7 MM:Z:/Mm:Z: string to distinguish metadata, any mod call, and 5mC calls. */
static void classify_mm_string(const char *mm, int *has_metadata, int *has_any_call, int *has_5mc_call) {
    if (!mm || mm[0] == '\0') return;
    const char *p = mm;
    while (*p) {
        const char *semi = strchr(p, ';');
        size_t seg_len = semi ? (size_t)(semi - p) : strlen(p);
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

static void observe_bam_mod_tags(const bam1_t *b, ResetQc *qc) {
    int has_meta = 0, has_any = 0, has_5mc = 0;
    const uint8_t *mm = bam_aux_get(b, "MM");
    if (mm && (char)mm[0] == 'Z') {
        classify_mm_string(bam_aux2Z(mm), &has_meta, &has_any, &has_5mc);
    }
    const uint8_t *mm_old = bam_aux_get(b, "Mm");
    if (mm_old && (char)mm_old[0] == 'Z') {
        classify_mm_string(bam_aux2Z(mm_old), &has_meta, &has_any, &has_5mc);
    }
    if (has_meta) qc->mod_metadata_reads++;
    if (has_any) qc->mod_any_reads++;
    if (has_5mc) qc->mod_5mc_reads++;
}

static void qc_push_len(ResetQc *q, uint32_t rlen) {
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

static uint32_t qc_n50(ResetQc *q) {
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

static char U8_COMMA_STR[256][5];
static uint8_t U8_COMMA_LEN[256];
static int U8_LUT_READY = 0;

static void init_u8_comma_lut(void) {
    if (U8_LUT_READY) return;
    for (int v = 0; v < 256; v++) {
        int n = snprintf(U8_COMMA_STR[v], sizeof(U8_COMMA_STR[v]), ",%d", v);
        U8_COMMA_LEN[v] = (uint8_t)n;
    }
    U8_LUT_READY = 1;
}

static void write_aux_tag(FILE *out, const bam1_t *b, const char tag[2], char **aux_buf, size_t *aux_cap) {
    const uint8_t *aux = bam_aux_get(b, tag);
    if (!aux) return;
    char type = (char)aux[0];
    if (type == 'Z' || type == 'H') {
        const char *s = bam_aux2Z(aux);
        if (s) fprintf(out, "\t%c%c:%c:%s", tag[0], tag[1], type, s);
    } else if (type == 'B') {
        char subtype = (char)aux[1];
        uint32_t n = bam_auxB_len(aux);
        if (subtype == 'C') {
            /* Fast uint8 lookup-table pack for PacBio 5mC ML:B:C,... arrays (avoids ~1B fprintf calls). */
            size_t need = 8 + (size_t)n * 4;
            if (need > *aux_cap) {
                size_t nc = *aux_cap ? *aux_cap * 2 : 4096;
                while (nc < need) nc *= 2;
                char *nb = (char *)realloc(*aux_buf, nc);
                if (!nb) exit(2);
                *aux_buf = nb;
                *aux_cap = nc;
            }
            char *dst = *aux_buf;
            dst[0] = '\t';
            dst[1] = tag[0];
            dst[2] = tag[1];
            dst[3] = ':';
            dst[4] = 'B';
            dst[5] = ':';
            dst[6] = 'C';
            size_t pos = 7;
            const uint8_t *vals = aux + 6;
            for (uint32_t i = 0; i < n; i++) {
                uint8_t v = vals[i];
                uint8_t clen = U8_COMMA_LEN[v];
                memcpy(dst + pos, U8_COMMA_STR[v], clen);
                pos += clen;
            }
            fwrite(dst, 1, pos, out);
        } else {
            fprintf(out, "\t%c%c:B:%c", tag[0], tag[1], subtype);
            if (subtype == 'f') {
                for (uint32_t i = 0; i < n; i++) fprintf(out, ",%g", bam_auxB2f(aux, i));
            } else {
                for (uint32_t i = 0; i < n; i++) fprintf(out, ",%lld", (long long)bam_auxB2i(aux, i));
            }
        }
    } else if (type == 'i' || type == 'I' || type == 's' || type == 'S' || type == 'c' || type == 'C') {
        fprintf(out, "\t%c%c:i:%lld", tag[0], tag[1], (long long)bam_aux2i(aux));
    } else if (type == 'f' || type == 'd') {
        fprintf(out, "\t%c%c:f:%g", tag[0], tag[1], bam_aux2f(aux));
    } else if (type == 'A') {
        fprintf(out, "\t%c%c:A:%c", tag[0], tag[1], bam_aux2A(aux));
    }
}

static void advise_dontneed_path(const char *path) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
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

static int write_reset_qc_json(const char *path, ResetQc *q, char default_qual, int stride, int offset) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint32_t n50 = qc_n50(q);
    double mean_len = q->emitted_reads ? (double)q->total_bases / (double)q->emitted_reads : 0.0;
    double gc_frac = q->total_bases ? (double)q->gc_bases / (double)q->total_bases : 0.0;
    double mean_q = q->qual_bases ? (double)q->qual_sum / (double)q->qual_bases : 0.0;
    double mod_any_rate = q->emitted_reads ? (double)q->mod_any_reads / (double)q->emitted_reads : 0.0;
    double mod_rate = q->emitted_reads ? (double)q->mod_5mc_reads / (double)q->emitted_reads : 0.0;
    fprintf(
        fp,
        "{\n"
        "  \"schema\": \"magnetar.inline_qc.v1\",\n"
        "  \"tool\": \"bam_reset_fastq\",\n"
        "  \"io_mode\": \"htslib\",\n"
        "  \"default_qual\": \"%c\",\n"
        "  \"stride\": %d,\n"
        "  \"offset\": %d,\n"
        "  \"records\": %llu,\n"
        "  \"total_primary_seen\": %llu,\n"
        "  \"primary_reads\": %llu,\n"
        "  \"emitted_reads\": %llu,\n"
        "  \"skipped_secondary\": %llu,\n"
        "  \"skipped_supplementary\": %llu,\n"
        "  \"skipped_stride\": %llu,\n"
        "  \"already_unaligned_reads\": %llu,\n"
        "  \"unmapped_reverse_reads\": %llu,\n"
        "  \"reset_forward_reads\": %llu,\n"
        "  \"reset_reverse_reads\": %llu,\n"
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
        "  \"mod_5mc_rate\": %.6f\n"
        "}\n",
        default_qual,
        stride,
        offset,
        (unsigned long long)q->total_records,
        (unsigned long long)q->total_primary_seen,
        (unsigned long long)q->emitted_reads,
        (unsigned long long)q->emitted_reads,
        (unsigned long long)q->skipped_secondary,
        (unsigned long long)q->skipped_supplementary,
        (unsigned long long)q->skipped_stride,
        (unsigned long long)q->already_unaligned_reads,
        (unsigned long long)q->unmapped_reverse_reads,
        (unsigned long long)q->reset_forward_reads,
        (unsigned long long)q->reset_reverse_reads,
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
        mod_rate
    );
    return fclose(fp);
}

int main(int argc, char **argv) {
    const char *input_path = "-";
    const char *output_path = "-";
    const char *qc_path = NULL;
    char default_qual = 'B'; /* Match samtools fastq missing-QUAL policy (Phred 33 -> 'B'). */
    int threads = 4;
    int emit_aux = 1;
    int stride = 1;
    int offset = 0;

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "--input") == 0 || strcmp(argv[i], "-i") == 0) && i + 1 < argc) {
            input_path = argv[++i];
        } else if ((strcmp(argv[i], "--output") == 0 || strcmp(argv[i], "-o") == 0) && i + 1 < argc) {
            output_path = argv[++i];
        } else if (strcmp(argv[i], "--qc-out") == 0 && i + 1 < argc) {
            qc_path = argv[++i];
        } else if ((strcmp(argv[i], "--threads") == 0 || strcmp(argv[i], "-@") == 0) && i + 1 < argc) {
            threads = atoi(argv[++i]);
            if (threads < 1) threads = 1;
        } else if ((strcmp(argv[i], "--stride") == 0 || strcmp(argv[i], "--offset") == 0) && i + 1 < argc) {
            int *target = strcmp(argv[i], "--stride") == 0 ? &stride : &offset;
            const char *arg = argv[++i];
            char *end = NULL;
            long value = strtol(arg, &end, 10);
            if (end == arg || *end || value < 0 || value > 4) {
                fprintf(stderr, "bam_reset_fastq: invalid partition parameters\n");
                return 2;
            }
            *target = (int)value;
        } else if (strcmp(argv[i], "--no-aux") == 0) {
            emit_aux = 0;
        } else if (strcmp(argv[i], "--default-qual") == 0 && i + 1 < argc) {
            const char *dq = argv[++i];
            if (strlen(dq) != 1 || (unsigned char)dq[0] < 33 || (unsigned char)dq[0] > 126) {
                fprintf(stderr, "bam_reset_fastq: --default-qual must be a single printable ASCII Phred char (33..126)\n");
                return 2;
            }
            default_qual = dq[0];
        } else if (strcmp(argv[i], "--print-mode") == 0) {
            puts("htslib");
            return 0;
        } else {
            fprintf(
                stderr,
                "Usage: %s [--input PATH|-] [--output PATH|-] [--qc-out PATH] [--threads N] [--stride N --offset K] [--no-aux] [--default-qual CHAR]\n",
                argv[0]
            );
            return 2;
        }
    }

    if (stride < 1 || offset < 0 || offset >= stride) {
        fprintf(
            stderr,
            "bam_reset_fastq: invalid partition parameters --stride %d --offset %d (require stride >= 1 and 0 <= offset < stride)\n",
            stride,
            offset
        );
        return 2;
    }

    samFile *in = sam_open(input_path, "r");
    if (!in) {
        fprintf(stderr, "bam_reset_fastq: cannot open input %s: %s\n", input_path, strerror(errno));
        return 1;
    }
    if (threads > 1) hts_set_threads(in, threads);

    sam_hdr_t *hdr = sam_hdr_read(in);
    if (!hdr) {
        fprintf(stderr, "bam_reset_fastq: failed to read BAM/SAM header\n");
        sam_close(in);
        return 1;
    }

    FILE *out = stdout;
    if (strcmp(output_path, "-") != 0) {
        out = fopen(output_path, "wb");
        if (!out) {
            fprintf(stderr, "bam_reset_fastq: cannot open output %s: %s\n", output_path, strerror(errno));
            sam_hdr_destroy(hdr);
            sam_close(in);
            return 1;
        }
    }
    setvbuf(out, NULL, _IOFBF, 4 << 20);

    ResetQc qc = {0};
    bam1_t *b = bam_init1();
    if (!b) return 2;

    init_u8_comma_lut();
    char *seq_buf = NULL;
    char *qual_buf = NULL;
    char *aux_buf = NULL;
    size_t buf_cap = 0;
    size_t aux_cap = 0;

    int rc;
    while ((rc = sam_read1(in, hdr, b)) >= 0) {
        qc.total_records++;
        uint16_t flag = b->core.flag;
        if (flag & BAM_FSECONDARY) {
            qc.skipped_secondary++;
            continue;
        }
        if (flag & BAM_FSUPPLEMENTARY) {
            qc.skipped_supplementary++;
            continue;
        }
        if (stride > 1 && (flag & BAM_FPAIRED)) {
            fprintf(stderr, "bam_reset_fastq: paired reads cannot be split by stride\n");
            return 1;
        }
        uint64_t primary_idx = qc.total_primary_seen++;
        if (stride > 1 && (primary_idx % (uint64_t)stride) != (uint64_t)offset) {
            qc.skipped_stride++;
            continue;
        }

        int unmapped = (flag & BAM_FUNMAP) != 0;
        /* Per SAMv1 spec, 0x10 defines stored SEQ/QUAL orientation even for unmapped records (FLAG 20). */
        int reverse = (flag & BAM_FREVERSE) != 0;
        if (unmapped) {
            qc.already_unaligned_reads++;
            if (reverse) qc.unmapped_reverse_reads++;
        } else if (reverse) {
            qc.reset_reverse_reads++;
        } else {
            qc.reset_forward_reads++;
        }
        qc.emitted_reads++;

        int32_t l_qseq = b->core.l_qseq;
        size_t need = (size_t)(l_qseq > 0 ? l_qseq : 0) + 1;
        if (need > buf_cap) {
            size_t nc = buf_cap ? buf_cap * 2 : 65536;
            while (nc < need) nc *= 2;
            seq_buf = (char *)realloc(seq_buf, nc);
            qual_buf = (char *)realloc(qual_buf, nc);
            if (!seq_buf || !qual_buf) return 2;
            buf_cap = nc;
        }

        const uint8_t *seq = bam_get_seq(b);
        const uint8_t *qual = bam_get_qual(b);
        int has_qual = (l_qseq > 0 && qual[0] != 0xff);
        uint64_t gc = 0;
        uint64_t qsum = 0;

        if (reverse) {
            for (int32_t i = 0; i < l_qseq; i++) {
                int32_t src_i = l_qseq - 1 - i;
                uint8_t code = bam_seqi(seq, src_i);
                seq_buf[i] = SEQ_COMP[code];
                if (code == 2 || code == 4) gc++;
                if (has_qual) {
                    uint8_t qv = qual[src_i];
                    qsum += qv;
                    qual_buf[i] = (char)(qv + 33);
                } else {
                    qual_buf[i] = default_qual;
                }
            }
        } else {
            for (int32_t i = 0; i < l_qseq; i++) {
                uint8_t code = bam_seqi(seq, i);
                seq_buf[i] = SEQ_FWD[code];
                if (code == 2 || code == 4) gc++;
                if (has_qual) {
                    uint8_t qv = qual[i];
                    qsum += qv;
                    qual_buf[i] = (char)(qv + 33);
                } else {
                    qual_buf[i] = default_qual;
                }
            }
        }
        seq_buf[l_qseq] = '\0';
        qual_buf[l_qseq] = '\0';

        if (l_qseq > 0) {
            qc.total_bases += (uint64_t)l_qseq;
            qc.gc_bases += gc;
            if (qc_path) qc_push_len(&qc, (uint32_t)l_qseq);
            if (has_qual) {
                qc.qual_sum += qsum;
                qc.qual_bases += (uint64_t)l_qseq;
            }
        }
        observe_bam_mod_tags(b, &qc);

        /* Emit @QNAME + preserved base-modification tags (matching samtools fastq -T MM,ML,Mm,Ml) */
        fputc('@', out);
        fputs(bam_get_qname(b), out);
        if (emit_aux) {
            write_aux_tag(out, b, "MM", &aux_buf, &aux_cap);
            write_aux_tag(out, b, "ML", &aux_buf, &aux_cap);
            write_aux_tag(out, b, "Mm", &aux_buf, &aux_cap);
            write_aux_tag(out, b, "Ml", &aux_buf, &aux_cap);
        }
        fputc('\n', out);
        fwrite(seq_buf, 1, (size_t)l_qseq, out);
        fwrite("\n+\n", 1, 3, out);
        fwrite(qual_buf, 1, (size_t)l_qseq, out);
        fputc('\n', out);
    }

    bam_destroy1(b);
    free(seq_buf);
    free(qual_buf);
    free(aux_buf);
    sam_hdr_destroy(hdr);
    sam_close(in);
    advise_dontneed_path(input_path);

    if (rc < -1) {
        fprintf(stderr, "bam_reset_fastq: truncated or malformed BAM/SAM input\n");
        if (out != stdout) fclose(out);
        free(qc.lengths);
        return 1;
    }
    if (fflush(out) != 0 || (out != stdout && fclose(out) != 0)) {
        fprintf(stderr, "bam_reset_fastq: write error: %s\n", strerror(errno));
        free(qc.lengths);
        return 1;
    }
    advise_dontneed_path(output_path);
    if (qc_path && write_reset_qc_json(qc_path, &qc, default_qual, stride, offset) != 0) {
        fprintf(stderr, "bam_reset_fastq: failed writing QC JSON %s\n", qc_path);
        free(qc.lengths);
        return 1;
    }
    free(qc.lengths);
    return 0;
}
