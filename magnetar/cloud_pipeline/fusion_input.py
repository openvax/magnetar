"""Build a fusion-only BAM with exact supplementary CIGARs from the same alignments."""

from __future__ import annotations

import importlib
import json
import sys
from collections import Counter, defaultdict


def parse_link(link):
    fields = link.split(",")
    if len(fields) != 6 or not fields[3]:
        raise ValueError("Malformed SA entry")
    return fields


def rewrite_links(links, alignments):
    """Require each compact SA entry to have exactly one observed matching partner."""
    result = []
    for link in links.rstrip(";").split(";"):
        fields = parse_link(link)
        key = tuple(fields[:3])
        partners = alignments.get(key, ())
        if len(partners) != 1:
            raise ValueError("Missing or ambiguous supplementary alignment")
        cigar, mapq, nm = partners[0]
        if not cigar or "M" in cigar or (mapq, nm) != (int(fields[4]), int(fields[5])):
            raise ValueError("Inconsistent supplementary alignment or non-EQX CIGAR")
        fields[3] = cigar
        result.append(",".join(fields) + ";")
    return "".join(result)


def convert(source, target, threads):
    pysam = importlib.import_module("pysam")

    def identity(record):
        return record.query_name, record.get_tag("RG") if record.has_tag("RG") else None

    def location(record):
        return record.reference_name, str(record.reference_start + 1), "-" if record.is_reverse else "+"

    evidence = defaultdict(lambda: defaultdict(list))
    tags = defaultdict(list)
    metrics = Counter()
    # Retain metadata only for split reads. Do not retain sequences.
    with pysam.AlignmentFile(source, "rb", threads=threads) as reader:
        for record in reader:
            if record.is_secondary or record.is_unmapped:
                continue
            if not (record.has_tag("SA") or record.is_supplementary):
                continue
            metrics["split_records"] += 1
            tags[identity(record)].append(
                (location(record), record.get_tag("SA") if record.has_tag("SA") else "", record.is_supplementary)
            )
            evidence[identity(record)][location(record)].append(
                (record.cigarstring, record.mapping_quality, record.get_tag("NM"))
            )

    updates = {}
    excluded = set()
    for name, entries in tags.items():
        matches = evidence[name]
        rewrites = {}
        try:
            if len(matches) != len(entries) or sum(not supplementary for _, _, supplementary in entries) != 1:
                raise ValueError("Ambiguous group")
            for here, links, _ in entries:
                peers = {key: value for key, value in matches.items() if key != here}
                destinations = [tuple(parse_link(link)[:3]) for link in links.rstrip(";").split(";")]
                if len(destinations) != len(peers) or set(destinations) != set(peers):
                    raise ValueError("Missing or repeated peer")
                rewrites[here] = rewrite_links(links, peers)
        except ValueError:
            # Exclude the entire group from the fusion-only copy, never fabricate a match.
            excluded.add(name)
        else:
            updates[name] = rewrites
    if tags and not updates:
        raise ValueError("No usable split-read groups")
    metrics["excluded_groups"] = len(excluded)
    metrics["accepted_groups"] = len(updates)
    with (
        pysam.AlignmentFile(source, "rb", threads=threads) as reader,
        pysam.AlignmentFile(target, "wb", template=reader, threads=threads) as writer,
    ):
        for record in reader:
            metrics["records"] += 1
            if identity(record) in excluded:
                metrics["excluded_records"] += 1
                continue
            if record.has_tag("SA") and not (record.is_unmapped or record.is_secondary):
                links = record.get_tag("SA")
                full = updates[identity(record)][location(record)]
                if full != links:
                    metrics["updated_records"] += 1
                    record.set_tag("SA", full)
            writer.write(record)
    return dict(metrics)


if __name__ == "__main__":
    print(json.dumps(convert(sys.argv[1], sys.argv[2], int(sys.argv[3]))))
