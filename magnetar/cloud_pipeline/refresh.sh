#!/usr/bin/env bash
set -euo pipefail
TOOLS_DIR="${MAGNETAR_TOOLS_DIR:-/opt/magnetar-tools}"
VENV_DIR="${MAGNETAR_VENV_DIR:-/opt/magnetar-venv}"
PREBAKED_DIR="${MAGNETAR_PREBAKED_DIR:-/opt/magnetar-prebaked}"
HERE="${MAGNETAR_BAKE_ASSET_DIR}"
export PYENSEMBL_CACHE_DIR="$PREBAKED_DIR/cache/pyensembl"
export MHCFLURRY_DATA_DIR="$PREBAKED_DIR/cache/mhcflurry"
export VAXRANK_REF_PEPTIDES_DIR="$PREBAKED_DIR/cache/vaxrank"
export PATH="$VENV_DIR/bin:$TOOLS_DIR/tools/bin:$HOME/.local/bin:/usr/local/bin:$PATH"

echo "[1/5] Upgrading /opt/magnetar-venv to pinned Magnetar worker stack..."
specs="$("$VENV_DIR/bin/python" "$HERE/worker_image.py" requirements)"
mapfile -t PIP_PKGS <<< "$specs"
if command -v uv >/dev/null 2>&1; then
  sudo -E uv pip install --python "$VENV_DIR/bin/python" --upgrade "${PIP_PKGS[@]}"
else
  sudo -E "$VENV_DIR/bin/pip" install --upgrade "${PIP_PKGS[@]}"
fi

echo "[2/5] Installing SHA256-verified LongPhase v2.1.2 & recompiling native C99+htslib binaries..."
LONGPHASE_VERSION="2.1.2"
LONGPHASE_URL="https://github.com/twolinin/longphase/releases/download/v${LONGPHASE_VERSION}/longphase_linux-x64.tar.xz"
LONGPHASE_SHA256="02fd88966d7d8e1a21a05e75bf135cdb1670c463c1700b16d06f9d2f69db89f1"
INC_DIR="$TOOLS_DIR/tools/include"
LIB_DIR="$TOOLS_DIR/tools/lib"
BIN_DIR="$TOOLS_DIR/tools/bin"
tmp_lp="/tmp/prebake-longphase"
rm -rf "$tmp_lp"
mkdir -p "$tmp_lp"
curl -fsSL --retry 3 "$LONGPHASE_URL" -o "$tmp_lp/longphase.tar.xz"
echo "${LONGPHASE_SHA256}  $tmp_lp/longphase.tar.xz" | sha256sum -c -
tar -xJf "$tmp_lp/longphase.tar.xz" -C "$tmp_lp"
sudo install -m 0755 "$tmp_lp/longphase_linux-x64" "$BIN_DIR/longphase"
rm -rf "$tmp_lp"
lp_phase_help="$("$BIN_DIR/longphase" phase --help 2>&1 || true)"
echo "$lp_phase_help" | grep -q -- "--indels"
lp_ht_help="$("$BIN_DIR/longphase" haplotag --help 2>&1 || true)"
echo "$lp_ht_help" | grep -q -- "--tagSupplementary"
echo "Verified longphase v${LONGPHASE_VERSION} (--indels & --tagSupplementary present)"
ISOBATH_VERSION="0.5.0"
ISOBATH_URL="https://github.com/COMBINE-lab/isobath/releases/download/v${ISOBATH_VERSION}/isobath-cli-x86_64-unknown-linux-musl.tar.xz"
ISOBATH_SHA256="7e1fa89f6883f7e9b964e52856d1e99ab0b3b1fa01349652d76a211d4f7875e7"
if ! "$BIN_DIR/isobath" --version 2>/dev/null | grep -q "${ISOBATH_VERSION}"; then
  tmp_ib="/tmp/prebake-isobath"
  rm -rf "$tmp_ib"
  mkdir -p "$tmp_ib"
  curl -fsSL --retry 3 "$ISOBATH_URL" -o "$tmp_ib/isobath.tar.xz"
  echo "${ISOBATH_SHA256}  $tmp_ib/isobath.tar.xz" | sha256sum -c -
  tar -xJf "$tmp_ib/isobath.tar.xz" -C "$tmp_ib"
  sudo install -m 0755 "$tmp_ib/isobath-cli-x86_64-unknown-linux-musl/isobath" "$BIN_DIR/isobath"
  rm -rf "$tmp_ib"
fi
echo "Verified $("$BIN_DIR/isobath" --version)"
curl -fsSL --retry 3 "$IMGTHLA_NUC_URL" -o /tmp/hla_nuc.fasta
echo "${IMGTHLA_NUC_SHA256}  /tmp/hla_nuc.fasta" | sha256sum -c -
sudo install -m 0644 /tmp/hla_nuc.fasta "$PREBAKED_DIR/hla_nuc.fasta"
rm -f /tmp/hla_nuc.fasta
echo "Verified IPD-IMGT/HLA ${IMGTHLA_RELEASE} hla_nuc.fasta installed"
if [[ ! -f "$INC_DIR/htslib/sam.h" ]]; then
  sudo apt-get update -qq
  sudo apt-get install -y -q libhts-dev
  INC_DIR="/usr/include"
  LIB_DIR="/usr/lib/x86_64-linux-gnu"
fi
compile_hts() {
  local src="$1"
  local dst="$2"
  local extra_def="${3:-}"
  sudo gcc -std=c99 -O3 -Wall -Wextra -Werror $extra_def \
    -I"$INC_DIR" "$src" \
    -L"$LIB_DIR" -Wl,-rpath,"$LIB_DIR" -lhts -lm \
    -o "$dst"
  sudo chmod 0755 "$dst"
  local mode
  mode="$("$dst" --print-mode)"
  echo "Verified $(basename "$dst"): mode=$mode"
  test "$mode" = "htslib"
}
compile_hts "$HERE/sa_stream_fix.c" "$BIN_DIR/sa_stream_fix" "-DUSE_HTSLIB"
compile_hts "$HERE/bam_reset_fastq.c" "$BIN_DIR/bam_reset_fastq" ""
compile_hts "$HERE/align_profile_scan.c" "$BIN_DIR/align_profile_scan" ""

echo "[3/5] Pre-warming vaxrank persisted mmap reference proteome caches..."
sudo rm -rf "$VAXRANK_REF_PEPTIDES_DIR"
sudo mkdir -p "$VAXRANK_REF_PEPTIDES_DIR"
sudo chmod 1777 "$VAXRANK_REF_PEPTIDES_DIR"
"$VENV_DIR/bin/python" -c "
import parakeet, vaxrank
from pathlib import Path
from pyensembl import EnsemblRelease
from vaxrank.cli.arg_parser import make_vaxrank_arg_parser
from vaxrank.reference_proteome import prebake_reference_proteome
assert make_vaxrank_arg_parser() is not None, 'vaxrank CLI parser failed to initialize'
g = EnsemblRelease(115, species='homo_sapiens')
summary = prebake_reference_proteome(g, include_cta=True, force=True)
src_dir = Path(summary['source_proteome_dir'])
assert src_dir.is_dir() and summary['total_bytes'] > 0, f'Failed to persist source proteome cache: {summary}'
cta_p = summary.get('cta_cache_path')
assert cta_p and Path(cta_p).is_file(), f'Failed to persist CTA cache: {summary}'
print(f'Verified vaxrank {vaxrank.__version__} mmap proteome caches & CLI parser: {summary}')
"
"$VENV_DIR/bin/vaxrank" --help >/dev/null

echo "[4/5] Building validated coding.bed, junctions.bed, transcript_to_gene.tsv, and genes_spans.bed..."
sudo "$VENV_DIR/bin/python" "$HERE/worker_image.py" annotations "$PREBAKED_DIR"
if [[ -f "$PREBAKED_DIR/transcripts.fa" && -x "$TOOLS_DIR/tools/bin/spearfish" ]]; then
  need_sfi=1
  if [[ -s "$PREBAKED_DIR/transcripts.sfi" && -f "$PREBAKED_DIR/bundle-identity.json" ]]; then
    if "$VENV_DIR/bin/python" - "$PREBAKED_DIR" "$TOOLS_DIR/tools/bin/spearfish" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
prebaked, sf_bin = Path(sys.argv[1]), sys.argv[2]
try:
    ident = json.loads((prebaked / "bundle-identity.json").read_text(encoding="utf-8"))
    sfi = ident.get("spearfish_index") or {}
    h = hashlib.sha256()
    with (prebaked / "transcripts.fa").open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    tx_sha = "sha256:" + h.hexdigest()
    sf_ver = subprocess.check_output([sf_bin, "--version"], text=True, stderr=subprocess.STDOUT).strip().splitlines()[0]
    ok = (
        sfi.get("transcriptome_sha256") == tx_sha
        and sfi.get("spearfish_version") == sf_ver
        and int(sfi.get("size") or 0) == (prebaked / "transcripts.sfi").stat().st_size
    )
    raise SystemExit(0 if ok else 1)
except Exception:
    raise SystemExit(1)
PY
    then
      echo "Reusing verified prebaked spearfish transcriptome index ($PREBAKED_DIR/transcripts.sfi)."
      need_sfi=0
    fi
  fi
  if [[ "$need_sfi" == "1" ]]; then
    echo "Building prebaked spearfish transcriptome index ($PREBAKED_DIR/transcripts.sfi)..."
    sudo "$TOOLS_DIR/tools/bin/spearfish" index "$PREBAKED_DIR/transcripts.fa" -o "$PREBAKED_DIR/transcripts.sfi" -t "$(nproc)"
  fi
fi

echo "[5/5] Writing verified bundle-identity.json and fixing permissions..."
"$VENV_DIR/bin/python" "$HERE/worker_image.py" refresh "$PREBAKED_DIR" "$TOOLS_DIR" "$PARABRICKS_REF" > "$HERE/bundle-identity.json"
sudo install -m 0644 "$HERE/bundle-identity.json" "$PREBAKED_DIR/bundle-identity.json"
echo "Installed verified bundle-identity.json: $PREBAKED_DIR/bundle-identity.json"
sudo chmod -R a+rX "$TOOLS_DIR" "$VENV_DIR" "$PREBAKED_DIR"
sudo chmod 1777 "$VAXRANK_REF_PEPTIDES_DIR"
echo "Incremental Magnetar stack refresh complete."
