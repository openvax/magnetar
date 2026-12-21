#!/usr/bin/env bash
# Pre-bake a GCE NativeEnvironment image for sub-1-hour COLO829 runs.
#
# Installs into /opt/magnetar-{tools,venv,prebaked} so private-subnet workers
# boot in <20s with zero runtime apt/conda/pip/Ensembl/reference downloads:
#   - Micromamba bioinformatics tools (linux-64.txt)
#   - Isolated Python venv with runplz==5.21.0, vaxrank==3.140.1, isovar==2.19.0,
#     topiary==6.27.0, varcode==15.8.0, mhcflurry==2.5.45, mhctools==4.36.0,
#     orfdata==0.72.0, pirlygenes==6.5.3
#   - Pre-downloaded MHCflurry models, PyEnsembl GRCh38 release 115 SQLite DB,
#     and compact VXKMER01 reference k-mer index
#   - Optional GRCh38 reference FASTA + .fai + minimap2 .mmi (map-hifi & splice-hq)
#     + pbfusion genes.bin cache (when REF_GCS_URI and GTF_GCS_URI are provided)
#   - Optional pre-pulled Clara Parabricks 4.6.0-1 container image (PULL_PARABRICKS=1)
set -euo pipefail
export PATH="$PATH:/snap/bin:/usr/local/bin"
if [[ -n "${BAKE_DIAG_GCS_URI:-}" ]]; then
  exec >>/tmp/prebake.log 2>&1
  trap 'rc=$?; if [[ $rc -ne 0 ]]; then if command -v gcloud >/dev/null 2>&1; then gcloud storage cp /tmp/prebake.log "$BAKE_DIAG_GCS_URI" >/dev/null 2>&1 || true; elif [[ -x "${VENV_DIR:-/opt/magnetar-venv}/bin/python" ]]; then "${VENV_DIR:-/opt/magnetar-venv}/bin/python" -c "from pathlib import Path; from runplz import storage; storage.ref(\"$BAKE_DIAG_GCS_URI\", kind=\"file\").write_bytes(Path(\"/tmp/prebake.log\").read_bytes())" >/dev/null 2>&1 || true; fi; fi; rm -rf "${MAGNETAR_BAKE_ASSET_DIR:-}"' EXIT
fi

HERE="${MAGNETAR_BAKE_ASSET_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TOOLS_DIR="${MAGNETAR_TOOLS_DIR:-/opt/magnetar-tools}"
VENV_DIR="${MAGNETAR_VENV_DIR:-/opt/magnetar-venv}"
PREBAKED_DIR="${MAGNETAR_PREBAKED_DIR:-/opt/magnetar-prebaked}"
PULL_PARABRICKS="${PULL_PARABRICKS:-1}"
VAXRANK_PIP_SPEC="${VAXRANK_PIP_SPEC:-vaxrank==3.140.1}"
PARABRICKS_REF="nvcr.io/nvidia/clara/clara-parabricks:4.6.0-1@sha256:d0761eb4b9921bc046c53520287316d545eb79feaeb8f22387e9bb5734650447"

export DEBIAN_FRONTEND=noninteractive
for _i in $(seq 1 60); do
  if ! sudo fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; then
    break
  fi
  sleep 5
done
sudo dpkg --configure -a >/dev/null 2>&1 || true
sudo apt-get update -qq
sudo apt-get install -y -q curl gpg git mdadm rsync build-essential python3-venv python3-dev libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0 fonts-dejavu-core
sudo mkdir -p "$TOOLS_DIR" "$VENV_DIR" "$PREBAKED_DIR/cache/pyensembl" "$PREBAKED_DIR/cache/mhcflurry" "$PREBAKED_DIR/cache/vaxrank"
sudo chown -R "$(id -un):$(id -gn)" "$TOOLS_DIR" "$VENV_DIR" "$PREBAKED_DIR"

# 1. Bioinformatics CLI tools (pinned conda-lock).
bash "$HERE/bootstrap.sh" "$TOOLS_DIR" "$HERE/linux-64.txt"
export PATH="$TOOLS_DIR/tools/bin:$PATH"

# 2. Pre-baked Python 3.12 venv (explicitly use system /usr/bin/python3, never conda's Python 3.14).
/usr/bin/python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/pip" install --upgrade -q pip
"$VENV_DIR/bin/pip" install -q \
  runplz==5.21.0 \
  google-crc32c==1.9.1 \
  "$VAXRANK_PIP_SPEC" \
  isovar==2.19.0 \
  topiary==6.27.0 \
  varcode==15.8.0 \
  pyensembl==2.47.0 \
  mhcflurry==2.5.45 \
  mhctools==4.36.0 \
  orfdata==0.72.0 \
  pirlygenes==6.5.3

# 3. Warm MHCflurry weights + Ensembl 115 SQLite + VXKMER01 compact k-mer indexes in shared paths.
export PYENSEMBL_CACHE_DIR="$PREBAKED_DIR/cache/pyensembl"
export MHCFLURRY_DATA_DIR="$PREBAKED_DIR/cache/mhcflurry"
export VAXRANK_REF_PEPTIDES_DIR="$PREBAKED_DIR/cache/vaxrank"
"$VENV_DIR/bin/mhcflurry-downloads" fetch models_class1_presentation
"$VENV_DIR/bin/pyensembl" install --release 115 --species homo_sapiens
"$VENV_DIR/bin/python" -c "
from pyensembl import EnsemblRelease
from vaxrank.reference_proteome import ReferenceProteome
g = EnsemblRelease(115, species='homo_sapiens')
rp = ReferenceProteome.from_genome(g)
assert rp.contains('SIINFEKL') is not None
rp_cta = ReferenceProteome.from_genome(g, exclude_cta_genes=True)
assert rp_cta.contains('SIINFEKL') is not None
print('Pre-baked VXKMER01 full + CTA-excluded reference proteome caches verified.')
"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  "$VENV_DIR/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable in prebaked venv'; print('CUDA torch verified:', torch.cuda.get_device_name(0))"
fi

fetch_gcs() {
  if command -v gcloud >/dev/null 2>&1; then
    gcloud storage cp "$1" "$2"
  else
    "$VENV_DIR/bin/python" -c "from pathlib import Path; from runplz import storage; storage.ref('$1', kind='file').materialize(Path('$2'))"
  fi
}

# 4. Pre-bake GRCh38 reference FASTA (preserving full GDC GRCh38.d1.vd1 decoys+viruses),
# .fai, minimap2 .mmi indexes, compatible GENCODE v49 GTF + pbfusion cache, and transcriptome.
if [[ -n "${REF_GCS_URI:-}" ]]; then
  fetch_gcs "$REF_GCS_URI" "$PREBAKED_DIR/source.fa"
  samtools faidx "$PREBAKED_DIR/source.fa"
  python3 - "$PREBAKED_DIR/source.fa" "$PREBAKED_DIR/ref.fa" <<'PY'
import re, shutil, subprocess, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
contigs = [line.split()[0] for line in Path(str(src) + ".fai").read_text().splitlines()]
if not any(c.endswith("_alt") for c in contigs):
    # No-ALT genome (e.g. NCI GDC GRCh38.d1.vd1 with hs38d1 decoys and viruses): keep 100% intact.
    shutil.move(str(src), str(dst))
    shutil.move(str(src) + ".fai", str(dst) + ".fai")
    print(f"Preserved full no-alt reference ({len(contigs)} contigs, including decoys/viruses).")
else:
    selected = [
        c for c in contigs
        if re.fullmatch(r"chr([0-9]+|X|Y|M)(_.*_random)?", c)
        or (c.startswith("chrUn_") and not c.endswith("_decoy"))
    ]
    assert len(selected) == 194, f"Unexpected contig count: {len(selected)}"
    with open(dst, "wb") as out:
        subprocess.run(["samtools", "faidx", str(src), *selected], stdout=out, check=True)
    src.unlink(missing_ok=True)
    Path(str(src) + ".fai").unlink(missing_ok=True)
PY
  if [[ ! -f "$PREBAKED_DIR/ref.fa.fai" ]]; then
    samtools faidx "$PREBAKED_DIR/ref.fa"
  fi
  minimap2 -t "$(nproc)" -x map-hifi -d "$PREBAKED_DIR/ref.map-hifi.mmi" "$PREBAKED_DIR/ref.fa"
  minimap2 -t "$(nproc)" -x splice:hq -d "$PREBAKED_DIR/ref.splice-hq.mmi" "$PREBAKED_DIR/ref.fa"
fi

if [[ -n "${GTF_GCS_URI:-}" ]]; then
  fetch_gcs "$GTF_GCS_URI" "$PREBAKED_DIR/genes.gtf"
  if [[ -f "$PREBAKED_DIR/ref.fa.fai" ]]; then
    python3 - "$PREBAKED_DIR/ref.fa.fai" "$PREBAKED_DIR/genes.gtf" <<'PY'
import sys
from pathlib import Path
ref_contigs = {line.split()[0] for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()}
gtf_contigs = set()
with open(sys.argv[2], encoding="utf-8") as fh:
    for line in fh:
        if not line.startswith("#"):
            gtf_contigs.add(line.split("\t", 1)[0])
missing = sorted(gtf_contigs - ref_contigs)
assert not missing, f"GTF contigs missing from reference FASTA: {missing[:10]}"
print(f"Verified GTF/FASTA compatibility: all {len(gtf_contigs)} GTF contigs present in reference.")
PY
  fi
  pbfusion gff-cache --gtf "$PREBAKED_DIR/genes.gtf" --gtf-out "$PREBAKED_DIR/genes.bin"
fi

if [[ -n "${TRANSCRIPTS_GCS_URI:-}" ]]; then
  fetch_gcs "$TRANSCRIPTS_GCS_URI" "$PREBAKED_DIR/transcripts.fa"
  samtools faidx "$PREBAKED_DIR/transcripts.fa"
  if [[ -f "$PREBAKED_DIR/genes.gtf" ]]; then
    python3 - "$PREBAKED_DIR/genes.gtf" "$PREBAKED_DIR/transcripts.fa.fai" <<'PY'
import re, sys
from pathlib import Path
tx_re = re.compile(r'transcript_id "([^"]+)"')
gtf_tx = set()
with open(sys.argv[1], encoding="utf-8") as fh:
    for line in fh:
        if not line.startswith("#"):
            fields = line.split("\t")
            if len(fields) >= 9 and fields[2] == "transcript":
                m = tx_re.search(fields[8])
                if m:
                    gtf_tx.add(m.group(1))
fa_tx = {line.split("\t", 1)[0].split("|", 1)[0] for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()}
assert gtf_tx == fa_tx, f"Transcriptome/GTF mismatch: gtf_only={len(gtf_tx - fa_tx)}, fa_only={len(fa_tx - gtf_tx)}"
print(f"Verified 1:1 GTF/transcriptome parity: {len(fa_tx)} transcripts.")
PY
  fi
fi

# 5. Pre-pull Parabricks 4.6 image + NVIDIA Container Toolkit on builder VMs.
if [[ "$PULL_PARABRICKS" == "1" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    bash "$HERE/gpu.sh" "$PARABRICKS_REF"
  else
    if ! command -v docker >/dev/null 2>&1; then
      sudo apt-get install --no-install-recommends -y -q docker.io
    fi
    if ! command -v nvidia-ctk >/dev/null 2>&1; then
      curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
        sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
      curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' |
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
      sudo apt-get update -qq
      sudo apt-get install --no-install-recommends -y -q nvidia-container-toolkit
    fi
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
    sudo docker pull "$PARABRICKS_REF"
  fi
fi

# Make pre-baked tools, venv, and caches readable by any worker SSH user.
sudo chmod -R a+rX "$TOOLS_DIR" "$VENV_DIR" "$PREBAKED_DIR"

# Expose pre-baked tool paths and caches for login shells (worker.py also sets these directly).
sudo tee /etc/profile.d/magnetar-prebaked.sh >/dev/null <<EOF
export MAGNETAR_PREBAKED_DIR="$PREBAKED_DIR"
export PYENSEMBL_CACHE_DIR="$PREBAKED_DIR/cache/pyensembl"
export MHCFLURRY_DATA_DIR="$PREBAKED_DIR/cache/mhcflurry"
export VAXRANK_REF_PEPTIDES_DIR="$PREBAKED_DIR/cache/vaxrank"
export PATH="$VENV_DIR/bin:$TOOLS_DIR/tools/bin:\$PATH"
EOF
rm -f /tmp/prebake.log
echo "Magnetar NativeEnvironment pre-bake complete."
