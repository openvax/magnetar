#!/usr/bin/env bash
# Pre-bake a GCE NativeEnvironment image for sub-1-hour COLO829 runs.
#
# Installs into /opt/magnetar-{tools,venv,prebaked} so private-subnet workers
# boot in <20s with zero runtime apt/conda/pip/Ensembl/reference downloads:
#   - Micromamba bioinformatics tools (linux-64.txt)
#   - Isolated Python venv with runplz==5.21.0, vaxrank==3.140.1, isovar==2.17.0,
#     topiary==6.26.0, varcode==15.4.1, mhcflurry==2.5.45, pirlygenes==6.5.2
#   - Pre-downloaded MHCflurry models, PyEnsembl GRCh38 release 115 SQLite DB,
#     and compact VXKMER01 reference k-mer index
#   - Optional GRCh38 reference FASTA + .fai + minimap2 .mmi (map-hifi & splice-hq)
#     + pbfusion genes.bin cache (when REF_GCS_URI and GTF_GCS_URI are provided)
#   - Optional pre-pulled Clara Parabricks 4.6.0-1 container image (PULL_PARABRICKS=1)
set -euo pipefail

HERE="${MAGNETAR_BAKE_ASSET_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TOOLS_DIR="${MAGNETAR_TOOLS_DIR:-/opt/magnetar-tools}"
VENV_DIR="${MAGNETAR_VENV_DIR:-/opt/magnetar-venv}"
PREBAKED_DIR="${MAGNETAR_PREBAKED_DIR:-/opt/magnetar-prebaked}"
PULL_PARABRICKS="${PULL_PARABRICKS:-1}"
VAXRANK_PIP_SPEC="${VAXRANK_PIP_SPEC:-vaxrank==3.140.1}"
PARABRICKS_REF="nvcr.io/nvidia/clara/clara-parabricks:4.6.0-1@sha256:d0761eb4b9921bc046c53520287316d545eb79feaeb8f22387e9bb5734650447"

sudo apt-get update -qq
sudo apt-get install -y -q curl gpg git mdadm python3-venv libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0 fonts-dejavu-core
sudo mkdir -p "$TOOLS_DIR" "$VENV_DIR" "$PREBAKED_DIR/cache/pyensembl" "$PREBAKED_DIR/cache/mhcflurry"
sudo chown -R "$(id -un):$(id -gn)" "$TOOLS_DIR" "$VENV_DIR" "$PREBAKED_DIR"

# 1. Bioinformatics CLI tools (pinned conda-lock).
bash "$HERE/bootstrap.sh" "$TOOLS_DIR" "$HERE/linux-64.txt"
export PATH="$TOOLS_DIR/tools/bin:$PATH"

# 2. Pre-baked Python venv (NativeEnvironment.python = /opt/magnetar-venv/bin/python).
python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/pip" install --upgrade -q pip
"$VENV_DIR/bin/pip" install -q \
  runplz==5.21.0 \
  google-crc32c==1.9.1 \
  "$VAXRANK_PIP_SPEC" \
  isovar==2.17.0 \
  topiary==6.26.0 \
  varcode==15.4.1 \
  pyensembl==2.47.0 \
  mhcflurry==2.5.45 \
  mhctools==4.31.0 \
  orfdata==0.70.0 \
  pirlygenes==6.5.2

# 3. Warm MHCflurry weights + Ensembl 115 SQLite + VXKMER01 compact k-mer index in shared paths.
export PYENSEMBL_CACHE_DIR="$PREBAKED_DIR/cache/pyensembl"
export MHCFLURRY_DATA_DIR="$PREBAKED_DIR/cache/mhcflurry"
"$VENV_DIR/bin/mhcflurry-downloads" fetch models_class1_presentation
"$VENV_DIR/bin/pyensembl" install --release 115 --species homo_sapiens
"$VENV_DIR/bin/python" -c "
from pyensembl import ensembl_grch38
from vaxrank.reference_proteome import ReferenceProteome
rp = ReferenceProteome.from_genome(ensembl_grch38)
assert rp.contains('SIINFEKL') is not None
print('Pre-baked VXKMER01 reference proteome cache verified.')
"

# 4. Pre-bake GRCh38 reference FASTA, .fai, minimap2 .mmi indexes, and pbfusion gff cache.
if [[ -n "${REF_GCS_URI:-}" ]]; then
  gcloud storage cp "$REF_GCS_URI" "$PREBAKED_DIR/source.fa"
  samtools faidx "$PREBAKED_DIR/source.fa"
  python3 - "$PREBAKED_DIR/source.fa" "$PREBAKED_DIR/ref.fa" <<'PY'
import re, subprocess, sys
from pathlib import Path
src, dst = sys.argv[1], sys.argv[2]
contigs = [line.split()[0] for line in Path(src + ".fai").read_text().splitlines()]
selected = [
    c for c in contigs
    if re.fullmatch(r"chr([0-9]+|X|Y|M)(_.*_random)?", c)
    or (c.startswith("chrUn_") and not c.endswith("_decoy"))
]
assert len(selected) == 194, f"Unexpected contig count: {len(selected)}"
with open(dst, "wb") as out:
    subprocess.run(["samtools", "faidx", src, *selected], stdout=out, check=True)
PY
  samtools faidx "$PREBAKED_DIR/ref.fa"
  rm -f "$PREBAKED_DIR/source.fa" "$PREBAKED_DIR/source.fa.fai"
  minimap2 -t "$(nproc)" -x map-hifi -d "$PREBAKED_DIR/ref.map-hifi.mmi" "$PREBAKED_DIR/ref.fa"
  minimap2 -t "$(nproc)" -x splice:hq -d "$PREBAKED_DIR/ref.splice-hq.mmi" "$PREBAKED_DIR/ref.fa"
fi

if [[ -n "${GTF_GCS_URI:-}" ]]; then
  gcloud storage cp "$GTF_GCS_URI" "$PREBAKED_DIR/genes.gtf"
  pbfusion gff-cache --gtf "$PREBAKED_DIR/genes.gtf" --gtf-out "$PREBAKED_DIR/genes.bin"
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
export PATH="$TOOLS_DIR/tools/bin:$VENV_DIR/bin:\$PATH"
EOF
echo "Magnetar NativeEnvironment pre-bake complete."
