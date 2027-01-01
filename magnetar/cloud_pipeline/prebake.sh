#!/usr/bin/env bash
# Pre-bake a GCE NativeEnvironment image for sub-1-hour Magnetar PacBio/WGS/RNA runs.
#
# Installs into /opt/magnetar-{tools,venv,prebaked} in 6 parallelized steps with
# atomic JSON progress reporting so private-subnet workers boot in <20s with zero
# runtime apt/conda/pip/Ensembl/reference downloads:
#   Step 1: System packages & uv bootstrap
#   Step 2: Parallel micromamba (linux-64.txt) + uv/pip Python 3.12 venv + Parabricks 4.8 pull + COMBINE-lab Rust tools
#   Step 3: Parallel MHCflurry models + PyEnsembl GRCh38 release 115 (optional GCS restore) + VXKMER01 + Parakeet check
#   Step 4: GRCh38.d1.vd1 FASTA + parallel split-thread minimap2 (map-hifi & splice:hq) indexing
#   Step 5: Compatible GENCODE v49 GTF + pbfusion gff-cache + transcripts.fa 1:1 parity (overlapping Step 4)
#   Step 6: Permissions, /etc/profile.d/magnetar-prebaked.sh, and readiness handoff
set -euo pipefail
export PATH="$PATH:/snap/bin:/usr/local/bin:${HOME:-/root}/.local/bin"

HERE="${MAGNETAR_BAKE_ASSET_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TOOLS_DIR="${MAGNETAR_TOOLS_DIR:-/opt/magnetar-tools}"
VENV_DIR="${MAGNETAR_VENV_DIR:-/opt/magnetar-venv}"
PREBAKED_DIR="${MAGNETAR_PREBAKED_DIR:-/opt/magnetar-prebaked}"
PULL_PARABRICKS="${PULL_PARABRICKS:-1}"
VAXRANK_PIP_SPEC="${VAXRANK_PIP_SPEC:-vaxrank==4.13.0}"
PREBAKE_PROGRESS_FILE="${PREBAKE_PROGRESS_FILE:-/tmp/prebake-progress.json}"
PREBAKE_PROGRESS_GCS_URI="${PREBAKE_PROGRESS_GCS_URI:-}"
PREBAKE_IMAGE_NAME="${PREBAKE_IMAGE_NAME:-}"
PYENSEMBL_CACHE_GCS_URI="${PYENSEMBL_CACHE_GCS_URI:-}"
PARABRICKS_REF="nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1@sha256:44206e2b522e87370c1107c774f52c5859af9b8f3408aa7232de4bbe3c24953c"
SPEARFISH_VERSION="0.5.1"
SPEARFISH_URL="https://github.com/COMBINE-lab/spearfish/releases/download/v${SPEARFISH_VERSION}/spearfish-cli-x86_64-unknown-linux-musl.tar.xz"
SPEARFISH_SHA256="e948b6ea05968383b4f45fbfb365c2630d6ccdc0e1e83202b07497633f84b7bc"
ISOBATH_VERSION="0.5.0"
ISOBATH_URL="https://github.com/COMBINE-lab/isobath/releases/download/v${ISOBATH_VERSION}/isobath-cli-x86_64-unknown-linux-musl.tar.xz"
ISOBATH_SHA256="7e1fa89f6883f7e9b964e52856d1e99ab0b3b1fa01349652d76a211d4f7875e7"
LONGPHASE_VERSION="2.1.2"
LONGPHASE_URL="https://github.com/twolinin/longphase/releases/download/v${LONGPHASE_VERSION}/longphase_linux-x64.tar.xz"
LONGPHASE_SHA256="02fd88966d7d8e1a21a05e75bf135cdb1670c463c1700b16d06f9d2f69db89f1"
IMGTHLA_RELEASE="3650"
IMGTHLA_NUC_URL="https://raw.githubusercontent.com/ANHIG/IMGTHLA/${IMGTHLA_RELEASE}/fasta/hla_nuc.fasta"
IMGTHLA_NUC_SHA256="6fc5723d51a650c75ffd631245f1a49e2eead70752cc3bb06f738b027366752a"
PREBAKE_TOTAL_STEPS=6

VENV_PACKAGES=(
  "runplz==5.35.1"
  "google-crc32c==1.9.1"
  "parakeet==2.6.0"
  "serializable==2.1.3"
  "datacache==2.1.3"
  "mhcgnomes==3.108.0"
  "gtfparse==3.5.0"
  "oncoref==1.69.3"
  "hitlist==2.226.0"
  "flyby==0.2.14"
  "pyyaml>=6.0"
  "$VAXRANK_PIP_SPEC"
  "isovar==2.47.1"
  "topiary==6.74.0"
  "varcode==15.21.17"
  "pyensembl==2.48.11"
  "mhcflurry==2.5.50"
  "mhctools==4.57.1"
  "orfdata==0.89.1"
  "pirlygenes==6.5.3"
)

upload_gcs_best_effort() {
  local src="$1"
  local uri="$2"
  [[ -n "$uri" && -f "$src" ]] || return 0
  if command -v gcloud >/dev/null 2>&1; then
    if command -v timeout >/dev/null 2>&1; then
      timeout 20 gcloud storage cp "$src" "$uri" >/dev/null 2>&1 || true
    else
      gcloud storage cp "$src" "$uri" >/dev/null 2>&1 || true
    fi
  elif [[ -x "$VENV_DIR/bin/python" ]]; then
    "$VENV_DIR/bin/python" -c "import sys; from pathlib import Path; from runplz import storage; storage.ref(sys.argv[1], kind='file').put(Path(sys.argv[2]), overwrite=True)" "$uri" "$src" >/dev/null 2>&1 || true
  fi
}

emit_prebake_progress() {
  local step_index="$1"
  local step_id="$2"
  local label="$3"
  local status="$4"
  local percent="$5"
  local detail="${6:-}"
  mkdir -p "$(dirname "$PREBAKE_PROGRESS_FILE")" 2>/dev/null || true
  /usr/bin/python3 - "$PREBAKE_PROGRESS_FILE" "$PREBAKE_TOTAL_STEPS" "$step_index" "$step_id" "$label" "$status" "$percent" "$detail" "$PREBAKE_IMAGE_NAME" <<'PY' || true
import fcntl
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

prog_path = Path(sys.argv[1])
total_steps = int(sys.argv[2])
step_index = int(sys.argv[3])
step_id = sys.argv[4]
label = sys.argv[5]
status = sys.argv[6]
percent = max(0.0, min(100.0, float(sys.argv[7])))
detail = sys.argv[8]
image_name = sys.argv[9]

DEFAULT_STEPS = [
    (1, "system_bootstrap", "System packages & uv bootstrap"),
    (2, "parallel_envs", "Parallel environments (micromamba + Python 3.12 venv + Parabricks)"),
    (3, "model_caches", "Parallel model & reference caches (MHCflurry + Ensembl 115 + VXKMER01)"),
    (4, "reference_indexes", "GRCh38.d1.vd1 reference + parallel minimap2 indexing"),
    (5, "annotation_caches", "GENCODE v49 GTF + pbfusion cache + transcriptome parity"),
    (6, "finalize_handoff", "Permissions, /etc/profile.d & readiness handoff"),
]

now_dt = datetime.now(timezone.utc)
now = now_dt.isoformat()
lock_path = Path(str(prog_path) + ".lock")
lock_path.parent.mkdir(parents=True, exist_ok=True)
with lock_path.open("a+") as lock_fh:
    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
    doc = {}
    if prog_path.is_file():
        try:
            loaded = json.loads(prog_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                doc = loaded
        except Exception:
            doc = {}
    by_id = {s["step_id"]: dict(s) for s in doc.get("steps", []) if isinstance(s, dict) and s.get("step_id")}
    for idx, sid, lbl in DEFAULT_STEPS:
        if sid not in by_id:
            by_id[sid] = {
                "step_index": idx,
                "total_steps": total_steps,
                "step_id": sid,
                "label": lbl,
                "status": "pending",
                "percent": 0.0,
                "started_at": None,
                "ended_at": None,
                "elapsed_s": None,
                "detail": "",
            }
    if step_id == "__mark_running_failed__":
        for rec in by_id.values():
            if rec.get("status") == "running":
                rec["status"] = "failed"
                rec["ended_at"] = now
                if detail and not rec.get("detail"):
                    rec["detail"] = detail
                if rec.get("started_at"):
                    rec["elapsed_s"] = round(
                        max(0.0, (now_dt - datetime.fromisoformat(rec["started_at"])).total_seconds()), 3
                    )
    elif step_id != "__init__":
        rec = by_id.get(step_id, {
            "step_index": step_index,
            "total_steps": total_steps,
            "step_id": step_id,
            "label": label,
            "started_at": None,
            "ended_at": None,
            "elapsed_s": None,
        })
        rec["step_index"] = step_index
        rec["total_steps"] = total_steps
        rec["step_id"] = step_id
        rec["label"] = label
        rec["status"] = status
        rec["percent"] = 100.0 if status in ("done", "skipped") else round(percent, 1)
        rec["detail"] = detail
        if status == "running":
            if not rec.get("started_at"):
                rec["started_at"] = now
            rec["ended_at"] = None
            rec["elapsed_s"] = round(
                max(0.0, (now_dt - datetime.fromisoformat(rec["started_at"])).total_seconds()), 3
            )
        elif status in ("done", "failed", "skipped"):
            if not rec.get("started_at"):
                rec["started_at"] = now
            rec["ended_at"] = now
            rec["elapsed_s"] = round(
                max(0.0, (now_dt - datetime.fromisoformat(rec["started_at"])).total_seconds()), 3
            )
        by_id[step_id] = rec

    steps = sorted(by_id.values(), key=lambda r: (int(r.get("step_index", 0)), str(r.get("step_id", ""))))
    completed = sum(1 for s in steps if s["status"] in ("done", "skipped"))
    running = sum(1 for s in steps if s["status"] == "running")
    failed = sum(1 for s in steps if s["status"] == "failed")
    overall_status = "failed" if failed else ("running" if running else ("done" if completed >= total_steps else "pending"))
    overall_pct = round(
        sum(100.0 if s["status"] in ("done", "skipped") else float(s.get("percent", 0.0)) for s in steps) / max(total_steps, 1),
        1,
    )
    started_at = doc.get("started_at") or now
    elapsed_s = round(max(0.0, (now_dt - datetime.fromisoformat(started_at)).total_seconds()), 3)
    payload = {
        "schema": "magnetar.prebake_progress.v1",
        "status": overall_status,
        "total_steps": total_steps,
        "completed_steps": completed,
        "running_steps": running,
        "failed_steps": failed,
        "percent": overall_pct,
        "started_at": started_at,
        "updated_at": now,
        "elapsed_s": elapsed_s,
        "current_step": next((s["label"] for s in steps if s["status"] in ("running", "failed")), steps[-1]["label"]),
        "steps": steps,
    }
    if image_name:
        payload["image"] = image_name
    tmp_path = Path(f"{prog_path}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(prog_path)
PY
  if [[ -n "$PREBAKE_PROGRESS_GCS_URI" ]]; then
    upload_gcs_best_effort "$PREBAKE_PROGRESS_FILE" "$PREBAKE_PROGRESS_GCS_URI" &
  fi
}

_on_prebake_exit() {
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    emit_prebake_progress 0 "__mark_running_failed__" "Prebake failed" "failed" 0 "Exited with status $rc"
    if [[ -n "${PREBAKE_PROGRESS_GCS_URI:-}" ]]; then
      upload_gcs_best_effort "$PREBAKE_PROGRESS_FILE" "$PREBAKE_PROGRESS_GCS_URI"
    fi
    if [[ -n "${BAKE_DIAG_GCS_URI:-}" && -f /tmp/prebake.log ]]; then
      upload_gcs_best_effort /tmp/prebake.log "$BAKE_DIAG_GCS_URI"
    fi
  fi
  rm -rf "${MAGNETAR_BAKE_ASSET_DIR:-}" /tmp/prebake-job-*.log "${PREBAKE_PROGRESS_FILE}.lock" 2>/dev/null || true
}

if [[ -n "${BAKE_DIAG_GCS_URI:-}" ]]; then
  exec >>/tmp/prebake.log 2>&1
fi
trap _on_prebake_exit EXIT

wait_checked() {
  local pid="$1"
  local name="$2"
  local logfile="${3:-}"
  if ! wait "$pid"; then
    echo "ERROR: parallel prebake task '$name' failed." >&2
    if [[ -n "$logfile" && -f "$logfile" ]]; then
      echo "--- tail of $logfile ---" >&2
      tail -n 80 "$logfile" >&2 || true
      echo "--- end of $logfile ---" >&2
    fi
    return 1
  fi
}

fetch_gcs() {
  if command -v gcloud >/dev/null 2>&1; then
    gcloud storage cp "$1" "$2"
  else
    "$VENV_DIR/bin/python" -c "import sys; from pathlib import Path; from runplz import storage; storage.ref(sys.argv[1], kind='file').materialize(Path(sys.argv[2]))" "$1" "$2"
  fi
}

# Initialize all 6 steps in progress JSON immediately for live console visibility.
emit_prebake_progress 0 "__init__" "Initialize prebake" "pending" 0 "Starting 6-step parallel prebake"

# =============================================================================
# Step 1: System packages & uv bootstrap
# =============================================================================
emit_prebake_progress 1 "system_bootstrap" "System packages & uv bootstrap" "running" 10 "Waiting for dpkg lock and installing apt prerequisites"
export DEBIAN_FRONTEND=noninteractive
for _i in $(seq 1 60); do
  if ! sudo fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; then
    break
  fi
  sleep 5
done
sudo dpkg --configure -a >/dev/null 2>&1 || true
sudo apt-get update -qq
sudo apt-get install -y -q curl gpg git mdadm rsync xz-utils build-essential python3-venv python3-dev libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0 fonts-dejavu-core
sudo mkdir -p "$TOOLS_DIR" "$VENV_DIR" "$PREBAKED_DIR/cache/pyensembl" "$PREBAKED_DIR/cache/mhcflurry" "$PREBAKED_DIR/cache/vaxrank"
sudo chown -R "$(id -un):$(id -gn)" "$TOOLS_DIR" "$VENV_DIR" "$PREBAKED_DIR"

emit_prebake_progress 1 "system_bootstrap" "System packages & uv bootstrap" "running" 70 "Bootstrapping uv for fast Python wheel installation"
if ! command -v uv >/dev/null 2>&1; then
  curl -fsSL --retry 3 https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="/usr/local/bin" sudo -E sh >/dev/null 2>&1 || true
fi
if command -v uv >/dev/null 2>&1; then
  UV_STATUS="uv $(uv --version 2>/dev/null || echo ready)"
else
  UV_STATUS="uv unavailable (will fall back to pip)"
fi
emit_prebake_progress 1 "system_bootstrap" "System packages & uv bootstrap" "done" 100 "apt prerequisites ready; $UV_STATUS"

# =============================================================================
# Step 2: Parallel environment installation (micromamba + Python 3.12 venv + Parabricks 4.8 + COMBINE-lab Rust tools)
# =============================================================================
emit_prebake_progress 2 "parallel_envs" "Parallel environments (micromamba + Python 3.12 venv + Parabricks)" "running" 5 "Launching micromamba, Python 3.12 venv, Parabricks 4.8, and COMBINE-lab Rust tools concurrently"

# 2A: Micromamba bioinformatics CLI tools (pinned conda-lock).
(
  bash "$HERE/bootstrap.sh" "$TOOLS_DIR" "$HERE/linux-64.txt"
) >/tmp/prebake-job-mamba.log 2>&1 &
PID_MAMBA=$!

# 2B: Pre-baked Python 3.12 venv (explicitly system /usr/bin/python3, never conda's Python 3.14).
(
  /usr/bin/python3 -m venv "$VENV_DIR"
  if command -v uv >/dev/null 2>&1 && uv pip install --python "$VENV_DIR/bin/python" --quiet "${VENV_PACKAGES[@]}"; then
    echo "Python 3.12 venv installed with uv."
  else
    echo "uv unavailable or failed; falling back to pip." >&2
    "$VENV_DIR/bin/pip" install --upgrade -q pip
    "$VENV_DIR/bin/pip" install -q "${VENV_PACKAGES[@]}"
  fi
) >/tmp/prebake-job-venv.log 2>&1 &
PID_VENV=$!

# 2C: Clara Parabricks 4.8 container pull + NVIDIA Container Toolkit (only job touching apt/docker).
PID_PARABRICKS=""
if [[ "$PULL_PARABRICKS" == "1" ]]; then
  (
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
      bash "$HERE/gpu.sh" "$PARABRICKS_REF"
      sudo docker run --rm --gpus all "$PARABRICKS_REF" pbrun minimap2 --help >/dev/null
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
      sudo docker image inspect "$PARABRICKS_REF" >/dev/null
    fi
  ) >/tmp/prebake-job-parabricks.log 2>&1 &
  PID_PARABRICKS=$!
fi

# 2D: Static Linux x86_64 tools (COMBINE-lab spearfish + isobath, LongPhase v2.1.2), SHA256-verified.
(
  tmp_rust="/tmp/prebake-combine-lab"
  rm -rf "$tmp_rust"
  mkdir -p "$tmp_rust"
  curl -fsSL --retry 3 "$SPEARFISH_URL" -o "$tmp_rust/spearfish.tar.xz"
  echo "${SPEARFISH_SHA256}  $tmp_rust/spearfish.tar.xz" | sha256sum -c -
  tar -xJf "$tmp_rust/spearfish.tar.xz" -C "$tmp_rust"
  curl -fsSL --retry 3 "$ISOBATH_URL" -o "$tmp_rust/isobath.tar.xz"
  echo "${ISOBATH_SHA256}  $tmp_rust/isobath.tar.xz" | sha256sum -c -
  tar -xJf "$tmp_rust/isobath.tar.xz" -C "$tmp_rust"
  curl -fsSL --retry 3 "$LONGPHASE_URL" -o "$tmp_rust/longphase.tar.xz"
  echo "${LONGPHASE_SHA256}  $tmp_rust/longphase.tar.xz" | sha256sum -c -
  tar -xJf "$tmp_rust/longphase.tar.xz" -C "$tmp_rust"
  curl -fsSL --retry 3 "$IMGTHLA_NUC_URL" -o "$tmp_rust/hla_nuc.fasta"
  echo "${IMGTHLA_NUC_SHA256}  $tmp_rust/hla_nuc.fasta" | sha256sum -c -
) >/tmp/prebake-job-combine-lab.log 2>&1 &
PID_COMBINE_LAB=$!

wait_checked "$PID_VENV" "python-venv" /tmp/prebake-job-venv.log
emit_prebake_progress 2 "parallel_envs" "Parallel environments (micromamba + Python 3.12 venv + Parabricks)" "running" 45 "Python 3.12 venv (with Parakeet) ready; waiting on micromamba, COMBINE-lab, & Parabricks"

wait_checked "$PID_MAMBA" "micromamba-bootstrap" /tmp/prebake-job-mamba.log
wait_checked "$PID_COMBINE_LAB" "combine-lab-rust-tools" /tmp/prebake-job-combine-lab.log
export PATH="$TOOLS_DIR/tools/bin:$PATH"
install -m 0755 /tmp/prebake-combine-lab/spearfish-cli-x86_64-unknown-linux-musl/spearfish "$TOOLS_DIR/tools/bin/spearfish"
install -m 0755 /tmp/prebake-combine-lab/isobath-cli-x86_64-unknown-linux-musl/isobath "$TOOLS_DIR/tools/bin/isobath"
install -m 0755 /tmp/prebake-combine-lab/longphase_linux-x64 "$TOOLS_DIR/tools/bin/longphase"
install -m 0644 /tmp/prebake-combine-lab/hla_nuc.fasta "$PREBAKED_DIR/hla_nuc.fasta"
rm -rf /tmp/prebake-combine-lab
"$TOOLS_DIR/tools/bin/spearfish" --version
"$TOOLS_DIR/tools/bin/isobath" --version
lp_phase_help="$("$TOOLS_DIR/tools/bin/longphase" phase --help 2>&1 || true)"
echo "$lp_phase_help" | grep -q -- "--indels"
lp_ht_help="$("$TOOLS_DIR/tools/bin/longphase" haplotag --help 2>&1 || true)"
echo "$lp_ht_help" | grep -q -- "--tagSupplementary"
if [[ -f "$HERE/sa_stream_fix.c" ]]; then
  if [[ -f "$TOOLS_DIR/tools/include/htslib/sam.h" ]]; then
    gcc -std=c99 -O3 -Wall -Wextra -Werror -DUSE_HTSLIB \
      -I"$TOOLS_DIR/tools/include" "$HERE/sa_stream_fix.c" \
      -L"$TOOLS_DIR/tools/lib" -Wl,-rpath,"$TOOLS_DIR/tools/lib" -lhts -lm \
      -o "$TOOLS_DIR/tools/bin/sa_stream_fix"
  else
    gcc -std=c99 -O3 -Wall -Wextra -Werror "$HERE/sa_stream_fix.c" -lm \
      -o "$TOOLS_DIR/tools/bin/sa_stream_fix"
  fi
  chmod +x "$TOOLS_DIR/tools/bin/sa_stream_fix"
  "$TOOLS_DIR/tools/bin/sa_stream_fix" --print-mode
fi
if [[ -f "$HERE/bam_reset_fastq.c" && -f "$TOOLS_DIR/tools/include/htslib/sam.h" ]]; then
  gcc -std=c99 -O3 -Wall -Wextra -Werror \
    -I"$TOOLS_DIR/tools/include" "$HERE/bam_reset_fastq.c" \
    -L"$TOOLS_DIR/tools/lib" -Wl,-rpath,"$TOOLS_DIR/tools/lib" -lhts -lm \
    -o "$TOOLS_DIR/tools/bin/bam_reset_fastq"
  chmod +x "$TOOLS_DIR/tools/bin/bam_reset_fastq"
  "$TOOLS_DIR/tools/bin/bam_reset_fastq" --print-mode
fi
ALIGN_SCAN_SRC="$HERE/align_profile_scan.c"
if [[ ! -f "$ALIGN_SCAN_SRC" && -f "$HERE/../../magnetar/native/align_profile_scan.c" ]]; then
  ALIGN_SCAN_SRC="$HERE/../../magnetar/native/align_profile_scan.c"
fi
if [[ -f "$ALIGN_SCAN_SRC" && -f "$TOOLS_DIR/tools/include/htslib/sam.h" ]]; then
  gcc -std=c99 -O3 -Wall -Wextra -Werror \
    -I"$TOOLS_DIR/tools/include" "$ALIGN_SCAN_SRC" \
    -L"$TOOLS_DIR/tools/lib" -Wl,-rpath,"$TOOLS_DIR/tools/lib" -lhts -lm \
    -o "$TOOLS_DIR/tools/bin/align_profile_scan"
  chmod +x "$TOOLS_DIR/tools/bin/align_profile_scan"
  "$TOOLS_DIR/tools/bin/align_profile_scan" --print-mode
fi
emit_prebake_progress 2 "parallel_envs" "Parallel environments (micromamba + Python 3.12 venv + Parabricks)" "running" 75 "Micromamba, COMBINE-lab Rust tools, sa_stream_fix & Python 3.12 venv ready"

if [[ -n "$PID_PARABRICKS" ]]; then
  wait_checked "$PID_PARABRICKS" "parabricks-pull" /tmp/prebake-job-parabricks.log
fi
emit_prebake_progress 2 "parallel_envs" "Parallel environments (micromamba + Python 3.12 venv + Parabricks)" "done" 100 "Micromamba, Python 3.12 venv, COMBINE-lab Rust tools, and Parabricks 4.8 container ready"

# =============================================================================
# Step 3: Parallel model & reference caches (MHCflurry + Ensembl 115 + VXKMER01)
# =============================================================================
emit_prebake_progress 3 "model_caches" "Parallel model & reference caches (MHCflurry + Ensembl 115 + VXKMER01)" "running" 10 "Downloading MHCflurry models and Ensembl 115 cache in parallel"
export PYENSEMBL_CACHE_DIR="$PREBAKED_DIR/cache/pyensembl"
export MHCFLURRY_DATA_DIR="$PREBAKED_DIR/cache/mhcflurry"
export VAXRANK_REF_PEPTIDES_DIR="$PREBAKED_DIR/cache/vaxrank"

# 3A: MHCflurry class I presentation models.
(
  "$VENV_DIR/bin/mhcflurry-downloads" fetch models_class1_presentation
) >/tmp/prebake-job-mhcflurry.log 2>&1 &
PID_MHCFLURRY=$!

# 3B: PyEnsembl GRCh38 release 115 (fast GCS restore when PYENSEMBL_CACHE_GCS_URI is set, fallback to pyensembl install).
(
  restored=0
  if [[ -n "$PYENSEMBL_CACHE_GCS_URI" ]]; then
    if [[ "$PYENSEMBL_CACHE_GCS_URI" == *.tar.gz || "$PYENSEMBL_CACHE_GCS_URI" == *.tgz || "$PYENSEMBL_CACHE_GCS_URI" == *.tar ]]; then
      if fetch_gcs "$PYENSEMBL_CACHE_GCS_URI" /tmp/pyensembl-cache.archive && tar -xf /tmp/pyensembl-cache.archive -C "$PYENSEMBL_CACHE_DIR"; then
        rm -f /tmp/pyensembl-cache.archive
        restored=1
      fi
    elif command -v gcloud >/dev/null 2>&1; then
      if gcloud storage cp -r "${PYENSEMBL_CACHE_GCS_URI%/}/*" "$PYENSEMBL_CACHE_DIR/"; then
        restored=1
      fi
    fi
    if [[ "$restored" == "1" ]]; then
      if ! "$VENV_DIR/bin/python" -c "from pyensembl import EnsemblRelease; g = EnsemblRelease(115, species='homo_sapiens'); assert g.db is not None and len(g.gene_ids_at_locus('1', 1, 1000000)) > 0"; then
        restored=0
      fi
    fi
  fi
  if [[ "$restored" != "1" ]]; then
    "$VENV_DIR/bin/pyensembl" install --release 115 --species homo_sapiens
  fi
) >/tmp/prebake-job-pyensembl.log 2>&1 &
PID_PYENSEMBL=$!

wait_checked "$PID_MHCFLURRY" "mhcflurry-downloads" /tmp/prebake-job-mhcflurry.log
wait_checked "$PID_PYENSEMBL" "pyensembl-install" /tmp/prebake-job-pyensembl.log

emit_prebake_progress 3 "model_caches" "Parallel model & reference caches (MHCflurry + Ensembl 115 + VXKMER01)" "running" 75 "Building & verifying VXKMER01 full + CTA-excluded reference proteomes"
rm -rf "$VAXRANK_REF_PEPTIDES_DIR" && mkdir -p "$VAXRANK_REF_PEPTIDES_DIR" && chmod 1777 "$VAXRANK_REF_PEPTIDES_DIR"
"$VENV_DIR/bin/python" -c "
from pathlib import Path
import parakeet
from pyensembl import EnsemblRelease
from vaxrank.cli.arg_parser import make_vaxrank_arg_parser
from vaxrank.reference_proteome import prebake_reference_proteome
assert make_vaxrank_arg_parser() is not None, 'vaxrank CLI parser failed to initialize'
g = EnsemblRelease(115, species='homo_sapiens')
summary = prebake_reference_proteome(g, include_cta=True, force=True)
src_dir = Path(summary['source_proteome_dir'])
cta_path = Path(summary['cta_cache_path']) if summary.get('cta_cache_path') else None
assert src_dir.is_dir() and any(src_dir.iterdir()), f'Missing persisted source proteome cache in {src_dir}'
assert cta_path is not None and cta_path.is_file(), f'Missing persisted CTA cache: {cta_path}'
print('Pre-baked persisted VXKMER01 full + CTA caches & Parakeet verified:', summary, parakeet.__file__)
"
"$VENV_DIR/bin/vaxrank" --help >/dev/null
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  "$VENV_DIR/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable in prebaked venv'; print('CUDA torch verified:', torch.cuda.get_device_name(0))"
fi
emit_prebake_progress 3 "model_caches" "Parallel model & reference caches (MHCflurry + Ensembl 115 + VXKMER01)" "done" 100 "MHCflurry, Ensembl 115, and VXKMER01 caches verified"

# =============================================================================
# Step 4 & Step 5 (overlapping safely):
#   Step 4: GRCh38.d1.vd1 FASTA + parallel split-thread minimap2 indexing
#   Step 5: GENCODE v49 GTF + pbfusion gff-cache + transcripts.fa 1:1 parity
# =============================================================================
PID_GTF_DL=""
PID_TX_DL=""
if [[ -n "${GTF_GCS_URI:-}" || -n "${TRANSCRIPTS_GCS_URI:-}" ]]; then
  emit_prebake_progress 5 "annotation_caches" "GENCODE v49 GTF + pbfusion cache + transcriptome parity" "running" 10 "Downloading GENCODE v49 GTF & transcriptome in parallel with reference FASTA"
  if [[ -n "${GTF_GCS_URI:-}" ]]; then
    ( fetch_gcs "$GTF_GCS_URI" "$PREBAKED_DIR/genes.gtf" ) >/tmp/prebake-job-gtf-dl.log 2>&1 &
    PID_GTF_DL=$!
  fi
  if [[ -n "${TRANSCRIPTS_GCS_URI:-}" ]]; then
    ( fetch_gcs "$TRANSCRIPTS_GCS_URI" "$PREBAKED_DIR/transcripts.fa" ) >/tmp/prebake-job-tx-dl.log 2>&1 &
    PID_TX_DL=$!
  fi
else
  emit_prebake_progress 5 "annotation_caches" "GENCODE v49 GTF + pbfusion cache + transcriptome parity" "skipped" 100 "GTF_GCS_URI and TRANSCRIPTS_GCS_URI not set"
fi

PID_MMI_HIFI=""
PID_MMI_SPLICE=""
if [[ -n "${REF_GCS_URI:-}" ]]; then
  emit_prebake_progress 4 "reference_indexes" "GRCh38.d1.vd1 reference + parallel minimap2 indexing" "running" 10 "Fetching GRCh38 reference FASTA and building .fai"
  fetch_gcs "$REF_GCS_URI" "$PREBAKED_DIR/source.fa"
  REF_SOURCE_SIZE="$(stat -c %s "$PREBAKED_DIR/source.fa" 2>/dev/null || wc -c < "$PREBAKED_DIR/source.fa")"
  samtools faidx "$PREBAKED_DIR/source.fa"
  /usr/bin/python3 - "$PREBAKED_DIR/source.fa" "$PREBAKED_DIR/ref.fa" <<'PY'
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
  TOTAL_CPUS="$(nproc)"
  HIFI_THREADS=$(( TOTAL_CPUS > 1 ? TOTAL_CPUS / 2 : 1 ))
  SPLICE_THREADS=$(( TOTAL_CPUS - HIFI_THREADS > 0 ? TOTAL_CPUS - HIFI_THREADS : 1 ))
  emit_prebake_progress 4 "reference_indexes" "GRCh38.d1.vd1 reference + parallel minimap2 indexing" "running" 40 "Building map-hifi (${HIFI_THREADS}t) and splice:hq (${SPLICE_THREADS}t) .mmi indexes concurrently"
  ( minimap2 -t "$HIFI_THREADS" -x map-hifi -d "$PREBAKED_DIR/ref.map-hifi.mmi" "$PREBAKED_DIR/ref.fa" ) >/tmp/prebake-job-mmi-hifi.log 2>&1 &
  PID_MMI_HIFI=$!
  ( minimap2 -t "$SPLICE_THREADS" -x splice:hq -d "$PREBAKED_DIR/ref.splice-hq.mmi" "$PREBAKED_DIR/ref.fa" ) >/tmp/prebake-job-mmi-splice.log 2>&1 &
  PID_MMI_SPLICE=$!
else
  emit_prebake_progress 4 "reference_indexes" "GRCh38.d1.vd1 reference + parallel minimap2 indexing" "skipped" 100 "REF_GCS_URI not set"
fi

# Overlap Step 5 processing with Step 4's concurrent minimap2 indexing (ref.fa.fai is already complete).
if [[ -n "${GTF_GCS_URI:-}" || -n "${TRANSCRIPTS_GCS_URI:-}" ]]; then
  PID_PBFUSION=""
  PID_TX_FAI=""
  if [[ -n "$PID_GTF_DL" ]]; then
    wait_checked "$PID_GTF_DL" "gtf-download" /tmp/prebake-job-gtf-dl.log
    emit_prebake_progress 5 "annotation_caches" "GENCODE v49 GTF + pbfusion cache + transcriptome parity" "running" 45 "Validating GTF/FASTA contigs and building pbfusion gff-cache"
    if [[ -f "$PREBAKED_DIR/ref.fa.fai" ]]; then
      /usr/bin/python3 - "$PREBAKED_DIR/ref.fa.fai" "$PREBAKED_DIR/genes.gtf" <<'PY'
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
    ( pbfusion gff-cache --gtf "$PREBAKED_DIR/genes.gtf" --gtf-out "$PREBAKED_DIR/genes.bin" ) >/tmp/prebake-job-pbfusion.log 2>&1 &
    PID_PBFUSION=$!
    # Pre-generate validated coding.bed, junctions.bed, transcript_to_gene.tsv, and genes_spans.bed (#163).
    if [[ -f "$PREBAKED_DIR/ref.fa" && -f "$PREBAKED_DIR/ref.fa.fai" ]]; then
      /usr/bin/python3 - "$PREBAKED_DIR/genes.gtf" "$PREBAKED_DIR/ref.fa" "$PREBAKED_DIR/ref.fa.fai" "$PREBAKED_DIR" <<'PY'
import hashlib, itertools, json, re, sys
from collections import defaultdict
from pathlib import Path

gtf_p, ref_p, fai_p, out_dir = map(Path, sys.argv[1:5])
bed_p = out_dir / "coding.bed"
meta_p = out_dir / "coding-bed-identity.json"
junc_p = out_dir / "junctions.bed"
t2g_p = out_dir / "transcript_to_gene.tsv"
gspans_p = out_dir / "genes_spans.bed"
ann_meta_p = out_dir / "annotation-cache-identity.json"
ATTR_RE = re.compile(r'(\w+) "([^"]*)"')


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


ref_contigs = {ln.split()[0] for ln in fai_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
coding = defaultdict(list)
exons = defaultdict(list)
genes = {}
gene_spans = {}
pad_bp = 25
with gtf_p.open("r", encoding="utf-8") as fh:
    for row in fh:
        if not row or row[0] == "#":
            continue
        fields = row.rstrip("\r\n").split("\t")
        if len(fields) != 9:
            continue
        chrom, _, kind, start_s, end_s, _, strand, _, tags = fields
        assert chrom in ref_contigs, f"GTF contig {chrom!r} missing from ref.fa.fai"
        if kind in ("CDS", "start_codon", "stop_codon"):
            coding[chrom].append((max(0, int(start_s) - 1 - pad_bp), int(end_s) + pad_bp))
        elif kind == "gene":
            s0, e0 = max(0, int(start_s) - 1), int(end_s)
            attrs = dict(ATTR_RE.findall(tags))
            gid = attrs.get("gene_id", "")
            if gid:
                prev = gene_spans.get(gid)
                gene_spans[gid] = (chrom, min(prev[1], s0), max(prev[2], e0)) if prev else (chrom, s0, e0)
        elif kind in ("exon", "transcript"):
            attrs = dict(ATTR_RE.findall(tags))
            tx = attrs.get("transcript_id")
            if not tx:
                continue
            if kind == "exon":
                exons[(chrom, strand, tx)].append((int(start_s) - 1, int(end_s)))
            else:
                raw_gid = attrs.get("gene_id", "")
                gid_norm = raw_gid.split(".")[0] if ("." in raw_gid and "_PAR_Y" not in raw_gid) else raw_gid
                genes[tx] = (gid_norm, attrs.get("gene_name", ""))

intervals = 0
with bed_p.open("w", encoding="utf-8") as out:
    for chrom in sorted(coding):
        spans = sorted(coding[chrom])
        a, b = spans[0]
        for s, e in spans[1:]:
            if s > b:
                out.write(f"{chrom}\t{a}\t{b}\n")
                intervals += 1
                a, b = s, e
            elif e > b:
                b = e
        out.write(f"{chrom}\t{a}\t{b}\n")
        intervals += 1

junctions = set()
for (chrom, strand, _), spans in exons.items():
    spans.sort()
    for (_, left), (right, _) in itertools.pairwise(spans):
        if right > left:
            junctions.add((chrom, left, right, strand))
with junc_p.open("w", encoding="utf-8") as out:
    for i, (chrom, start, end, strand) in enumerate(sorted(junctions)):
        a, b = max(0, start - 1), end + 1
        out.write(f"{chrom}\t{a}\t{b}\tj{i}\t0\t{strand}\t{a}\t{b}\t0\t2\t1,1\t0,{b - a - 1}\n")

with t2g_p.open("w", encoding="utf-8") as out:
    for tx in sorted(genes):
        gid, gname = genes[tx]
        out.write(f"{tx}\t{gid}\t{gname}\n")

with gspans_p.open("w", encoding="utf-8") as out:
    for gid, (chrom, s0, e0) in sorted(gene_spans.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2])):
        out.write(f"{chrom}\t{s0}\t{e0}\t{gid}\n")

ref_sha = sha256_file(ref_p)
gtf_sha = sha256_file(gtf_p)
meta_p.write_text(
    json.dumps(
        {
            "schema": "magnetar.coding_bed.v1",
            "ref_sha256": ref_sha,
            "gtf_sha256": gtf_sha,
            "bed_sha256": sha256_file(bed_p),
            "pad_bp": pad_bp,
            "intervals": intervals,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
ann_meta_p.write_text(
    json.dumps(
        {
            "schema": "magnetar.annotation_cache.v1",
            "ref_sha256": ref_sha,
            "gtf_sha256": gtf_sha,
            "junctions_sha256": sha256_file(junc_p),
            "transcript_to_gene_sha256": sha256_file(t2g_p),
            "genes_spans_sha256": sha256_file(gspans_p),
            "junctions": len(junctions),
            "transcripts": len(genes),
            "genes": len(gene_spans),
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
print(f"Pre-baked coding.bed ({intervals}), junctions.bed ({len(junctions)}), transcript_to_gene.tsv ({len(genes)}), genes_spans.bed ({len(gene_spans)}).")
PY
    fi
  fi

  if [[ -n "$PID_TX_DL" ]]; then
    wait_checked "$PID_TX_DL" "transcripts-download" /tmp/prebake-job-tx-dl.log
    ( samtools faidx "$PREBAKED_DIR/transcripts.fa" ) >/tmp/prebake-job-tx-fai.log 2>&1 &
    PID_TX_FAI=$!
  fi

  if [[ -n "$PID_PBFUSION" ]]; then
    wait_checked "$PID_PBFUSION" "pbfusion-gff-cache" /tmp/prebake-job-pbfusion.log
  fi
  if [[ -n "$PID_TX_FAI" ]]; then
    wait_checked "$PID_TX_FAI" "transcripts-faidx" /tmp/prebake-job-tx-fai.log
    if [[ -f "$PREBAKED_DIR/genes.gtf" ]]; then
      emit_prebake_progress 5 "annotation_caches" "GENCODE v49 GTF + pbfusion cache + transcriptome parity" "running" 85 "Checking 1:1 GTF/transcriptome parity"
      /usr/bin/python3 - "$PREBAKED_DIR/genes.gtf" "$PREBAKED_DIR/transcripts.fa.fai" <<'PY'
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
    if command -v spearfish >/dev/null 2>&1; then
      emit_prebake_progress 5 "annotation_caches" "GENCODE v49 GTF + pbfusion cache + transcriptome parity" "running" 92 "Building prebaked spearfish transcriptome index (transcripts.sfi)"
      spearfish index "$PREBAKED_DIR/transcripts.fa" -o "$PREBAKED_DIR/transcripts.sfi" -t "$(nproc)"
    fi
  fi
  emit_prebake_progress 5 "annotation_caches" "GENCODE v49 GTF + pbfusion cache + transcriptome parity" "done" 100 "GTF, pbfusion genes.bin, and transcripts.fa verified"
fi

if [[ -n "$PID_MMI_HIFI" ]]; then
  wait_checked "$PID_MMI_HIFI" "minimap2-map-hifi" /tmp/prebake-job-mmi-hifi.log
  emit_prebake_progress 4 "reference_indexes" "GRCh38.d1.vd1 reference + parallel minimap2 indexing" "running" 80 "map-hifi .mmi ready; waiting on splice:hq .mmi"
fi
if [[ -n "$PID_MMI_SPLICE" ]]; then
  wait_checked "$PID_MMI_SPLICE" "minimap2-splice-hq" /tmp/prebake-job-mmi-splice.log
fi
if [[ -n "${REF_GCS_URI:-}" ]]; then
  emit_prebake_progress 4 "reference_indexes" "GRCh38.d1.vd1 reference + parallel minimap2 indexing" "done" 100 "GRCh38 ref.fa + map-hifi & splice:hq .mmi indexes ready"
fi

# =============================================================================
# Step 6: Bundle identity manifest, permissions, /etc/profile.d, readiness handoff
# =============================================================================
emit_prebake_progress 6 "finalize_handoff" "Permissions, /etc/profile.d & readiness handoff" "running" 15 "Recording verified bundle-identity.json for references, indexes, GTF, and ranking pins"
"$VENV_DIR/bin/python" - "$PREBAKED_DIR" "$TOOLS_DIR" "$PARABRICKS_REF" "${REF_GCS_URI:-}" "${REF_GCS_VERSION:-}" "${REF_SOURCE_SIZE:-}" "${GTF_GCS_URI:-}" "${GTF_GCS_VERSION:-}" "${TRANSCRIPTS_GCS_URI:-}" "${PREBAKE_IMAGE_NAME:-}" <<'PY'
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path

prebaked = Path(sys.argv[1])
tools_dir = Path(sys.argv[2])
pb_ref = sys.argv[3]
ref_uri, ref_ver, ref_src_size, gtf_uri, gtf_ver, tx_uri, img_name = sys.argv[4:11]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def gcs_generation(uri: str, explicit: str) -> str | None:
    if explicit:
        return explicit
    if not uri.startswith("gs://"):
        return None
    out = subprocess.check_output(
        ["gcloud", "storage", "objects", "describe", uri, "--format=value(generation)"],
        text=True,
        timeout=20,
    ).strip()
    if not out:
        raise RuntimeError(f"Empty GCS object generation for {uri}")
    return out


def tool_version(argv: list[str]) -> str | None:
    try:
        out = subprocess.check_output(argv, text=True, stderr=subprocess.STDOUT, timeout=10).strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


env_bin = tools_dir / "tools" / "bin"
mm2_ver = tool_version([str(env_bin / "minimap2"), "--version"]) or tool_version(["minimap2", "--version"])
pbf_ver = tool_version([str(env_bin / "pbfusion"), "--version"]) or tool_version(["pbfusion", "--version"])
lp_ver = (
    tool_version([str(env_bin / "longphase"), "--version"])
    or ("2.1.2" if (env_bin / "longphase").is_file() else None)
)

identity: dict = {
    "schema": "magnetar.prebaked_bundle.v1",
    "image_name": img_name or None,
    "parabricks_image": pb_ref,
    "longphase_version": lp_ver,
    "ranking_packages": {},
}
for pkg in (
    "runplz", "google-crc32c", "parakeet", "flyby", "vaxrank", "isovar",
    "serializable", "datacache", "mhcgnomes", "gtfparse", "oncoref", "hitlist",
    "topiary", "varcode", "pyensembl", "mhcflurry", "mhctools", "orfdata", "pirlygenes",
):
    try:
        identity["ranking_packages"][pkg] = pkg_version(pkg)
    except PackageNotFoundError:
        pass

ref_fa = prebaked / "ref.fa"
ref_fai = prebaked / "ref.fa.fai"
if ref_fa.is_file() and ref_fai.is_file():
    contigs = [ln.split()[0] for ln in ref_fai.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ref_sha = sha256_file(ref_fa)
    fai_sha = sha256_file(ref_fai)
    transform = "v7_194_subset" if len(contigs) == 194 else "no_alt_intact"
    identity["ref"] = {
        "uri": ref_uri or None,
        "version": gcs_generation(ref_uri, ref_ver),
        "source_size": int(ref_src_size) if ref_src_size.isdigit() else ref_fa.stat().st_size,
        "size": ref_fa.stat().st_size,
        "sha256": ref_sha,
        "fai_sha256": fai_sha,
        "contig_transform": transform,
        "contig_count": len(contigs),
    }
    indexes = {}
    for preset, fname in (("map-hifi", "ref.map-hifi.mmi"), ("splice:hq", "ref.splice-hq.mmi")):
        mmi = prebaked / fname
        if mmi.is_file():
            indexes[preset] = {
                "file": fname,
                "size": mmi.stat().st_size,
                "ref_sha256": ref_sha,
                "minimap2_version": mm2_ver,
            }
    identity["indexes"] = indexes

gtf_p = prebaked / "genes.gtf"
if gtf_p.is_file():
    gtf_sha = sha256_file(gtf_p)
    identity["gtf"] = {
        "uri": gtf_uri or None,
        "version": gcs_generation(gtf_uri, gtf_ver),
        "size": gtf_p.stat().st_size,
        "sha256": gtf_sha,
    }
    genes_bin = prebaked / "genes.bin"
    if genes_bin.is_file():
        identity["pbfusion_cache"] = {
            "file": "genes.bin",
            "size": genes_bin.stat().st_size,
            "gtf_sha256": gtf_sha,
            "pbfusion_version": pbf_ver,
        }

tx_p = prebaked / "transcripts.fa"
if tx_p.is_file():
    tx_sha = sha256_file(tx_p)
    tx_entry: dict = {
        "uri": tx_uri or None,
        "file": "transcripts.fa",
        "size": tx_p.stat().st_size,
        "sha256": tx_sha,
    }
    if "gtf" in identity:
        tx_entry["gtf_sha256"] = identity["gtf"]["sha256"]
    identity["transcriptome"] = tx_entry
    sfi_p = prebaked / "transcripts.sfi"
    if sfi_p.is_file():
        sf_ver = tool_version([str(env_bin / "spearfish"), "--version"]) or tool_version(["spearfish", "--version"])
        sfi_entry: dict = {
            "file": "transcripts.sfi",
            "size": sfi_p.stat().st_size,
            "transcriptome_sha256": tx_sha,
            "spearfish_version": sf_ver,
        }
        if "gtf" in identity:
            sfi_entry["gtf_sha256"] = identity["gtf"]["sha256"]
        identity["spearfish_index"] = sfi_entry

hla_fa = prebaked / "hla_nuc.fasta"
if hla_fa.is_file():
    identity["imgthla"] = {
        "release": "3650",
        "file": "hla_nuc.fasta",
        "size": hla_fa.stat().st_size,
        "sha256": sha256_file(hla_fa),
    }

(prebaked / "bundle-identity.json").write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"Wrote verified bundle identity manifest: {prebaked / 'bundle-identity.json'}")
PY
emit_prebake_progress 6 "finalize_handoff" "Permissions, /etc/profile.d & readiness handoff" "running" 35 "Setting shared permissions and writing /etc/profile.d/magnetar-prebaked.sh"
sudo chmod -R a+rX "$TOOLS_DIR" "$VENV_DIR" "$PREBAKED_DIR"
# Allow runtime workers under any UID to persist Vaxrank reference-proteome caches.
sudo chmod 1777 "$PREBAKED_DIR/cache/vaxrank"

# Expose pre-baked tool paths and caches for login shells (worker.py also sets these directly).
sudo tee /etc/profile.d/magnetar-prebaked.sh >/dev/null <<EOF
export MAGNETAR_PREBAKED_DIR="$PREBAKED_DIR"
export PYENSEMBL_CACHE_DIR="$PREBAKED_DIR/cache/pyensembl"
export MHCFLURRY_DATA_DIR="$PREBAKED_DIR/cache/mhcflurry"
export VAXRANK_REF_PEPTIDES_DIR="$PREBAKED_DIR/cache/vaxrank"
export PATH="$VENV_DIR/bin:$TOOLS_DIR/tools/bin:\$PATH"
EOF

emit_prebake_progress 6 "finalize_handoff" "Permissions, /etc/profile.d & readiness handoff" "done" 100 "Magnetar NativeEnvironment pre-bake complete"
if [[ -n "$PREBAKE_PROGRESS_GCS_URI" ]]; then
  upload_gcs_best_effort "$PREBAKE_PROGRESS_FILE" "$PREBAKE_PROGRESS_GCS_URI"
fi
rm -f /tmp/prebake.log
echo "Magnetar NativeEnvironment pre-bake complete."
