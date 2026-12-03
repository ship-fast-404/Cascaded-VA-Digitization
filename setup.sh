#!/usr/bin/env bash
# One-time setup of the cascade on Linux (Ubuntu / WSL2 / NVIDIA GB10 DGX OS), from the project folder:
#
#   bash setup.sh                          # everything, digitization model gemma4_31b (63 GB download)
#   bash setup.sh --model gemma4_e2b       # small test model instead (10 GB), e.g. on an 8 GB laptop GPU
#   bash setup.sh --skip-models            # environments and code only
#
# What it does (every step is skipped when already done, so it is safe to re-run):
#   1. clones the four code bases into third_party/ at pinned commits
#   2. builds three Python 3.10 virtual environments with uv (envs/digitize, envs/seedvc, envs/diarizen) from
#      requirements.txt, requirements/seedvc.txt and requirements/diarizen.txt, with PyTorch from $TORCH_INDEX
#   3. downloads the models: Seed-VC (third_party/seed-vc/checkpoints, models/seedvc_stock), DiariZen
#      (hf_cache/diarizen; needs HF_TOKEN, see below) and the Gemma 4 checkpoint (hf_cache/hub)
#
# The DiariZen speaker-embedding model is gated: accept the terms at
#   https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM
# then `export HF_TOKEN=hf_...` (or `hf auth login`) before running this script.
#
# Settings (environment variables): TORCH_INDEX (default cu130), CASCADE_HF_HOME (default ./hf_cache),
# CASCADE_MODELS_DIR (default ./models), CASCADE_ENVS (default ./envs), PYTHON_VERSION (default 3.10).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"

MODEL="gemma4_31b"
DO_MODELS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2;;
    --skip-models) DO_MODELS=0; shift;;
    -h|--help) sed -n '2,22p' "$0"; exit 0;;
    *) echo "unknown option $1"; exit 1;;
  esac
done

# ---- pinned code ---------------------------------------------------------------------------------------------------
VA_URL=https://github.com/ship-fast-404/Voice-Anonymization-Framework.git;          VA_REV=43a2016160fc6f5653a27fcc284c8a6690875027
DG_URL=https://github.com/ship-fast-404/Handwritten-Digitization-Framework-Gemma4.git; DG_REV=c9b5aaa38e428089023e7520eb667e80b7bdbbf6
SV_URL=https://github.com/Plachtaa/seed-vc.git;                                     SV_REV=51383efd921027683c89e5348211d93ff12ac2a8
DZ_URL=https://github.com/BUTSpeechFIT/DiariZen.git;                                DZ_REV=844f5555b0a98acd0931511fc641a8c5b8ba92c7

# ---- PyTorch builds (cu130 has x86_64 and aarch64 wheels; the same pins as Voice-Anonymization-Framework's guide) ---
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
TORCH_DIGITIZE="torch==2.10.0 torchvision==0.25.0"
TORCH_SEEDVC="torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1"
TORCH_DIARIZEN="torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"

TP="$ROOT/third_party"
ENVS="${CASCADE_ENVS:-$ROOT/envs}"
HF="${CASCADE_HF_HOME:-$ROOT/hf_cache}"
MODELS="${CASCADE_MODELS_DIR:-$ROOT/models}"
STATE="${CASCADE_STATE_DIR:-$ROOT/state}"
mkdir -p "$TP" "$ENVS" "$HF" "$MODELS" "$STATE"
log() { echo; echo "=== $(date +%H:%M:%S) $*"; }

# ---- 0. tools ------------------------------------------------------------------------------------------------------
command -v git >/dev/null || { echo "git is required (sudo apt install git)"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  log "installing uv (Python and virtual-environment manager) into ~/.local/bin"
  command -v curl >/dev/null || { echo "curl is required (sudo apt install curl)"; exit 1; }
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | sed 's/^/GPU: /' || echo "WARNING: nvidia-smi not found"

# ---- 1. code -------------------------------------------------------------------------------------------------------
clone() {  # url rev dir [--recurse-submodules]
  local url="$1" rev="$2" dir="$3"; shift 3
  if [ ! -d "$dir/.git" ]; then
    log "cloning $url"
    git clone -q "$@" "$url" "$dir"
  fi
  if [ "$(git -C "$dir" rev-parse HEAD)" != "$rev" ]; then
    git -C "$dir" fetch -q origin "$rev" 2>/dev/null || git -C "$dir" fetch -q origin
    git -C "$dir" checkout -q "$rev"
    [ "${1:-}" = "--recurse-submodules" ] && git -C "$dir" submodule update -q --init --recursive
  fi
  echo "$(basename "$dir") @ $(git -C "$dir" rev-parse --short HEAD)"
}
log "1/3 code"
clone "$VA_URL" "$VA_REV" "$TP/Voice-Anonymization-Framework"
clone "$DG_URL" "$DG_REV" "$TP/Handwritten-Digitization-Framework-Gemma4"
clone "$SV_URL" "$SV_REV" "$TP/seed-vc"
clone "$DZ_URL" "$DZ_REV" "$TP/DiariZen" --recurse-submodules

# ---- 2. environments -----------------------------------------------------------------------------------------------
mkenv() {  # name
  if [ ! -x "$ENVS/$1/bin/python" ]; then
    uv venv -q --python "$PYTHON_VERSION" "$ENVS/$1"
  fi
}
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"     # the CUDA wheels are large; slow links time out at uv's default
pipi() {  # env args...   (retried: a dropped download of a multi-GB wheel should not end the setup)
  local env="$1"; shift
  for attempt in 1 2 3; do
    uv pip install -q --python "$ENVS/$env/bin/python" "$@" && return 0
    echo "   install failed (attempt $attempt of 3), retrying in 10 s"; sleep 10
  done
  return 1
}
pin_file() {  # env -> constraints file holding the env's installed torch versions (keeps them from being replaced)
  "$ENVS/$1/bin/python" - "$STATE/torch_pins_$1.txt" <<'EOF'
import sys, importlib.metadata as m
pins = []
for p in ("torch", "torchvision", "torchaudio"):
    try:
        pins.append(f"{p}=={m.version(p).split('+')[0]}")
    except m.PackageNotFoundError:
        pass
open(sys.argv[1], "w").write("\n".join(pins) + "\n")
EOF
  echo "$STATE/torch_pins_$1.txt"
}

log "2/3 environments (python $PYTHON_VERSION, torch from $TORCH_INDEX)"
if [ ! -f "$ENVS/digitize/.cascade_ok" ]; then
  echo "-- envs/digitize: orchestrator + Handwritten-Digitization-Framework-Gemma4"
  mkenv digitize
  pipi digitize $TORCH_DIGITIZE --index-url "$TORCH_INDEX"
  pipi digitize -r "$ROOT/requirements.txt" -c "$(pin_file digitize)"
  touch "$ENVS/digitize/.cascade_ok"
fi
if [ ! -f "$ENVS/seedvc/.cascade_ok" ]; then
  echo "-- envs/seedvc: Seed-VC voice conversion"
  mkenv seedvc
  pipi seedvc $TORCH_SEEDVC --index-url "$TORCH_INDEX"
  pipi seedvc -r "$ROOT/requirements/seedvc.txt" -c "$(pin_file seedvc)"
  touch "$ENVS/seedvc/.cascade_ok"
fi
if [ ! -f "$ENVS/diarizen/.cascade_ok" ]; then
  echo "-- envs/diarizen: DiariZen diarization"
  mkenv diarizen
  pipi diarizen $TORCH_DIARIZEN --index-url "$TORCH_INDEX"
  PINS="$(pin_file diarizen)"
  pipi diarizen -r "$ROOT/requirements/diarizen.txt" -c "$PINS"
  pipi diarizen -e "$TP/DiariZen" -c "$PINS"
  grep -viE '^(torch|torchaudio|torchvision)([=<>!~ ]|$)' "$TP/DiariZen/constraints.txt" > "$STATE/diarizen_constraints.txt" || true
  cat "$PINS" >> "$STATE/diarizen_constraints.txt"
  pipi diarizen -e "$TP/DiariZen/pyannote-audio" -c "$STATE/diarizen_constraints.txt"
  touch "$ENVS/diarizen/.cascade_ok"
fi
for e in digitize seedvc diarizen; do
  "$ENVS/$e/bin/python" -c "import torch; print(f'envs/$e: torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
done

# ---- 3. models -----------------------------------------------------------------------------------------------------
if [ "$DO_MODELS" = 1 ]; then
  log "3/3 models"
  export HF_HOME="$HF"
  if [ ! -f "$MODELS/seedvc_stock/DiT_uvit_tat_xlsr_ema.pth" ] || [ ! -f "$STATE/seedvc_models_ok" ]; then
    echo "-- Seed-VC models of both pipelines (combined, L) -> third_party/seed-vc/checkpoints, $MODELS/seedvc_stock"
    "$ENVS/seedvc/bin/python" "$TP/Voice-Anonymization-Framework/env/stage_models_seedvc.py" \
        --seedvc-root "$TP/seed-vc" --models-dir "$MODELS"
    touch "$STATE/seedvc_models_ok"
  fi
  if [ ! -f "$STATE/diarizen_models_ok" ]; then
    echo "-- DiariZen models -> $HF/diarizen (the speaker-embedding model is gated: HF_TOKEN must be set)"
    ( cd "$TP/DiariZen" && "$ENVS/diarizen/bin/python" "$TP/Voice-Anonymization-Framework/env/stage_models_diarizen.py" \
        --cache-dir "$HF/diarizen" ) || {
      echo "DiariZen model download failed. Accept https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM,"
      echo "export HF_TOKEN=hf_... and run ./setup.sh again."; exit 1; }
    touch "$STATE/diarizen_models_ok"
  fi
  echo "-- digitization model $MODEL -> $HF/hub"
  "$ENVS/digitize/bin/python" - "$ROOT" "$STATE/rxbench_setup.yaml" <<'EOF'
import sys, yaml
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2])
repo = root / "third_party" / "Handwritten-Digitization-Framework-Gemma4"
cfg = yaml.safe_load((repo / "config.yaml").read_text(encoding="utf-8"))
cfg["paths"].update(model_registry=str(root / "configs" / "model_registry.yaml"),
                    state_dir=str(out.parent / "rxbench"), log_dir=str(out.parent / "rxbench_logs"),
                    experiments_dir=str(out.parent / "rxbench_experiments"),
                    prompt_file=str(repo / "prompts" / "model_prompt.txt"), hf_cache_dir=None)
out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
EOF
  ( cd "$TP/Handwritten-Digitization-Framework-Gemma4" && \
    "$ENVS/digitize/bin/python" -m rxbench --config "$STATE/rxbench_setup.yaml" models download "$MODEL" --yes && \
    "$ENVS/digitize/bin/python" -m rxbench --config "$STATE/rxbench_setup.yaml" models verify "$MODEL" )
fi

echo "$MODEL" > "$STATE/digitize_model"          # run_opd.sh uses the model downloaded here
log "SETUP COMPLETE. To run the pipeline:

  Doctor-patient consultations (OPD):
    cd $ROOT
    export NUM_SPEAKERS=2          (optional: the most speakers per recording; default 4)
    export INPUT_FOLDER=/path/to/input_folder
    bash run_opd.sh

  Doctor dictation (1 speaker):
    cd $ROOT
    export INPUT_FOLDER=/path/to/input_folder
    bash run_dictation.sh"
