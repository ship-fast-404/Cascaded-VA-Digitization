#!/usr/bin/env bash
# Runs the whole cascade: voice anonymization first, then digitization of the OPD notes.
#
#   cd ~/Cascaded-VA-Digitization
#   export NUM_SPEAKERS=2
#   export INPUT_FOLDER=/path/to/input_folder
#   bash run.sh
#
# Optional:  export OUTPUT_FOLDER=/path/to/output     (default: the "output" folder inside the project)
# Every other option of cascade.py can be added after "bash run.sh", e.g.  bash run.sh --pipeline L
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${CASCADE_ENVS:-$ROOT/envs}/digitize/bin/python"

say()  { echo "$*"; }
fail() { echo; echo "ERROR: $*"; echo; exit 1; }

# ---- the input folder: $INPUT_FOLDER, or the first argument ---------------------------------------------------------
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then INPUT_FOLDER="$1"; shift; fi
[ -n "${INPUT_FOLDER:-}" ] || fail "no input folder. Type:  export INPUT_FOLDER=/path/to/input_folder   then  bash run.sh"

clean_path() {  # strip quotes and a trailing slash; turn a Windows path (C:\...) into its WSL path
  local p="$1"
  p="${p%\"}"; p="${p#\"}"; p="${p%\'}"; p="${p#\'}"
  if [[ "$p" =~ ^[A-Za-z]:[\\/] ]] && command -v wslpath >/dev/null; then p="$(wslpath -u "$p")"; fi
  p="${p/#\~/$HOME}"
  [ "$p" = "/" ] || p="${p%/}"
  echo "$p"
}
INPUT_FOLDER="$(clean_path "$INPUT_FOLDER")"
[ -d "$INPUT_FOLDER" ] || fail "the input folder does not exist: $INPUT_FOLDER
       Check the path (on WSL a Windows folder C:\\Users\\me\\data is /mnt/c/Users/me/data)."
OUTPUT_FOLDER="$(clean_path "${OUTPUT_FOLDER:-$ROOT/output}")"

# ---- number of speakers --------------------------------------------------------------------------------------------
NUM_SPEAKERS="${NUM_SPEAKERS:-2}"
[[ "$NUM_SPEAKERS" =~ ^[1-9]$ ]] || fail "NUM_SPEAKERS must be a number from 1 to 9 (you typed: $NUM_SPEAKERS)"

# ---- setup done? ---------------------------------------------------------------------------------------------------
[ -x "$PY" ] || fail "the setup has not been run yet. Type:  bash setup.sh"

# ---- which digitization model: the one setup.sh downloaded (Gemma 4 31B unless setup was run with --model) -------
MODEL="${DIGITIZE_MODEL:-$(cat "$ROOT/state/digitize_model" 2>/dev/null || echo gemma4_31b)}"
EXTRA=()
if [ "$MODEL" != "gemma4_31b" ] && [ -f "$ROOT/configs/rxbench_small_gpu.yaml" ]; then
  EXTRA+=(--rxbench-override "$ROOT/configs/rxbench_small_gpu.yaml")
fi

say "Input folder : $INPUT_FOLDER"
say "Output folder: $OUTPUT_FOLDER/$(basename "$INPUT_FOLDER")"
say "Speakers     : $NUM_SPEAKERS per recording"
say "Notes model  : $MODEL"
echo
exec "$PY" "$ROOT/cascade.py" "$INPUT_FOLDER" --output "$OUTPUT_FOLDER" --num-speakers "$NUM_SPEAKERS" \
     --digitize-model "$MODEL" "${EXTRA[@]}" "$@"
