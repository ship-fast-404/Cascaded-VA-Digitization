# Shared by run_opd.sh and run_dictation.sh (sourced, not run directly). They set TASK=opd or TASK=dictation.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${CASCADE_ENVS:-$ROOT/envs}/digitize/bin/python"
RUN_CMD="bash run_${TASK}.sh"

say()  { echo "$*"; }
fail() { echo; echo "ERROR: $*"; echo; exit 1; }

# ---- the input folder: $INPUT_FOLDER, or the first argument ---------------------------------------------------------
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then INPUT_FOLDER="$1"; shift; fi
[ -n "${INPUT_FOLDER:-}" ] || fail "no input folder. Type:  export INPUT_FOLDER=/path/to/input_folder   then  $RUN_CMD"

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

# ---- setup done? ---------------------------------------------------------------------------------------------------
[ -x "$PY" ] || fail "the setup has not been run yet. Type:  bash setup.sh"

say "Input folder : $INPUT_FOLDER"
say "Output folder: $OUTPUT_FOLDER/$(basename "$INPUT_FOLDER")"

# ---- which digitization model: the one setup.sh downloaded (Gemma 4 31B unless setup was run with --model) -------
MODEL="${DIGITIZE_MODEL:-$(cat "$ROOT/state/digitize_model" 2>/dev/null || echo gemma4_31b)}"
EXTRA=()
if [ "$MODEL" != "gemma4_31b" ] && [ -f "$ROOT/configs/rxbench_small_gpu.yaml" ]; then
  EXTRA+=(--rxbench-override "$ROOT/configs/rxbench_small_gpu.yaml")
fi

if [ "$TASK" = "dictation" ]; then
  # one speaker (the doctor): no diarization. The note PDF is digitized as in the OPD run.
  say "Task         : doctor dictation (1 speaker)"
  say "Notes model  : $MODEL"
  echo
  exec "$PY" "$ROOT/cascade.py" "$INPUT_FOLDER" --task dictation --output "$OUTPUT_FOLDER" \
       --digitize-model "$MODEL" "${EXTRA[@]}" "$@"
fi

# ---- opd: number of speakers = the MOST speakers per recording (diarization finds the actual number) ---------------
NUM_SPEAKERS="${NUM_SPEAKERS:-4}"
[[ "$NUM_SPEAKERS" =~ ^[1-9]$ ]] || fail "NUM_SPEAKERS must be a number from 1 to 9 (you typed: $NUM_SPEAKERS)"

say "Task         : doctor-patient consultation (OPD)"
say "Speakers     : at most $NUM_SPEAKERS per recording"
say "Notes model  : $MODEL"
echo
exec "$PY" "$ROOT/cascade.py" "$INPUT_FOLDER" --task opd --output "$OUTPUT_FOLDER" --num-speakers "$NUM_SPEAKERS" \
     --digitize-model "$MODEL" "${EXTRA[@]}" "$@"
