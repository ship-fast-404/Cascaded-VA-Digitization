#!/usr/bin/env bash
# Doctor's report dictation (one speaker): voice anonymization only. No diarization (there is one speaker) and no
# digitization (there is no handwritten note), so the Gemma model is not loaded.
#
#   cd ~/Cascaded-VA-Digitization
#   export INPUT_FOLDER=/path/to/input_folder
#   bash run_dictation.sh
#
# NUM_SPEAKERS is not used here: a dictation always has 1 speaker.
# Optional:  export OUTPUT_FOLDER=/path/to/output     (default: the "output" folder inside the project)
TASK=dictation
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/run_common.sh"
