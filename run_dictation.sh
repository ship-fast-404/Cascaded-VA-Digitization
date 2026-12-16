#!/usr/bin/env bash
# Doctor's report dictation (one speaker): voice anonymization without diarization (there is one speaker), then
# digitization of the note (a PDF, digitized page by page) with Gemma 4 31B, as in the OPD run.
#
#   cd ~/Cascaded-VA-Digitization
#   export INPUT_FOLDER=/path/to/input_folder
#   bash run_dictation.sh
#
# NUM_SPEAKERS is not used here: a dictation always has 1 speaker.
# Optional:  export OUTPUT_FOLDER=/path/to/output     (default: the "output" folder inside the project)
# Every other option of cascade.py can be added after "bash run_dictation.sh", e.g.  bash run_dictation.sh --stages anonymize
TASK=dictation
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/run_common.sh"
