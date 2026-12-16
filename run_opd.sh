#!/usr/bin/env bash
# Doctor-patient OPD consultations: voice anonymization (with diarization), then digitization of the handwritten
# OPD note (a PDF, digitized page by page) with Gemma 4 31B.
#
#   cd ~/Cascaded-VA-Digitization
#   export NUM_SPEAKERS=2                       (optional: the MOST speakers per recording; default 4)
#   export INPUT_FOLDER=/path/to/input_folder
#   bash run_opd.sh
#
# Optional:  export OUTPUT_FOLDER=/path/to/output     (default: the "output" folder inside the project)
# Every other option of cascade.py can be added after "bash run_opd.sh", e.g.  bash run_opd.sh --pipeline L
TASK=opd
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/run_common.sh"
