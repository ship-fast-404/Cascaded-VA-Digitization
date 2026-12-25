# Cascaded Voice Anonymization → OPD-note Digitization

This tool handles two kinds of recordings:

- **Doctor–patient consultations (OPD)**, with `run_opd.sh`.
- **Doctor's report dictation**, with `run_dictation.sh`. Only one person speaks, so there is no speaker separation.

Both do two things, one after the other:

1. **Voice anonymization**: it replaces the voice of every speaker in the audio recordings with an anonymous voice.
   The words, the language and the speaker's gender stay the same.
2. **Digitization**: it reads the PDF of the handwritten note and types out every page word for word, using the
   Gemma 4 31B AI model.

## How it flows

```mermaid
flowchart LR
    IN[/"Input folder<br/>audios + .json files<br/>+ PDF of the note"/]

    IN -->|bash run_opd.sh| D["Find who speaks when<br/>(pyannote)"]
    D --> S["Match the speakers across<br/>the recordings of a consultation"]
    S --> V1["Replace each speaker's voice<br/>(Seed-VC)"]
    IN -->|bash run_dictation.sh| V2["Replace the doctor's voice<br/>(Seed-VC, whole file)"]
    V1 --> A[("anonymized_audios/")]
    V2 --> A
    V1 --> G["Type out every page of the PDF<br/>(Gemma 4 31B)"]
    V2 --> G
    G --> N[("digitized_Notes/")]
```

---

## How to run: doctor–patient consultations (OPD)

Open the Ubuntu terminal and copy-paste these lines **one at a time**, pressing **Enter** after each one.

**1. Go to the project folder**

```bash
cd ~/Cascaded-VA-Digitization
```

**2. Set the most speakers in each recording** (optional: if you skip this line, up to 4 speakers are allowed)

```bash
export NUM_SPEAKERS=2
```

This is a **maximum**, not an exact count. The pipeline finds out by itself how many people actually speak, up to
this number. Use 2 for doctor + patient. Use a higher number if an attendant or relative also speaks.

**3. Set the input folder** (change the path to your own folder)

```bash
export INPUT_FOLDER=/path/to/input_folder
```

**4. Start the pipeline**

```bash
bash run_opd.sh
```

## How to run: doctor dictation (1 speaker)

```bash
cd ~/Cascaded-VA-Digitization
export INPUT_FOLDER=/path/to/input_folder
bash run_dictation.sh
```

There's no speaker setting here: a dictation always has 1 speaker.

---

That's it. The terminal shows the progress. When it finishes, it prints a small table and the line `Done in ... min`.
Leave the terminal open while it runs.

**Where are the results?** In the `output` folder inside the project:
`~/Cascaded-VA-Digitization/output/<your input folder name>/`

### Tips

- **Paths with spaces**: put the path in quotes, e.g. `export INPUT_FOLDER="/home/me/my data/batch 1"`.
- **Your folder is on Windows (WSL only)**: you can paste the Windows path as it is, in quotes:
  `export INPUT_FOLDER="C:\Users\me\Desktop\batch1"`. It is converted automatically.
- **Results somewhere else**: before `bash run_opd.sh` / `bash run_dictation.sh`, type
  `export OUTPUT_FOLDER=/path/to/results`.
- **Running another folder later**: repeat the `cd`, `export INPUT_FOLDER=...` and `bash ...` lines with the new path.
- **`NUM_SPEAKERS` stays set** until you close the terminal. To go back to the default of 4, type
  `unset NUM_SPEAKERS`.
- If something goes wrong, the message starting with `ERROR:` says what to fix.

---

## What the input folder must look like

One sub-folder per consultation (or per dictation). Each sub-folder holds the audio files, the `.json` file(s) and
**one PDF** with the pages of the handwritten note. The names of the folders and files can be anything.

```
input_folder/
├── consultation_001/
│   ├── mic1.wav            4 audio files (wav, mp3, m4a, flac, ...)
│   ├── mic2.wav
│   ├── mic3.wav
│   ├── mic4.wav
│   ├── metadata.json       the .json file(s): any name, any number
│   └── opd_note.pdf        1 PDF of the note images: any number of pages
├── consultation_002/
│   └── ...
```

The same layout is used for `run_opd.sh` and `run_dictation.sh`. A dictation sub-folder holds the audio file(s) of
the doctor dictating instead of the 4 consultation audios; all audio files in one sub-folder get the same anonymous
voice.

- **PDF**: every page of the PDF is typed out, one page at a time. There is no limit on the number of pages; each
  page takes a bit over a minute. A sub-folder without a PDF is still anonymized; it simply gets no digitized notes.
- **`.json` files**: the name does not have to be `metadata.json`. Every `.json` file in the sub-folder is copied to
  the output, unchanged. If there is none, the run continues and prints a warning.
- **Images instead of a PDF**: note images (jpg, png) still work, directly in the sub-folder or inside an image
  folder of any name, in any number. Each image gets its own typed-out note. If a sub-folder holds both a PDF and
  images, all of them are typed out.

## What the output looks like

```
output/<input_folder_name>/
├── anonymized_audios/
│   ├── consultation_001/   mic1.wav ... mic4.wav (anonymized, same names), every .json file (unchanged copies)
│   └── consultation_002/   ...
├── digitized_Notes/
│   ├── consultation_001/
│   │   ├── images/         opd_note.pdf (the PDF of the note, same file name as the input)
│   │   └── verbatim/       opd_note_page001_verbatim.txt, opd_note_page002_verbatim.txt, ... (one per PDF page)
│   └── consultation_002/   ...
└── logs/                   details of the run (only needed when something goes wrong)
```

The sub-folder names and the file names are the same as in the input. Note images given instead of a PDF go to
the same two folders: the images to `images/` (an input image folder keeps its own name) and one
`<image name>_verbatim.txt` per image to `verbatim/`.

---

## One-time setup (only the first time, on a new machine)

This installs everything and downloads the AI models. It takes about 1–2 hours, mostly downloading. Copy-paste
one line at a time.

**1. Get the project** (the person who set up the repository gives you the address):

```bash
cd ~
git clone <repository address> Cascaded-VA-Digitization
cd ~/Cascaded-VA-Digitization
```

**2. Give your Hugging Face access token.** One of the speech models needs a free Hugging Face account. Log in at
https://huggingface.co, open https://huggingface.co/pyannote/speaker-diarization-community-1 and click **Agree**.
Then create a token at https://huggingface.co/settings/tokens and paste it here instead of `hf_xxx`:

```bash
export HF_TOKEN=hf_xxx
```

**3. Run the setup**

```bash
bash setup.sh
```

It ends with `SETUP COMPLETE`. If the internet connection drops, simply run `bash setup.sh` again. It continues
where it stopped.

**Needed on the machine**: Ubuntu (or WSL2 on Windows) with an NVIDIA GPU and its driver installed, `git` and
`curl` (`sudo apt install git curl`), and about 100 GB of free disk space.

---

## For technical users

### Small-GPU test (e.g. an 8 GB laptop)

Gemma 4 31B needs a GB10-class machine. On a small GPU, set up the small model of the same family instead. Its
transcriptions are of lower quality, and it is meant only for testing:

```bash
bash setup.sh --model gemma4_e2b
```

The run scripts then use that model automatically, with `configs/rxbench_small_gpu.yaml`. That file keeps E2B's
per-layer embedding table in CPU memory and the rest of the model on the GPU.

### More options

Add them after `bash run_opd.sh` or `bash run_dictation.sh`, e.g. `bash run_opd.sh --pipeline L --language hi`:

| option | default | meaning |
|---|---|---|
| `--pipeline combined\|L` | combined | Seed-VC pipeline of the voice anonymization |
| `--language auto\|hi` | auto | target-voice pool (auto = Whisper language ID) |
| `--speakers-csv FILE` | - | OPD: most speakers per sub-folder (`folder,num_speakers`), overrides NUM_SPEAKERS |
| `--stages anonymize,digitize` | both | run one stage only, e.g. `--stages digitize` or `--stages anonymize` |
| `--precision bf16\|int8\|int4` | bf16 | digitization precision |
| `--keep-work` | off | keep the intermediate files in `<output>/<name>/.work` |

`envs/digitize/bin/python cascade.py --help` lists all of them. Set `DIGITIZE_MODEL=<key>` to override the model
that `setup.sh` recorded.

On the GB10 (unified memory) the cascade drops the page cache of the weight files every 20 s while Gemma runs. This
is what the digitization repo's own `run_verbatim_gemma4.sh` does.

### How it works

`run_opd.sh` and `run_dictation.sh` both start `cascade.py`, with `--task opd` or `--task dictation` (their shared
part is `scripts/run_common.sh`). Each step runs as a separate process with its own Python environment.

`--task opd`:

1. Voice-Anonymization-Framework, exactly as its dataset job does:
   - `src/anonymize_dataset.py stage`
   - `src/diarize.py`: pyannote `speaker-diarization-community-1` on every file. `NUM_SPEAKERS` (default 4) is a
     ceiling; the model decides how many speakers it hears, the count is never forced.
   - `src/session_speakers.py`: the files of a sub-folder are recordings of one consultation, so they get one common
     list of persons, and every file an RTTM with those persons at the same turns.
   - `src/anonymize.py --groups --mode diarized --trust-labels`: Seed-VC, one target voice per person per sub-folder,
     the same in every file. The gender comes from the framework's classifier on the voice embedding (its weights
     are in the framework, `configs/models/gender_campplus_logreg.json`), with the pitch as a cross-check.
   - `src/anonymize_dataset.py collect`
2. Handwritten-Digitization-Framework-Gemma4: `python -m rxbench run`. Its prompt, settings and pinned model revision
   are unchanged. The model loads once for all notes of all sub-folders; a PDF is rendered page by page (200 dpi)
   and every page is one model call.

`--task dictation`: `src/anonymize_dataset.py stage` (1 speaker) → `src/anonymize.py --groups --mode whole` (the
framework's doctor-dictation mode: the whole file is converted to one target voice, no RTTM, so no diarization is run)
→ `src/anonymize_dataset.py collect`. Then the same digitization step as for `--task opd`.

The frameworks need three environments because their libraries conflict. Gemma 4 needs `transformers` 5.x and
`huggingface_hub` ≥ 1.20. Seed-VC is pinned to `transformers` 4.46.3 and `huggingface_hub` < 1.0. The diarizer needs
`pyannote.audio` 4, which brings its own versions of both.

| environment | requirements | runs |
|---|---|---|
| `envs/digitize` | `requirements.txt` | `cascade.py` and the digitization |
| `envs/seedvc` | `requirements/seedvc.txt` | staging, matching the speakers of a sub-folder, Seed-VC conversion, collecting the anonymized audios |
| `envs/pyannote` | `requirements/pyannote.txt` | diarization |

`setup.sh` installs [uv](https://docs.astral.sh/uv/) (it provides Python 3.10; conda is not needed), clones the
three code bases into `third_party/` at pinned commits, builds the environments with PyTorch cu130 (x86_64 and
aarch64), and downloads the models.

### Layout

```
run_opd.sh                 doctor-patient consultations: anonymization + digitization
run_dictation.sh           doctor dictation: anonymization (no diarization) + digitization
scripts/run_common.sh      the part both run scripts share
setup.sh                   one-time setup
cascade.py                 the orchestrator
requirements.txt           envs/digitize;  requirements/seedvc.txt, requirements/pyannote.txt
configs/model_registry.yaml  gemma4_31b (unchanged from upstream) + gemma4_e4b / gemma4_e2b test models
configs/rxbench_small_gpu.yaml  digitization settings for an 8 GB test GPU
third_party/  envs/  hf_cache/  models/  state/   created by setup.sh (not in git)
output/                    results (not in git)
```

To keep the models on another disk, set `CASCADE_HF_HOME`, `CASCADE_MODELS_DIR` and `CASCADE_ENVS` the same way for
`setup.sh` and the run scripts.
