# Cascaded Voice Anonymization → OPD-note Digitization

This tool takes a folder of doctor–patient consultations and does two things, one after the other:

1. **Voice anonymization**: it replaces the voice of every speaker in the audio recordings with an anonymous voice.
   The words, the language and the speaker's gender stay the same.
2. **Digitization**: it reads the handwritten OPD note (a photo or scan) and types it out word for word, using the
   Gemma 4 31B AI model.

---

## How to run it (4 commands)

Open the Ubuntu terminal and copy-paste these lines **one at a time**, pressing **Enter** after each one.

**1. Go to the project folder**

```bash
cd ~/Cascaded-VA-Digitization
```

**2. Set the number of speakers in each recording** (2 = doctor + patient)

```bash
export NUM_SPEAKERS=2
```

**3. Set the input folder** (change the path to your own folder)

```bash
export INPUT_FOLDER=/path/to/input_folder
```

**4. Start the pipeline**

```bash
bash run.sh
```

That's it. The terminal shows the progress. When it finishes, it prints a small table and the line `Done in ... min`.
Leave the terminal open while it runs.

**Where are the results?** In the `output` folder inside the project:
`~/Cascaded-VA-Digitization/output/<your input folder name>/`

### Tips

- **Paths with spaces**: put the path in quotes, e.g. `export INPUT_FOLDER="/home/me/my data/batch 1"`.
- **Your folder is on Windows (WSL only)**: you can paste the Windows path as it is, in quotes:
  `export INPUT_FOLDER="C:\Users\me\Desktop\batch1"`. It is converted automatically.
- **Results somewhere else**: before `bash run.sh`, type `export OUTPUT_FOLDER=/path/to/results`.
- **Running another folder later**: repeat steps 1, 3 and 4 with the new path.
- If something goes wrong, the message starting with `ERROR:` says what to fix.

---

## What the input folder must look like

One sub-folder per consultation. Each sub-folder holds 4 audio files, 1 photo of the OPD note and a `metadata.json`
file. The names of the folders and files can be anything.

```
input_folder/
├── consultation_001/
│   ├── mic1.wav            4 audio files (wav, mp3, m4a, flac, ...)
│   ├── mic2.wav
│   ├── mic3.wav
│   ├── mic4.wav
│   ├── opd_note.jpg        1 OPD-note image (jpg, png or pdf)
│   └── metadata.json
├── consultation_002/
│   └── ...
```

## What the output looks like

```
output/<input_folder_name>/
├── anonymized_audios/
│   ├── consultation_001/   mic1.wav ... mic4.wav (anonymized, same names), metadata.json (unchanged copy)
│   └── consultation_002/   ...
├── digitized_Notes/
│   ├── consultation_001/   opd_note_verbatim.txt (the typed-out note), opd_note.jpg (the image)
│   └── consultation_002/   ...
└── logs/                   details of the run (only needed when something goes wrong)
```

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
https://huggingface.co, open https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM and click **Agree**.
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

`run.sh` then uses that model automatically, with `configs/rxbench_small_gpu.yaml`. That file keeps E2B's
per-layer embedding table in CPU memory and the rest of the model on the GPU.

### More options

Add them after `bash run.sh`, e.g. `bash run.sh --pipeline L --language hi`:

| option | default | meaning |
|---|---|---|
| `--pipeline combined\|L` | combined | Seed-VC pipeline of the voice anonymization |
| `--language auto\|hi` | auto | target-voice pool (auto = Whisper language ID) |
| `--speakers-csv FILE` | - | speakers per sub-folder (`folder,num_speakers`), overrides NUM_SPEAKERS |
| `--stages anonymize,digitize` | both | run one stage only, e.g. `--stages digitize` |
| `--precision bf16\|int8\|int4` | bf16 | digitization precision |
| `--keep-work` | off | keep the intermediate files in `<output>/<name>/.work` |

`envs/digitize/bin/python cascade.py --help` lists all of them. Set `DIGITIZE_MODEL=<key>` to override the model
that `setup.sh` recorded.

On the GB10 (unified memory) the cascade drops the page cache of the weight files every 20 s while Gemma runs. This
is what the digitization repo's own `run_verbatim_gemma4.sh` does.

### How it works

`run.sh` starts `cascade.py`. It runs, each as a separate process with its own Python environment:

1. Voice-Anonymization-Framework, exactly as its dataset job does: `src/anonymize_dataset.py stage` →
   `src/diarize.py` (DiariZen) → `src/anonymize.py --groups` (Seed-VC, one target voice per person per sub-folder,
   gender kept) → `src/anonymize_dataset.py collect`.
2. Handwritten-Digitization-Framework-Gemma4: `python -m rxbench run`. Its prompt, settings and pinned model revision
   are unchanged. The model loads once for all notes.

The frameworks need three environments because their libraries conflict. Gemma 4 needs `transformers` 5.x and
`huggingface_hub` ≥ 1.20. Seed-VC is pinned to `transformers` 4.46.3 and `huggingface_hub` < 1.0. DiariZen ships its
own `pyannote.audio` fork with `numpy` 1.26.

| environment | requirements | runs |
|---|---|---|
| `envs/digitize` | `requirements.txt` | `cascade.py` and the digitization |
| `envs/seedvc` | `requirements/seedvc.txt` | staging, Seed-VC conversion, collecting the anonymized audios |
| `envs/diarizen` | `requirements/diarizen.txt` (+ DiariZen and its pyannote fork) | diarization |

`setup.sh` installs [uv](https://docs.astral.sh/uv/) (it provides Python 3.10; conda is not needed), clones the
four code bases into `third_party/` at pinned commits, builds the environments with PyTorch cu130 (x86_64 and
aarch64), and downloads the models.

### Layout

```
run.sh                     the 4th command: runs the whole cascade
setup.sh                   one-time setup
cascade.py                 the orchestrator
requirements.txt           envs/digitize;  requirements/seedvc.txt, requirements/diarizen.txt
configs/model_registry.yaml  gemma4_31b (unchanged from upstream) + gemma4_e4b / gemma4_e2b test models
configs/rxbench_small_gpu.yaml  digitization settings for an 8 GB test GPU
third_party/  envs/  hf_cache/  models/  state/   created by setup.sh (not in git)
output/                    results (not in git)
```

To keep the models on another disk, set `CASCADE_HF_HOME`, `CASCADE_MODELS_DIR` and `CASCADE_ENVS` the same way for
`setup.sh` and `run.sh`.
