#!/usr/bin/env python
"""
Cascaded pipeline: Voice Anonymization -> Handwritten OPD-note Digitization, on one input folder.

Two tasks (--task):

  opd        doctor-patient consultations (run_opd.sh).
             Input:  <input_folder>/<subfolder>/  4 audio files, 1 handwritten OPD-note image, metadata.json
             Stage 1 runs Voice-Anonymization-Framework exactly as its dataset job does (stage -> DiariZen
             diarization -> Seed-VC conversion with one target voice per person per sub-folder -> collect).
             --num-speakers is the MOST speakers per recording (default 4); diarization may find fewer.
             Stage 2 runs Handwritten-Digitization-Framework-Gemma4 (`python -m rxbench run`) on the note images.

  dictation  the doctor dictating a report, one speaker (run_dictation.sh).
             Input:  <input_folder>/<subfolder>/  audio file(s), metadata.json
             Voice anonymization only, without diarization: Voice-Anonymization-Framework's `--mode whole` converts
             each whole file to one target voice (the same voice for all files of a sub-folder). No digitization.

Output:

    <output>/<input_folder_name>/anonymized_audios/<subfolder>/  anonymized audios (.wav, same names), metadata.json
    <output>/<input_folder_name>/digitized_Notes/<subfolder>/    <image name>_verbatim.txt, the OPD-note image (opd)
    <output>/<input_folder_name>/logs/                           run logs, anonymization_targets.csv, per-note model
                                                                 metadata, cascade_summary.json

Every step runs as a subprocess in its own virtual environment (their dependencies conflict), so the GPU is free
again between steps.

Normally started by run_opd.sh or run_dictation.sh (see README):

    cd <project folder>
    export INPUT_FOLDER=/path/to/input_folder
    bash run_opd.sh            (or: bash run_dictation.sh)

Directly:  envs/digitize/bin/python cascade.py /path/to/input_folder --task opd --num-speakers 4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parent

AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".amr"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".pdf"}
ANON_DIR_NAME = "anonymized_audios"
NOTES_DIR_NAME = "digitized_Notes"


# ---------------------------------------------------------------------------------------------------------------------
# paths (every one can be overridden by an environment variable, see README)
# ---------------------------------------------------------------------------------------------------------------------
def env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


def bin_python(env_dir: Path) -> Path:
    return env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


class Paths:
    def __init__(self) -> None:
        tp = env_path("CASCADE_THIRD_PARTY", PROJECT / "third_party")
        envs = env_path("CASCADE_ENVS", PROJECT / "envs")
        self.voice_repo = env_path("CASCADE_VOICE_REPO", tp / "Voice-Anonymization-Framework")
        self.digit_repo = env_path("CASCADE_DIGIT_REPO", tp / "Handwritten-Digitization-Framework-Gemma4")
        self.seedvc_root = env_path("CASCADE_SEEDVC_ROOT", tp / "seed-vc")
        self.seedvc_py = env_path("CASCADE_SEEDVC_PYTHON", bin_python(envs / "seedvc"))
        self.diarizen_py = env_path("CASCADE_DIARIZEN_PYTHON", bin_python(envs / "diarizen"))
        self.digit_py = env_path("CASCADE_DIGITIZE_PYTHON", bin_python(envs / "digitize"))
        self.models_dir = env_path("CASCADE_MODELS_DIR", PROJECT / "models")        # seedvc_stock/ (combined DiT)
        self.hf_home = env_path("CASCADE_HF_HOME", PROJECT / "hf_cache")            # diarizen/ + hub/ (Gemma 4)
        self.state_dir = env_path("CASCADE_STATE_DIR", PROJECT / "state")
        self.registry = env_path("CASCADE_MODEL_REGISTRY", PROJECT / "configs" / "model_registry.yaml")

    def check(self, need_voice: bool, need_digit: bool) -> list[str]:
        problems = []
        req = []
        if need_voice:
            req += [(self.voice_repo / "src" / "anonymize.py", "Voice-Anonymization-Framework checkout"),
                    (self.seedvc_root / "inference.py", "Seed-VC checkout"),
                    (self.seedvc_py, "seedvc environment"), (self.diarizen_py, "diarizen environment"),
                    (self.hf_home / "diarizen", "DiariZen models")]
        if need_digit:
            req += [(self.digit_repo / "rxbench" / "cli.py", "Handwritten-Digitization-Framework-Gemma4 checkout"),
                    (self.digit_py, "digitize environment"), (self.registry, "model registry")]
        for p, what in req:
            if not p.exists():
                problems.append(f"{what} not found: {p}")
        return problems


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------
def now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def say(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def safe(s: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_-]", "_", s)).strip("_") or "x"


def run_step(cmd: list, log_path: Path, env: dict | None = None, cwd: Path | None = None,
             show: re.Pattern | None = None) -> int:
    """Run one pipeline step; full output goes to log_path, matching lines (and errors) to the terminal."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    full_env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    full_env.update(env or {})
    cmd = [str(c) for c in cmd]
    err_pat = re.compile(r"Traceback|Error|error:|FAILED|MISSING|CHECK|WARNING")
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", env=full_env, cwd=str(cwd) if cwd else None)
        tail: list[str] = []
        for line in proc.stdout:
            log.write(line)
            log.flush()
            tail = (tail + [line])[-40:]
            if (show is not None and show.search(line)) or err_pat.search(line):
                print("    " + line.rstrip()[:300], flush=True)
        rc = proc.wait()
    if rc != 0:
        print(f"    --- last lines of {log_path} ---", flush=True)
        for line in tail[-15:]:
            print("    " + line.rstrip()[:300], flush=True)
    return rc


def gpu_info() -> dict:
    """GPU name / memory (MiB) via nvidia-smi; memory is None on unified-memory machines such as the GB10."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        name, mem = [x.strip() for x in out[0].split(",")[:2]]
        try:
            mem_mib = int(float(mem))
        except ValueError:
            mem_mib = None
        return {"name": name, "memory_mib": mem_mib}
    except Exception:
        return {"name": None, "memory_mib": None}


# ---------------------------------------------------------------------------------------------------------------------
# input discovery
# ---------------------------------------------------------------------------------------------------------------------
def discover(input_dir: Path, expect_audios: int, want_images: bool = True) -> tuple[list[dict], list[str]]:
    """One record per sub-folder: its audios, images and metadata.json. Returns (records, warnings).
    want_images=False (dictation): images are not expected, and any that are there are ignored."""
    records, warnings = [], []
    subs = sorted(p for p in input_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "__MACOSX")))
    loose = [p.name for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXT | IMAGE_EXT]
    if loose:
        warnings.append(f"files directly in {input_dir} (not in a sub-folder) are ignored: {', '.join(loose[:5])}")
    for sub in subs:
        files = sorted(p for p in sub.iterdir() if p.is_file() and not p.name.startswith("."))
        audios = [p for p in files if p.suffix.lower() in AUDIO_EXT]
        images = [p for p in files if p.suffix.lower() in IMAGE_EXT]
        if not want_images:
            if images:
                warnings.append(f"{sub.name}: image file(s) ignored in dictation mode: "
                                f"{', '.join(p.name for p in images[:5])}")
            images = []
        meta = sub / "metadata.json"
        nested = [p for p in sub.iterdir() if p.is_dir() and not p.name.startswith(".")]
        rec = {"name": sub.name, "path": sub, "audios": audios, "images": images,
               "metadata": meta if meta.is_file() else None}
        if expect_audios and len(audios) != expect_audios:
            warnings.append(f"{sub.name}: {len(audios)} audio file(s), expected {expect_audios}")
        if want_images and len(images) != 1:
            warnings.append(f"{sub.name}: {len(images)} OPD-note image(s), expected 1")
        if rec["metadata"] is None:
            warnings.append(f"{sub.name}: no metadata.json")
        if nested:
            warnings.append(f"{sub.name}: nested folders are ignored: {', '.join(p.name for p in nested[:5])}")
        if audios or images:
            records.append(rec)
        else:
            warnings.append(f"{sub.name}: no audio or image files, skipped")
    return records, warnings


# ---------------------------------------------------------------------------------------------------------------------
# stage 1: voice anonymization
# ---------------------------------------------------------------------------------------------------------------------
def stage_anonymize(a, P: Paths, records: list[dict], out_root: Path, work: Path, logs: Path) -> dict:
    t0 = time.time()
    vwork = work / "voice"
    if vwork.exists():
        shutil.rmtree(vwork)
    # Feed the dataset tool a clean view of the input: only the audios of the sub-folders (links, not copies).
    dataset = vwork / "dataset"
    for rec in records:
        if not rec["audios"]:
            continue
        d = dataset / rec["name"]
        d.mkdir(parents=True, exist_ok=True)
        for p in rec["audios"]:
            try:
                os.symlink(p.resolve(), d / p.name)
            except OSError:
                shutil.copy2(p, d / p.name)
    if a.task == "dictation":
        pass   # one speaker per file, always
    elif a.speakers_csv:
        shutil.copy2(a.speakers_csv, dataset / "speakers.csv")
    elif (a.input / "speakers.csv").is_file():
        shutil.copy2(a.input / "speakers.csv", dataset / "speakers.csv")
    if not dataset.exists():
        say("no audio files found: anonymization skipped")
        return {"status": "skipped", "reason": "no audio"}

    src = P.voice_repo / "src"
    log = logs / "voice_anonymization.log"
    tag = f"cascade_{safe(a.input.name)}"
    profile = P.voice_repo / "configs" / "pipelines" / f"{a.pipeline}.env"
    if not profile.is_file():
        sys.exit(f"no pipeline profile {profile}")
    # Seed-VC finds its checkpoints itself (seed-vc/checkpoints); DiariZen gets --cache-dir. Inference stays offline.
    venv = {"HF_HOME": str(P.hf_home), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}

    dictation = a.task == "dictation"
    n_steps = 3 if dictation else 4
    say(f"1/{n_steps} anonymization: staging the audio files")
    rc = run_step([P.seedvc_py, src / "anonymize_dataset.py", "stage", "--dataset", dataset, "--work", vwork,
                   "--num-speakers", a.num_speakers], log, env=venv, show=re.compile(r"^(group|staged|skipped)"))
    if rc:
        return {"status": "failed", "step": "stage", "log": str(log)}

    if dictation:
        say("   dictation: one speaker per file, diarization skipped")
    else:
        say(f"2/4 anonymization: diarization (DiariZen, batch {a.diarize_batch})")
    for lst in ([] if dictation else sorted(vwork.glob("files_n*.txt"))):
        n = lst.stem[len("files_n"):]
        rc = run_step([P.diarizen_py, src / "diarize.py", "--wav-dir", vwork / "wav", "--out-rttm-dir", vwork / "rttm",
                       "--log-dir", vwork / "logs", "--cache-dir", P.hf_home / "diarizen", "--model", a.diarizen_model,
                       "--files", lst, "--max-speakers", n, "--num-speakers", n, "--batch-size", a.diarize_batch,
                       "--no-warmup", "--tag", tag],
                      log, env=venv, cwd=src, show=re.compile(r"\] \[\d+/\d+\] "))
        if rc:
            return {"status": "failed", "step": "diarization", "log": str(log)}

    say(f"{n_steps - 1}/{n_steps} anonymization: voice conversion (Seed-VC, pipeline '{a.pipeline}'"
        f"{', whole file' if dictation else ''})")
    # dictation: --mode whole (whole file -> one target voice, no RTTM); opd: --mode diarized on the DiariZen RTTMs
    mode_args = (["--mode", "whole"] if dictation else
                 ["--mode", "diarized", "--rttm-dir", vwork / "rttm", "--granularity", "segment",
                  "--non-speech", "attenuate", "--attenuate-db", "20"])
    cmd = [P.seedvc_py, src / "anonymize.py", "--seedvc-root", P.seedvc_root, "--profile", profile,
           "--models-dir", P.models_dir, "--wav-dir", vwork / "wav", "--groups", vwork / "manifest.csv",
           *mode_args, "--no-warmup", "--out-dir", vwork / "anon", "--log-dir", vwork / "logs", "--tag", tag,
           "--ref-dir", P.voice_repo / "refs", "--lang", a.language, "--ref-exclude", "", "--loudness", "match"]
    if a.prompt_cap:
        cmd += ["--ref-max-sec", a.prompt_cap]
    rc = run_step(cmd, log, env=venv, show=re.compile(r"\] \[\d+/\d+ | group |gender check|profile"))
    if rc:
        return {"status": "failed", "step": "voice conversion", "log": str(log)}

    say(f"{n_steps}/{n_steps} anonymization: writing anonymized_audios/")
    anon_out = out_root / ANON_DIR_NAME
    rc = run_step([P.seedvc_py, src / "anonymize_dataset.py", "collect", "--work", vwork, "--anon-dir", vwork / "anon",
                   "--out", anon_out, "--group-refs", vwork / "logs" / f"anonymize_{tag}_group_refs.json"],
                  log, env=venv, show=re.compile(r"files ->|MISSING"))
    # the per-person target-voice table belongs with the logs, not inside the audio folders
    targets = anon_out / "anonymization_targets.csv"
    if targets.exists():
        shutil.move(str(targets), logs / "anonymization_targets.csv")
    # metadata.json travels with the anonymized audios, unchanged
    per_folder = {}
    for rec in records:
        d = anon_out / rec["name"]
        if rec["audios"]:
            d.mkdir(parents=True, exist_ok=True)
        if rec["metadata"] is not None:
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(rec["metadata"], d / "metadata.json")
        got = sorted(p.name for p in d.glob("*.wav")) if d.exists() else []
        per_folder[rec["name"]] = {"audios_in": len(rec["audios"]), "audios_out": len(got)}
    flags = []
    if (logs / "anonymization_targets.csv").exists():
        with (logs / "anonymization_targets.csv").open(newline="", encoding="utf-8") as fh:
            flags = [r for r in csv.DictReader(fh) if r.get("check")]
    for f in flags:
        say(f"   check by ear: {f['file']} {f['person']} ({f['check']})")
    if vwork.joinpath("logs").exists():
        shutil.copytree(vwork / "logs", logs / "voice_anonymization_detail", dirs_exist_ok=True)
    status = "ok" if rc == 0 and all(v["audios_in"] == v["audios_out"] for v in per_folder.values()) else "failed"
    return {"status": status, "task": a.task, "pipeline": a.pipeline, "seconds": round(time.time() - t0, 1),
            "folders": per_folder, "check_flags": len(flags), "log": str(log)}


# ---------------------------------------------------------------------------------------------------------------------
# stage 2: digitization
# ---------------------------------------------------------------------------------------------------------------------
def write_rxbench_config(P: Paths, a, dwork: Path, logs: Path) -> Path:
    import yaml  # PyYAML is in the digitize env, which also runs this script
    base = yaml.safe_load((P.digit_repo / "config.yaml").read_text(encoding="utf-8")) or {}
    base.setdefault("paths", {})
    base["paths"].update({
        "experiments_dir": str(dwork / "experiments"),
        "prompt_file": str(P.digit_repo / "prompts" / "model_prompt.txt"),
        "state_dir": str(P.state_dir / "rxbench"),
        "log_dir": str(logs / "digitization_detail"),
        "model_registry": str(P.registry),
        "hf_cache_dir": None,                       # = $HF_HOME/hub, set below
    })
    models = base.setdefault("models", {})
    m = models.setdefault(a.digitize_model, {})
    m.setdefault("image_processing", {"max_soft_tokens": 1120})
    if a.precision:
        m["precision"] = a.precision
    if a.max_new_tokens:
        base.setdefault("generation", {})["max_new_tokens"] = a.max_new_tokens
    if a.rxbench_override:      # e.g. configs/rxbench_small_gpu.yaml: execution settings for a test on a small GPU
        def merge(dst, src):
            for k, v in (src or {}).items():
                if isinstance(v, dict) and isinstance(dst.get(k), dict):
                    merge(dst[k], v)
                else:
                    dst[k] = v
        merge(base, yaml.safe_load(a.rxbench_override.read_text(encoding="utf-8")))
    cfg = dwork / "rxbench_config.yaml"
    cfg.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    return cfg


def is_unified_memory(gpu: dict) -> bool:
    return bool(gpu.get("name") and "GB10" in gpu["name"]) or (gpu.get("name") and gpu.get("memory_mib") is None)


def page_cache_evictor(P: Paths, stop: threading.Event) -> None:
    """GB10 / unified memory: keep the page cache of the weight files from crowding out GPU allocations
    (what the upstream scripts/run_verbatim_gemma4.sh does every 20 s)."""
    script = P.digit_repo / "scripts" / "evict_hf_page_cache.py"
    while not stop.is_set():
        subprocess.run([str(P.digit_py), str(script), str(P.hf_home / "hub")], capture_output=True)
        stop.wait(20)


def stage_digitize(a, P: Paths, records: list[dict], out_root: Path, work: Path, logs: Path, gpu: dict) -> dict:
    t0 = time.time()
    dwork = work / "digitize"
    if dwork.exists():
        shutil.rmtree(dwork)
    images_dir = dwork / "images"
    images_dir.mkdir(parents=True)
    # unique staged names (<subfolder>__<image name>) so that every note maps back to its sub-folder
    staged: dict[str, tuple[dict, Path]] = {}
    for rec in records:
        for img in rec["images"]:
            name = f"{safe(rec['name'])}__{img.name}"
            shutil.copy2(img, images_dir / name)
            staged[name] = (rec, img)
    if not staged:
        say("no OPD-note images found: digitization skipped")
        return {"status": "skipped", "reason": "no images"}

    cfg = write_rxbench_config(P, a, dwork, logs)
    log = logs / "digitization.log"
    env = {"HF_HOME": str(P.hf_home), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "RXBENCH_CONFIG": str(cfg)}
    say(f"digitization: {len(staged)} note image(s) with {a.digitize_model}"
        f"{' at ' + a.precision if a.precision else ''} (model loads once; the first load takes a few minutes)")

    stop = threading.Event()
    evict = a.evict_page_cache == "on" or (a.evict_page_cache == "auto" and is_unified_memory(gpu))
    th = None
    if evict:
        say("   unified memory: evicting the weight-file page cache every 20 s while the model runs")
        th = threading.Thread(target=page_cache_evictor, args=(P, stop), daemon=True)
        th.start()
    cmd = [P.digit_py, "-m", "rxbench", "--config", cfg, "run", "--input-dir", images_dir,
           "--models", a.digitize_model]
    if a.precision:
        cmd += ["--precision", f"{a.digitize_model}={a.precision}"]
    try:
        rc = run_step(cmd, log, env=env, cwd=P.digit_repo,
                      show=re.compile(r"^\[(load|loaded|model|infer|saved|done|run|experiment)|^Batch|load_ok"))
    finally:
        stop.set()
        if th:
            th.join(timeout=60)

    notes_out = out_root / NOTES_DIR_NAME
    meta_dir = logs / "digitization_metadata"
    results: dict[str, dict] = {rec["name"]: {"images": len(rec["images"]), "transcribed": 0, "status": []}
                                for rec in records if rec["images"]}
    exp_root = dwork / "experiments"
    for exp in sorted(exp_root.glob("EXP_*")) if exp_root.exists() else []:
        ej = exp / "experiment.json"
        if not ej.exists():
            continue
        info = json.loads(ej.read_text(encoding="utf-8"))
        fname = (info.get("input") or {}).get("original_filename")
        if fname not in staged:
            continue
        rec, img = staged[fname]
        d = notes_out / rec["name"]
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(images_dir / fname, d / img.name)   # the staged copy: the input may have moved meanwhile
        mdir = exp / a.digitize_model
        raw = mdir / "raw_output.txt"
        meta = json.loads((mdir / "metadata.json").read_text(encoding="utf-8")) if (mdir / "metadata.json").exists() else {}
        status = meta.get("completion_status", "missing")
        page = ((info.get("input") or {}).get("pdf") or {}).get("page_number")
        stem = img.stem + (f"_page{page:03d}" if page and img.suffix.lower() == ".pdf" else "")
        if raw.exists():
            shutil.copy2(raw, d / f"{stem}_verbatim.txt")      # byte for byte, as the model produced it
            if status == "complete":
                results[rec["name"]]["transcribed"] += 1
        if meta:
            meta_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mdir / "metadata.json", meta_dir / f"{safe(rec['name'])}__{stem}.json")
        results[rec["name"]]["status"].append(status)
    for rec in records:   # a note whose run failed still gets its image in place, so the folder is complete
        if rec["images"]:
            d = notes_out / rec["name"]
            d.mkdir(parents=True, exist_ok=True)
            for img in rec["images"]:
                staged_copy = images_dir / f"{safe(rec['name'])}__{img.name}"
                if not (d / img.name).exists():
                    shutil.copy2(staged_copy if staged_copy.exists() else img, d / img.name)
    ok = rc == 0 and all(v["transcribed"] >= v["images"] for v in results.values())
    return {"status": "ok" if ok else "failed", "model": a.digitize_model, "precision": a.precision or "registry default",
            "seconds": round(time.time() - t0, 1), "folders": results, "log": str(log)}


# ---------------------------------------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="input folder: <input>/<subfolder>/<audios, [note image], metadata.json>")
    p.add_argument("--task", choices=["opd", "dictation"], default="opd",
                   help="opd: doctor-patient consultations (diarization + anonymization, then digitization of the "
                        "OPD note); dictation: one speaker, anonymization only, no diarization (default opd)")
    p.add_argument("--output", type=Path, default=PROJECT / "output", help="output root (default: ./output)")
    p.add_argument("--stages", default=None,
                   help="comma-separated: anonymize, digitize (default: opd both, in that order; dictation anonymize)")
    g = p.add_argument_group("voice anonymization")
    g.add_argument("--pipeline", default="combined", choices=["combined", "L"], help="Seed-VC pipeline (default combined)")
    g.add_argument("--language", default="auto", help="auto (Whisper language ID) or a code such as hi")
    g.add_argument("--num-speakers", type=int, default=4,
                   help="opd: the MOST speakers per recording (default 4); diarization finds the actual number up to "
                        "this. Ignored for dictation (always 1)")
    g.add_argument("--speakers-csv", type=Path, help="per-subfolder speaker counts (folder,num_speakers)")
    g.add_argument("--diarize-batch", type=int, default=0,
                   help="DiariZen batch size; 0 = auto (8 on a GPU under 16 GB, else 32)")
    g.add_argument("--prompt-cap", type=float, default=0, help="cap on the target-voice prompt (s); 0 = pipeline's own")
    g.add_argument("--diarizen-model", default="BUT-FIT/diarizen-wavlm-large-s80-md-v2")
    g.add_argument("--expect-audios", type=int, default=None,
                   help="warn when a sub-folder has another count (0 = off; default: opd 4, dictation off)")
    g = p.add_argument_group("digitization")
    g.add_argument("--digitize-model", default=os.environ.get("CASCADE_DIGITIZE_MODEL", "gemma4_31b"),
                   help="model key in configs/model_registry.yaml (default gemma4_31b; gemma4_e4b / gemma4_e2b for "
                        "small-GPU tests)")
    g.add_argument("--precision", default=os.environ.get("CASCADE_PRECISION") or None,
                   help="bf16 | fp16 | int8 | int4 (default: the model's registry default, bf16)")
    g.add_argument("--max-new-tokens", type=int, default=0, help="0 = config.yaml default (8192)")
    g.add_argument("--rxbench-override", type=Path, default=Path(os.environ["CASCADE_RXBENCH_OVERRIDE"])
                   if os.environ.get("CASCADE_RXBENCH_OVERRIDE") else None,
                   help="YAML merged over the digitization config.yaml (e.g. configs/rxbench_small_gpu.yaml)")
    g.add_argument("--evict-page-cache", choices=["auto", "on", "off"], default="auto",
                   help="drop the weight files' page cache during inference (auto = on unified-memory GPUs, e.g. GB10)")
    p.add_argument("--keep-work", action="store_true", help="keep <output>/<name>/.work (intermediate files)")
    a = p.parse_args()
    a.input = a.input.expanduser().resolve()
    a.output = a.output.expanduser().resolve()
    if a.stages is None:
        a.stages = "anonymize" if a.task == "dictation" else "anonymize,digitize"
    a.stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = [s for s in a.stages if s not in ("anonymize", "digitize")]
    if bad:
        p.error(f"unknown stage(s): {bad}")
    if a.task == "dictation":
        if "digitize" in a.stages:
            p.error("dictation has no OPD notes to digitize: use --task opd for digitization")
        if a.speakers_csv:
            p.error("--speakers-csv is for --task opd; dictation is always one speaker")
        a.num_speakers = 1
        if a.expect_audios is None:
            a.expect_audios = 0
    elif a.expect_audios is None:
        a.expect_audios = 4
    if not 1 <= a.num_speakers <= 9:
        p.error("--num-speakers must be 1..9")
    return a


def main() -> int:
    a = parse_args()
    if not a.input.is_dir():
        sys.exit(f"input folder not found: {a.input}")
    P = Paths()
    problems = P.check("anonymize" in a.stages, "digitize" in a.stages)
    if problems:
        print("Setup incomplete (run  bash setup.sh  first):\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2

    gpu = gpu_info()
    if not a.diarize_batch:
        a.diarize_batch = 8 if (gpu["memory_mib"] or 10**9) < 16000 else 32
    out_root = a.output / a.input.name
    logs = out_root / "logs"
    work = out_root / ".work"
    out_root.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)

    records, warnings = discover(a.input, a.expect_audios, want_images=a.task == "opd")
    say(f"task:   {'doctor-patient consultation (OPD)' if a.task == 'opd' else 'doctor dictation'}")
    say(f"input:  {a.input}  ({len(records)} sub-folder(s))")
    say(f"output: {out_root}")
    mem = "" if gpu["memory_mib"] is None else f" ({gpu['memory_mib'] / 1024:.0f} GB)"
    say(f"GPU:    {gpu['name'] or 'none found'}{mem}")
    for w in warnings:
        say(f"WARNING: {w}")
    if not records:
        sys.exit("nothing to do: no sub-folder holds audio or image files"
                 if a.task == "opd" else "nothing to do: no sub-folder holds audio files")

    summary = {"task": a.task, "input": str(a.input), "output": str(out_root), "started": datetime.now(timezone.utc).isoformat(),
               "gpu": gpu, "warnings": warnings, "stages": {}}
    t0 = time.time()
    n_stages = len(a.stages)
    if "anonymize" in a.stages:
        say(f"=== STAGE 1/{n_stages}: voice anonymization ===" if n_stages > 1 else "=== voice anonymization ===")
        summary["stages"]["anonymize"] = stage_anonymize(a, P, records, out_root, work, logs)
        say(f"voice anonymization: {summary['stages']['anonymize']['status']}")
    if "digitize" in a.stages:
        say(f"=== STAGE {n_stages}/{n_stages}: OPD-note digitization ===" if n_stages > 1
            else "=== OPD-note digitization ===")
        summary["stages"]["digitize"] = stage_digitize(a, P, records, out_root, work, logs, gpu)
        say(f"digitization: {summary['stages']['digitize']['status']}")

    summary["seconds"] = round(time.time() - t0, 1)
    (logs / "cascade_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if not a.keep_work and work.exists():
        shutil.rmtree(work, ignore_errors=True)

    print()
    show_notes = a.task == "opd"
    print(f"{'sub-folder':30} {'audios in/out':>14}" + (f" {'notes':>8}" if show_notes else ""))
    an = summary["stages"].get("anonymize", {}).get("folders", {})
    dg = summary["stages"].get("digitize", {}).get("folders", {})
    for rec in records:
        av = an.get(rec["name"])
        dv = dg.get(rec["name"])
        audios = f"{av['audios_in']}/{av['audios_out']}" if av else "-"
        notes = f"{dv['transcribed']}/{dv['images']}" if dv else "-"
        print(f"{rec['name'][:30]:30} {audios:>14}" + (f" {notes:>8}" if show_notes else ""))
    failed = [k for k, v in summary["stages"].items() if v.get("status") == "failed"]
    print(f"\nDone in {summary['seconds'] / 60:.1f} min. Output: {out_root}")
    made = [d + "/" for d in (ANON_DIR_NAME, NOTES_DIR_NAME) if (out_root / d).is_dir()]
    print(f"  {'  '.join(made)}  logs/ (summary: logs/cascade_summary.json)")
    if failed:
        print(f"FAILED stage(s): {', '.join(failed)}. See the logs above.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
