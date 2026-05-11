#!/usr/bin/env python3
"""
evaluate_system.py — Full-system evaluation across the test partition of
every dataset folder, with metrics computed per the project's grouping
rules (see DATASET_GROUPS below).

Per-subset, per-model metrics are written to a CSV. Models evaluated:
    freqnet     → frequency_agent (FreqNet)              -> anomaly_score
    npr         → texture_agent   (NPR)                  -> anomaly_score
    efnet       → vlm.py EfficientNet-B4 gan_probability (raw, NOT the slot
                  fusion sees in production — kept for backward comparison)
    vlm         → vlm.py VLMAgent().run(prep).anomaly_score
                  (the blended score actually fed to Bayesian fusion)
    llava       → vlm.py LLaVA-1.5-7b verdict (slow; subsample with --max-per-class)
    geometry    → geometry agent anomaly_score
    biological  → biological-plausibility agent anomaly_score
    metadata    → metadata agent anomaly_score
    fused       → legacy 3-agent fusion {freqnet, npr, efnet}
    mfad        → PRODUCTION 6-agent Bayesian fusion using each agent's
                  anomaly_score (this is the number the orchestrator emits).

GPU placement:
    Single-GPU (default):
        --gpu-fast    physical GPU for the small models   (default 0)
        --gpu-llava   physical GPU for LLaVA              (default 5)

    Multi-GPU (recommended for full eval):
        --gpus 2,3,4,5,7   spawn one worker subprocess per GPU; the dataset
                           groups are partitioned across workers, each worker
                           pins CUDA_VISIBLE_DEVICES to its single GPU and
                           runs the standard per-image pipeline. Worker CSVs
                           are merged into `--output` at the end.

Subset grouping (from project rules):
    1. FaceHQ pool — celebA-HQ_10K + Flickr-Faces-HQ_10K (real)
                    + 100KFake_10K + thispersondoesntexists_10K (fake)
                    evaluated as ONE pool.
    2. GANzoo — every dataset whose folder name contains "GAN", evaluated
                INDIVIDUALLY because each contains both real and fake.
    3. deepfake / deepdetect25 / whichfaceisreal — INDIVIDUAL binary eval.
    4. stable-diffusion-* — fake-only → only recall (TPR) reported.
    5. celeba — real-only → only specificity (1 - FPR) reported as recall_real.
    6. FF++ — every fake variant (Deepfakes, Face2Face, FaceSwap,
              FaceShifter, NeuralTextures, DeepFakeDetection) is paired
              with `original` (real) for a binary evaluation.

CSV columns (binary subsets — full set):
    dataset, subset, kind, model,
    n_real, n_fake, threshold,
    accuracy, balanced_accuracy, f1, precision, recall, fpr, fnr, mcc,
    tn, fp, fn, tp,
    optimal_threshold, youden_j,
    accuracy_opt, balanced_accuracy_opt, f1_opt, precision_opt, recall_opt,
    pr_auc, roc_auc, eer,
    brier, log_loss,
    roc_auc_lo, roc_auc_hi, eer_lo, eer_hi,
    elapsed_sec, errors

CSV columns (fake_only subsets):
    n_fake, threshold, recall   — all others blank.

CSV columns (real_only subsets):
    n_real, threshold, recall_real   — all others blank.

Bootstrap CIs (--bootstrap N, default 0 = off):
    roc_auc_lo, roc_auc_hi, eer_lo, eer_hi at 95 % CI over N resamples.

Usage:
    python evaluate_system.py                             # all models, defaults
    python evaluate_system.py --skip-llava                # FreqNet/NPR/EfNet only
    python evaluate_system.py --max-per-class 200         # subsample for speed
    python evaluate_system.py --models efnet,llava        # subset of models
    python evaluate_system.py --bootstrap 1000            # add 95% CI on AUC/EER
    python evaluate_system.py --gpus 2,3,4,5,7            # multi-GPU dispatch
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional


# ──────────────────────────────────────────────────────────────────────────
# CLI parse FIRST — must set CUDA_VISIBLE_DEVICES before torch is imported.
# ──────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", default="dataset",
                   help="Root containing the dataset folders (default: dataset)")
    p.add_argument("--split", default="test",
                   choices=["test", "train", "val"],
                   help="Split to evaluate (default: test)")
    p.add_argument("--output", default="evaluation_results.csv",
                   help="CSV output path (default: evaluation_results.csv)")
    p.add_argument(
        "--models",
        default="freqnet,npr,efnet,vlm,llava,geometry,biological,metadata,fused,mfad",
        help=("Comma-separated subset of: freqnet,npr,efnet,vlm,llava,"
              "geometry,biological,metadata,fused,mfad. 'mfad' is the "
              "production 6-agent fusion."),
    )
    p.add_argument("--skip-llava", action="store_true",
                   help="Drop llava from --models. Note: 'mfad' uses the "
                        "VLM anomaly_score (which itself runs LLaVA) — pass "
                        "--skip-llava AND drop 'vlm','mfad' to fully avoid it.")
    p.add_argument("--max-per-class", type=int, default=500,
                   help="Cap number of images sampled per class per subset "
                        "(0 = no cap). Default 500 keeps a full LLaVA run "
                        "tractable.")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Decision threshold for fixed-point metrics (default 0.5)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-fast", default="0",
                   help="(single-GPU mode) Physical GPU index for "
                        "FreqNet/NPR/EfficientNet (default 0).")
    p.add_argument("--gpu-llava", default="5",
                   help="(single-GPU mode) Physical GPU index for LLaVA "
                        "(default 5).")
    p.add_argument("--gpus", default="",
                   help="Comma-separated list of physical GPU ids. If more "
                        "than one is given, this script spawns one worker "
                        "subprocess per GPU and partitions the dataset groups "
                        "across them. Example: --gpus 2,3,4,5,7")
    p.add_argument("--limit-subsets", default="",
                   help="If set, evaluate only the comma-separated subset names "
                        "matching this list (substring match).")
    p.add_argument("--bootstrap", type=int, default=0,
                   help="Number of bootstrap resamples for 95%% CI on roc_auc "
                        "and eer. 0 = off (default). Recommended: 1000.")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress per-image progress.")
    p.add_argument("--worker-shard", default="",
                   help=argparse.SUPPRESS)   # internal: '<idx>/<total>'
    return p.parse_args()


_ARGS = _parse_args()


# ──────────────────────────────────────────────────────────────────────────
# Multi-GPU dispatcher — runs BEFORE any torch import.
#
# If --gpus lists more than one GPU and we are not already a worker, fork one
# subprocess per GPU. Each worker re-runs this same script with a single GPU
# pinned via CUDA_VISIBLE_DEVICES and a --worker-shard <idx>/<n> argument so
# it processes only its slice of the dataset groups. The parent waits for
# all workers to exit and then concatenates their CSVs into --output.
# ──────────────────────────────────────────────────────────────────────────

def _parse_gpu_list(s: str) -> list[int]:
    out: list[int] = []
    for tok in (s or "").split(","):
        tok = tok.strip()
        if tok == "":
            continue
        out.append(int(tok))
    return out


_GPU_LIST = _parse_gpu_list(_ARGS.gpus)


def _spawn_workers_and_exit():
    """Multi-GPU launcher. Builds one child per GPU, waits, merges CSVs."""
    import subprocess

    n = len(_GPU_LIST)
    base_args = sys.argv[1:]
    # Strip any caller-supplied --gpus / --worker-shard from argv so we can
    # inject our own per-worker values cleanly.
    clean_args: list[str] = []
    skip_next = False
    for a in base_args:
        if skip_next:
            skip_next = False
            continue
        if a in ("--gpus", "--worker-shard", "--output"):
            skip_next = True
            continue
        if a.startswith("--gpus=") or a.startswith("--worker-shard=") \
                or a.startswith("--output="):
            continue
        clean_args.append(a)

    base_out = Path(_ARGS.output)
    worker_outs: list[Path] = []
    procs: list = []

    print(f"[evaluate_system] multi-GPU dispatch on GPUs {_GPU_LIST} "
          f"(n_workers={n})", flush=True)

    for idx, gpu in enumerate(_GPU_LIST):
        wout = base_out.with_name(
            f"{base_out.stem}.worker{idx}_gpu{gpu}{base_out.suffix}"
        )
        worker_outs.append(wout)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env.pop("VLM_GPU", None)   # let the worker resolve it to cuda:0

        cmd = [
            sys.executable, os.path.abspath(__file__),
            *clean_args,
            "--gpus", "",                       # single-GPU inside worker
            "--gpu-fast", "0",                  # logical 0 inside worker
            "--gpu-llava", "0",
            "--output", str(wout),
            "--worker-shard", f"{idx}/{n}",
        ]
        print(f"  worker {idx}: GPU {gpu} -> {wout.name}", flush=True)
        p = subprocess.Popen(cmd, env=env)
        procs.append(p)

    rc_total = 0
    for p in procs:
        rc_total |= (p.wait() or 0)

    # Merge CSVs
    print(f"[evaluate_system] merging {len(worker_outs)} worker CSVs -> {base_out}",
          flush=True)
    base_out.parent.mkdir(parents=True, exist_ok=True)
    header_written = False
    with base_out.open("w", newline="") as fout:
        for wout in worker_outs:
            if not wout.exists():
                print(f"  warn: missing worker output {wout}", flush=True)
                continue
            with wout.open("r") as fin:
                first = True
                for line in fin:
                    if first:
                        first = False
                        if not header_written:
                            fout.write(line)
                            header_written = True
                        # else: drop duplicate header
                    else:
                        fout.write(line)
    sys.exit(rc_total)


if len(_GPU_LIST) > 1 and not _ARGS.worker_shard:
    _spawn_workers_and_exit()


def _setup_cuda(gpu_fast: str, gpu_llava: str) -> tuple[str, str]:
    """Expose only the requested physical GPUs and remap to logical indices."""
    # Inside a worker, CUDA_VISIBLE_DEVICES has already been pinned by the
    # parent (one physical GPU only). Keep it as-is and resolve everything
    # to logical cuda:0.
    if _ARGS.worker_shard:
        os.environ.setdefault("VLM_GPU", "cuda:0")
        return "cuda:0", "cuda:0"

    visible = sorted({int(gpu_fast), int(gpu_llava)})
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in visible)
    fast_logical  = visible.index(int(gpu_fast))
    llava_logical = visible.index(int(gpu_llava))
    fast_dev  = f"cuda:{fast_logical}"
    llava_dev = f"cuda:{llava_logical}"
    # vlm.py reads VLM_GPU for both EfficientNet and LLaVA.
    os.environ["VLM_GPU"] = llava_dev
    return fast_dev, llava_dev


_FAST_DEV, _LLAVA_DEV = _setup_cuda(_ARGS.gpu_fast, _ARGS.gpu_llava)


# ──────────────────────────────────────────────────────────────────────────
# Heavy imports (after CUDA env is set).
# ──────────────────────────────────────────────────────────────────────────

import numpy as np
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from contracts import PreprocessingResult  # noqa: E402
from agents import preprocessing_agent, frequency_agent, texture_agent  # noqa: E402
# vlm + fusion imported lazily so they don't pay startup cost when not used.


# ──────────────────────────────────────────────────────────────────────────
# Dataset groups  (UNCHANGED)
# ──────────────────────────────────────────────────────────────────────────

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _list_images(d: Path) -> List[Path]:
    if not d.exists():
        return []
    return sorted(p for p in d.rglob("*")
                  if p.suffix.lower() in IMAGE_EXTS)


def make_groups(root: Path, split: str) -> List[dict]:
    """
    Build the evaluation groups per project rules. Each group dict has:
        name        — display name
        kind        — "binary" | "fake_only" | "real_only"
        real_dirs   — list of Path containing real images
        fake_dirs   — list of Path containing fake images
        sources     — list of source dataset folder names (for CSV)
    """
    G: List[dict] = []

    def D(name, cls): return root / name / split / cls

    # 1. FaceHQ pool — combined evaluation
    G.append({
        "name": "FaceHQ_pool",
        "kind": "binary",
        "sources": ["celebA-HQ_10K", "Flickr-Faces-HQ_10K",
                    "100KFake_10K", "thispersondoesntexists_10K"],
        "real_dirs": [D("celebA-HQ_10K", "real"),
                      D("Flickr-Faces-HQ_10K", "real")],
        "fake_dirs": [D("100KFake_10K", "fake"),
                      D("thispersondoesntexists_10K", "fake")],
    })

    # 2. GANzoo — datasets with "GAN" in the name (case-insensitive),
    #    each evaluated INDIVIDUALLY (real + fake within the same folder).
    ganzoo = ["AttGAN", "BEGAN", "CramerGAN", "InfoMaxGAN", "MMDGAN",
              "progan", "RelGAN", "SNGAN", "stargan", "STGAN"]
    for n in ganzoo:
        G.append({
            "name": f"GANzoo/{n}",
            "kind": "binary",
            "sources": [n],
            "real_dirs": [D(n, "real")],
            "fake_dirs": [D(n, "fake")],
        })

    # 3. Mixed individual binary
    for n in ["deepfake", "deepdetect25", "whichfaceisreal"]:
        G.append({
            "name": n,
            "kind": "binary",
            "sources": [n],
            "real_dirs": [D(n, "real")],
            "fake_dirs": [D(n, "fake")],
        })

    # 4. Stable Diffusion — fake-only (recall on the fake class only)
    for n in ["stable-diffusion-face-dataset_512",
              "stable-diffusion-face-dataset_768",
              "stable-diffusion-face-dataset_1024"]:
        G.append({
            "name": n,
            "kind": "fake_only",
            "sources": [n],
            "real_dirs": [],
            "fake_dirs": [D(n, "fake")],
        })

    # 5. celeba — real-only (specificity on the real class only)
    G.append({
        "name": "celeba",
        "kind": "real_only",
        "sources": ["celeba"],
        "real_dirs": [D("celeba", "real")],
        "fake_dirs": [],
    })

    # 6. FF++ — each fake variant paired with `original` real.
    for f in ["Deepfakes", "Face2Face", "FaceSwap", "FaceShifter",
              "NeuralTextures", "DeepFakeDetection"]:
        G.append({
            "name": f"FF++/{f}",
            "kind": "binary",
            "sources": ["original", f],
            "real_dirs": [D("original", "real")],
            "fake_dirs": [D(f, "fake")],
        })

    return G


def _gather(group: dict, max_per_class: int, rng: random.Random
            ) -> tuple[List[Path], List[int]]:
    """Collect (image_path, label 0=real / 1=fake) pairs, capped per class."""
    paths: List[Path] = []
    labels: List[int] = []

    real: List[Path] = []
    for d in group["real_dirs"]:
        real.extend(_list_images(d))
    if max_per_class > 0 and len(real) > max_per_class:
        rng.shuffle(real)
        real = real[:max_per_class]
    paths.extend(real); labels.extend([0] * len(real))

    fake: List[Path] = []
    for d in group["fake_dirs"]:
        fake.extend(_list_images(d))
    if max_per_class > 0 and len(fake) > max_per_class:
        rng.shuffle(fake)
        fake = fake[:max_per_class]
    paths.extend(fake); labels.extend([1] * len(fake))

    return paths, labels


# ──────────────────────────────────────────────────────────────────────────
# Pipeline / model stack  (UNCHANGED)
# ──────────────────────────────────────────────────────────────────────────

class _ModelStack:
    """Lazy-loaded cached model handles for the eval loop."""

    def __init__(self, models: set[str]):
        self.models = set(models)
        self._vlm_agent = None
        self._fuse_fn = None

    def _needs_full_vlm(self) -> bool:
        return bool(self.models & {"vlm", "llava", "mfad"})

    def _run_full_vlm(self, prep: PreprocessingResult):
        if self._vlm_agent is None:
            from agents.vlm import VLMAgent
            self._vlm_agent = VLMAgent()
        return self._vlm_agent.run(prep)

    @staticmethod
    def _llava_p_fake_from(v) -> float:
        verdict = (v.vlm_verdict or "").upper()
        conf = float(v.vlm_confidence or 0.5)
        if "FAKE" in verdict:
            return conf
        if "REAL" in verdict or "AUTHENTIC" in verdict:
            return 1.0 - conf
        return 0.5

    def _fuse(self, scores: dict[str, float]) -> float:
        if self._fuse_fn is None:
            from fusion.bayesian import _fuse_scores  # type: ignore
            self._fuse_fn = _fuse_scores
        return self._fuse_fn(scores) if scores else 0.5

    def predict(self, image_path: str) -> dict[str, float]:
        """Return {model: P(fake)} for every requested model."""
        out: dict[str, float] = {}
        prep = preprocessing_agent.run(image_path)

        if "freqnet" in self.models:
            out["freqnet"] = float(frequency_agent.run(prep).anomaly_score)
        if "npr" in self.models:
            out["npr"] = float(texture_agent.run(prep).anomaly_score)

        if "geometry" in self.models or "mfad" in self.models:
            from agents import geometry as geometry_agent
            out["geometry"] = float(geometry_agent.run(prep).anomaly_score)
        if "biological" in self.models or "mfad" in self.models:
            from agents import biological_plausibility_agent as bio_agent
            out["biological"] = float(bio_agent.run(prep).anomaly_score)
        if "metadata" in self.models or "mfad" in self.models:
            from agents import metadata_agent
            out["metadata"] = float(metadata_agent.run(prep).anomaly_score)

        if "efnet" in self.models:
            from agents.vlm import _run_gradcam_efficientnet
            _, _, p, _ = _run_gradcam_efficientnet(prep.face_crop_380_path)
            out["efnet"] = float(p)

        if self._needs_full_vlm():
            v = self._run_full_vlm(prep)
            if "vlm" in self.models or "mfad" in self.models:
                out["vlm"] = float(v.anomaly_score or 0.5)
            if "llava" in self.models:
                out["llava"] = self._llava_p_fake_from(v)

        if "fused" in self.models:
            base = {}
            if "freqnet" in out: base["frequency"] = out["freqnet"]
            if "npr"     in out: base["texture"]   = out["npr"]
            if "vlm"     in out: base["vlm"]       = out["vlm"]
            if base:
                out["fused"] = float(self._fuse(base))

        if "mfad" in self.models:
            mfad_scores = {
                "geometry":   out.get("geometry"),
                "frequency":  out.get("freqnet"),
                "texture":    out.get("npr"),
                "vlm":        out.get("vlm"),
                "biological": out.get("biological"),
                "metadata":   out.get("metadata"),
            }
            mfad_scores = {k: float(v) for k, v in mfad_scores.items()
                           if v is not None}
            if mfad_scores:
                out["mfad"] = float(self._fuse(mfad_scores))

        return out


# ──────────────────────────────────────────────────────────────────────────
# Metrics helpers
# ──────────────────────────────────────────────────────────────────────────

def _confusion_parts(y_true: np.ndarray,
                     y_pred: np.ndarray) -> tuple[int, int, int, int]:
    """Return (tn, fp, fn, tp) from binary arrays."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return int(tn), int(fp), int(fn), int(tp)


def _eer_from_curve(fpr_c: np.ndarray,
                    tpr_c: np.ndarray) -> float:
    """Textbook EER: average fpr and fnr at the crossing point."""
    fnr_c = 1.0 - tpr_c
    idx = int(np.argmin(np.abs(fpr_c - fnr_c)))
    return float((fpr_c[idx] + fnr_c[idx]) / 2.0)


def _at_threshold(y_true: np.ndarray,
                  y_score: np.ndarray,
                  threshold: float) -> dict:
    """
    All threshold-dependent metrics at a single operating point.
    Returns a flat dict with keys:
        accuracy, balanced_accuracy, f1, precision, recall,
        fpr, fnr, mcc, tn, fp, fn, tp
    """
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = _confusion_parts(y_true, y_pred)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)

    return {
        "accuracy":          float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1":                float(f1_score(y_true, y_pred, zero_division=0)),
        "precision":         float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":            float(recall_score(y_true, y_pred, zero_division=0)),
        "fpr":               fpr,
        "fnr":               fnr,
        "mcc":               float(matthews_corrcoef(y_true, y_pred)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def _youden_optimum(y_true: np.ndarray,
                    y_score: np.ndarray) -> dict:
    """
    Find the threshold that maximises Youden's J = sensitivity + specificity - 1
    = tpr - fpr over the ROC curve, then compute all threshold-dependent
    metrics at that optimal threshold.

    Returns dict with keys:
        optimal_threshold, youden_j,
        accuracy_opt, balanced_accuracy_opt, f1_opt,
        precision_opt, recall_opt
    """
    fpr_c, tpr_c, thresholds = roc_curve(y_true, y_score)
    j_scores = tpr_c - fpr_c          # Youden's J at every ROC point
    best_idx = int(np.argmax(j_scores))
    opt_thr  = float(thresholds[best_idx])
    yj       = float(j_scores[best_idx])

    y_pred_opt = (y_score >= opt_thr).astype(int)
    return {
        "optimal_threshold":    opt_thr,
        "youden_j":             yj,
        "accuracy_opt":         float(accuracy_score(y_true, y_pred_opt)),
        "balanced_accuracy_opt": float(balanced_accuracy_score(y_true, y_pred_opt)),
        "f1_opt":               float(f1_score(y_true, y_pred_opt, zero_division=0)),
        "precision_opt":        float(precision_score(y_true, y_pred_opt, zero_division=0)),
        "recall_opt":           float(recall_score(y_true, y_pred_opt, zero_division=0)),
    }


def _bootstrap_ci(y_true: np.ndarray,
                  y_score: np.ndarray,
                  n_resamples: int,
                  rng_seed: int = 0) -> dict:
    """
    Bootstrap 95 % CI for roc_auc and eer over n_resamples.
    Returns dict with keys: roc_auc_lo, roc_auc_hi, eer_lo, eer_hi.
    """
    rng_bs = np.random.default_rng(rng_seed)
    n = len(y_true)
    aucs: list[float] = []
    eers: list[float] = []

    for _ in range(n_resamples):
        idx = rng_bs.integers(0, n, size=n)
        yt  = y_true[idx]
        ys  = y_score[idx]
        # Skip degenerate resamples (only one class).
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, ys)))
        fpr_c, tpr_c, _ = roc_curve(yt, ys)
        eers.append(_eer_from_curve(fpr_c, tpr_c))

    if not aucs:
        return {"roc_auc_lo": "", "roc_auc_hi": "",
                "eer_lo":     "", "eer_hi":     ""}

    lo, hi = 2.5, 97.5   # 95 % CI
    return {
        "roc_auc_lo": float(np.percentile(aucs, lo)),
        "roc_auc_hi": float(np.percentile(aucs, hi)),
        "eer_lo":     float(np.percentile(eers, lo)),
        "eer_hi":     float(np.percentile(eers, hi)),
    }


# ──────────────────────────────────────────────────────────────────────────
# Top-level metric dispatchers
# ──────────────────────────────────────────────────────────────────────────

def _metrics_binary(y_true: np.ndarray,
                    y_score: np.ndarray,
                    threshold: float,
                    n_bootstrap: int) -> dict:
    """
    Full metric set for a binary (real + fake) subset.

    Threshold-independent (ranking):
        pr_auc, roc_auc, eer,
        brier, log_loss,
        [roc_auc_lo, roc_auc_hi, eer_lo, eer_hi]  — if n_bootstrap > 0

    Fixed operating point (threshold arg):
        accuracy, balanced_accuracy, f1, precision, recall,
        fpr, fnr, mcc, tn, fp, fn, tp

    Youden's-J optimum:
        optimal_threshold, youden_j,
        accuracy_opt, balanced_accuracy_opt, f1_opt, precision_opt, recall_opt
    """
    out: dict = {
        "n_real":     int(np.sum(y_true == 0)),
        "n_fake":     int(np.sum(y_true == 1)),
        "threshold":  threshold,
    }

    # ── threshold-independent ──────────────────────────────────────────────
    out["pr_auc"]    = float(average_precision_score(y_true, y_score))
    out["roc_auc"]   = float(roc_auc_score(y_true, y_score))

    fpr_c, tpr_c, _ = roc_curve(y_true, y_score)
    out["eer"]       = _eer_from_curve(fpr_c, tpr_c)

    # Brier score: mean squared error between probability and 0/1 label.
    out["brier"]     = float(np.mean((y_true - y_score) ** 2))
    # Log-loss: sklearn handles clipping to avoid log(0).
    out["log_loss"]  = float(log_loss(y_true, y_score))

    # Bootstrap CI (optional)
    if n_bootstrap > 0:
        ci = _bootstrap_ci(y_true, y_score, n_bootstrap)
    else:
        ci = {"roc_auc_lo": "", "roc_auc_hi": "",
              "eer_lo":     "", "eer_hi":     ""}
    out.update(ci)

    # ── fixed operating point ─────────────────────────────────────────────
    out.update(_at_threshold(y_true, y_score, threshold))

    # ── Youden's-J optimum ────────────────────────────────────────────────
    out.update(_youden_optimum(y_true, y_score))

    return out


def _metrics_fake_only(y_score: np.ndarray, threshold: float) -> dict:
    """
    Single-class (fake only): only recall (TPR) at fixed threshold is defined.
    All AUC / EER / Brier / LogLoss / Youden / MCC fields are left blank.
    """
    y_pred = (y_score >= threshold).astype(int)
    return {
        "n_real":    0,
        "n_fake":    int(len(y_score)),
        "threshold": threshold,
        "recall":    float(np.mean(y_pred == 1)),
    }


def _metrics_real_only(y_score: np.ndarray, threshold: float) -> dict:
    """
    Single-class (real only): only specificity (= 1 − FPR) at fixed threshold
    is defined, reported as recall_real. All other fields are left blank.
    """
    y_pred = (y_score >= threshold).astype(int)
    return {
        "n_real":      int(len(y_score)),
        "n_fake":      0,
        "threshold":   threshold,
        "recall_real": float(np.mean(y_pred == 0)),   # specificity
    }


# ──────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────

def main():
    args = _ARGS

    # Resolve model selection.
    requested = {m.strip() for m in args.models.split(",") if m.strip()}
    if args.skip_llava:
        requested.discard("llava")
    valid = {"freqnet", "npr", "efnet", "vlm", "llava",
             "geometry", "biological", "metadata", "fused", "mfad"}
    if not requested.issubset(valid):
        bad = requested - valid
        raise SystemExit(f"Unknown models: {bad}. Valid: {sorted(valid)}")
    if "fused" in requested:
        for m in ("freqnet", "npr", "vlm"):
            requested.add(m)
    if "mfad" in requested:
        for m in ("freqnet", "npr", "vlm",
                  "geometry", "biological", "metadata"):
            requested.add(m)

    print(f"[evaluate_system] models = {sorted(requested)}", flush=True)
    print(f"[evaluate_system] fast={_FAST_DEV}  llava={_LLAVA_DEV}",
          flush=True)
    print(f"[evaluate_system] visible CUDA = "
          f"{os.environ.get('CUDA_VISIBLE_DEVICES', '')}", flush=True)
    if args.bootstrap > 0:
        print(f"[evaluate_system] bootstrap CI: {args.bootstrap} resamples",
              flush=True)

    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    root = Path(args.dataset_root)
    groups = make_groups(root, args.split)

    if args.limit_subsets:
        wanted = [s.strip() for s in args.limit_subsets.split(",") if s.strip()]
        groups = [g for g in groups if any(w in g["name"] for w in wanted)]
        print(f"[evaluate_system] limited to subsets: "
              f"{[g['name'] for g in groups]}", flush=True)

    # Worker-shard slice.
    if args.worker_shard:
        try:
            idx_s, n_s = args.worker_shard.split("/")
            shard_idx = int(idx_s); shard_n = int(n_s)
            groups = [g for i, g in enumerate(groups)
                      if i % shard_n == shard_idx]
            print(f"[evaluate_system] worker shard {shard_idx}/{shard_n}: "
                  f"{[g['name'] for g in groups]}", flush=True)
        except Exception as e:
            raise SystemExit(
                f"Bad --worker-shard value '{args.worker_shard}': {e}")

    stack = _ModelStack(requested)

    # ── CSV columns ───────────────────────────────────────────────────────
    # Binary subsets use all columns; single-class subsets emit only the
    # cells that are mathematically defined — the rest are left blank ("").
    cols = [
        # identity
        "dataset", "subset", "kind", "model",
        # counts & operating threshold
        "n_real", "n_fake", "threshold",
        # fixed-threshold metrics (binary only)
        "accuracy", "balanced_accuracy",
        "f1", "precision", "recall",
        "fpr", "fnr", "mcc",
        "tn", "fp", "fn", "tp",
        # Youden's-J optimal threshold (binary only)
        "optimal_threshold", "youden_j",
        "accuracy_opt", "balanced_accuracy_opt",
        "f1_opt", "precision_opt", "recall_opt",
        # threshold-independent / ranking (binary only)
        "pr_auc", "roc_auc", "eer",
        "brier", "log_loss",
        # bootstrap CI (binary only, non-empty when --bootstrap > 0)
        "roc_auc_lo", "roc_auc_hi",
        "eer_lo", "eer_hi",
        # single-class convenience
        "recall_real",
        # housekeeping
        "elapsed_sec", "errors",
    ]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()

        for gi, group in enumerate(groups, 1):
            paths, labels = _gather(group, args.max_per_class, rng)
            n = len(paths)
            if n == 0:
                print(f"[{gi}/{len(groups)}] {group['name']} — "
                      f"no images, skipped", flush=True)
                continue

            print(f"[{gi}/{len(groups)}] {group['name']}  "
                  f"(n_real={labels.count(0)} n_fake={labels.count(1)})",
                  flush=True)

            scores: dict[str, list[float]] = {m: [] for m in requested}
            kept_labels: list[int] = []
            errors: list[str] = []

            t0 = time.perf_counter()
            for i, (path, lbl) in enumerate(zip(paths, labels)):
                try:
                    pred = stack.predict(str(path))
                    for m in requested:
                        if m in pred:
                            scores[m].append(pred[m])
                    kept_labels.append(lbl)
                except Exception as e:
                    errors.append(f"{path.name}: {type(e).__name__}: {e}")
                    if not args.quiet and len(errors) <= 3:
                        traceback.print_exc()
                if (not args.quiet) and (
                        (i + 1) % 25 == 0 or (i + 1) == n):
                    rate = (i + 1) / (time.perf_counter() - t0)
                    print(f"    {i+1}/{n}  ({rate:.1f} img/s)", flush=True)

            elapsed = time.perf_counter() - t0
            y_true = np.asarray(kept_labels, dtype=np.int32)

            for m in requested:
                y = np.asarray(scores[m], dtype=np.float64)
                if len(y) == 0:
                    continue
                # Defensive: truncate y_true if some images errored on one model.
                yt = y_true[: len(y)]

                # ── pick metric function ──────────────────────────────────
                if group["kind"] == "binary":
                    if (yt == 0).sum() == 0 or (yt == 1).sum() == 0:
                        # Degenerate binary — fall back to single-class.
                        if (yt == 1).all():
                            mrow = _metrics_fake_only(y, args.threshold)
                        else:
                            mrow = _metrics_real_only(y, args.threshold)
                    else:
                        mrow = _metrics_binary(yt, y, args.threshold,
                                               args.bootstrap)
                elif group["kind"] == "fake_only":
                    mrow = _metrics_fake_only(y, args.threshold)
                else:   # real_only
                    mrow = _metrics_real_only(y, args.threshold)

                # ── build CSV row (missing keys become "") ────────────────
                row: dict = {
                    "dataset":     ",".join(group["sources"]),
                    "subset":      group["name"],
                    "kind":        group["kind"],
                    "model":       m,
                    "elapsed_sec": f"{elapsed:.1f}",
                    "errors":      len(errors),
                }
                for k, v in mrow.items():
                    row[k] = f"{v:.6f}" if isinstance(v, float) else v
                writer.writerow(row)
                f.flush()

                # ── console summary ───────────────────────────────────────
                summary_keys = [
                    "f1", "precision", "recall", "recall_real",
                    "pr_auc", "roc_auc", "eer",
                    "brier", "log_loss",
                    "mcc", "balanced_accuracy",
                    "fpr", "fnr",
                    "youden_j", "optimal_threshold",
                ]
                summary = "  ".join(
                    f"{k}={mrow[k]:.3f}"
                    for k in summary_keys
                    if k in mrow and isinstance(mrow[k], float)
                )
                print(
                    f"    [{m:>7}]  "
                    f"n={mrow.get('n_real', 0)}+{mrow.get('n_fake', 0)}  "
                    f"{summary}",
                    flush=True,
                )

            if errors:
                print(f"    {len(errors)} errors (first: {errors[0]})",
                      flush=True)

    print(f"\n[evaluate_system] done → {out_path}", flush=True)


if __name__ == "__main__":
    main()