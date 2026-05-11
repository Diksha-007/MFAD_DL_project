"""
preprocessing_agent.py
======================
PURPOSE : Compute image integrity data — hashes, face detection,
          normalisation, ELA score.
          Does NOT give any verdict. Just returns raw findings.

INPUT   : image_path (str)
OUTPUT  : saves  outputs/preprocessing/<stem>.json
          returns that JSON file path (str)

JSON output:
{
    "image_path"          : "/abs/path/to/image.jpg",
    "face_bbox"           : [x1, y1, x2, y2],       <- primary (largest) face
    "face_bboxes"         : [[x1,y1,x2,y2], ...],   <- ALL detected faces
    "face_count"          : 2,
    "face_detected"       : true,
    "image_dims"          : [1920, 1080],
    "hash_sha256"         : "a3f9b2...",
    "hash_md5"            : "c4e8a1...",
    "ela_score"           : 0.34,
    "normalised_img_path" : "outputs/preprocessing/photo1_normalised.jpg",
    "exif_metadata"       : { ... },
    "errors"              : []
}

Dependencies:
    pip install Pillow piexif numpy opencv-python langchain langchain-core pydantic
    pip install retina-face mediapipe   # optional — better face detection
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import warnings
from pathlib import Path
from typing import Optional, Type

import numpy as np
from PIL import Image, ImageChops, ImageEnhance
from pydantic import BaseModel, Field

# LangChain wrapper is optional — only needed by
# preprocessing_metadata_agent/pipeline.py. The master_agent flow uses
# `run()` directly and does not require langchain.
try:
    from langchain.tools import BaseTool
    _HAS_LANGCHAIN = True
except ImportError:
    BaseTool = object  # type: ignore[assignment,misc]
    _HAS_LANGCHAIN = False

# Pydantic output contract — what every downstream agent consumes
import sys as _sys, os as _os
_PROJECT_DIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PROJECT_DIR not in _sys.path:
    _sys.path.insert(0, _PROJECT_DIR)
from contracts import PreprocessingResult

# ── optional face detection backends ─────────────────────────────────────────
try:
    from retinaface import RetinaFace
    _HAS_RETINA = True
except ImportError:
    _HAS_RETINA = False

try:
    import mediapipe as mp
    _HAS_MP = True
except ImportError:
    _HAS_MP = False

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

try:
    import piexif
    _HAS_PIEXIF = True
except ImportError:
    _HAS_PIEXIF = False
    warnings.warn("piexif not installed — EXIF metadata skipped.")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("PreprocessingAgent")

OUTPUT_DIR  = Path("outputs/preprocessing")

# Canonical model inputs — produced ONCE here, consumed directly by
# downstream agents (no further geometric ops). The artefact KIND is
# what the corresponding model was trained on:
#
#   scene_224   → FreqNet (frequency_agent). Original FreqNet training
#                 corpus is FF++ video frames (scenes), NOT face crops;
#                 face-cropping degrades accuracy.
#   scene_256   → NPR     (texture_agent). NPR training corpus mixes
#                 face-cropped and scene-level sources, all forced to
#                 256×256; scene-resize matches the dominant condition.
#   face_380    → EfficientNet-B4 (vlm.py grad-cam). train_efficientnet.py
#                 explicitly says "Resize an already face-cropped image";
#                 this is the only model that genuinely wants the face
#                 crop. Doubles as the heat-map backdrop and as the
#                 legacy `face_crop_path` alias.
SCENE_SIZES        = (224, 256)
FACE_CROP_SIZES    = (380,)
LEGACY_FACE_CROP_SIZE = 380

ELA_QUALITY = 75          # lower quality → larger diff → easier to spot edits
ELA_AMPLIFY = 10.0        # amplification for visualisation


# ═════════════════════════════════════════════════════════════════════════════
#  1. HASHING  — chain of custody
# ═════════════════════════════════════════════════════════════════════════════

def _compute_hashes(path: str) -> tuple[str, str]:
    """Compute SHA-256 and MD5 over raw file bytes."""
    sha, md = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65_536), b""):
            sha.update(chunk)
            md.update(chunk)
    return sha.hexdigest(), md.hexdigest()


# ═════════════════════════════════════════════════════════════════════════════
#  2. EXIF  — basic metadata
# ═════════════════════════════════════════════════════════════════════════════

def _extract_exif(path: str) -> dict:
    """Extract readable EXIF tags. Returns empty dict if unavailable."""
    if not _HAS_PIEXIF:
        return {}
    try:
        exif_dict = piexif.load(path)
    except Exception:
        return {}
    out = {}
    for ifd in ("0th", "Exif", "GPS"):
        for tag_id, val in exif_dict.get(ifd, {}).items():
            name = piexif.TAGS[ifd].get(tag_id, {}).get("name", str(tag_id))
            if isinstance(val, bytes):
                try:
                    val = val.decode("utf-8", errors="replace").strip("\x00")
                except Exception:
                    val = val.hex()
            out[name] = val
    return out


# ═════════════════════════════════════════════════════════════════════════════
#  3. FACE DETECTION  — all backends, return all faces sorted largest first
# ═════════════════════════════════════════════════════════════════════════════

def _sort_by_area(bboxes: list[list[int]]) -> list[list[int]]:
    return sorted(bboxes,
                  key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
                  reverse=True)


def _detect_retinaface(path: str) -> list[list[int]]:
    try:
        faces = RetinaFace.detect_faces(path)
        if not isinstance(faces, dict) or not faces:
            return []
        bboxes = []
        for face in faces.values():
            x1, y1, x2, y2 = face["facial_area"]
            bboxes.append([int(x1), int(y1), int(x2), int(y2)])
        return _sort_by_area(bboxes)
    except Exception as e:
        log.warning("RetinaFace: %s", e)
        return []


def _detect_mediapipe(img: Image.Image) -> list[list[int]]:
    try:
        mp_face = mp.solutions.face_detection
        with mp_face.FaceDetection(model_selection=1,
                                   min_detection_confidence=0.5) as det:
            arr    = np.array(img.convert("RGB"))
            result = det.process(arr)
        if not result.detections:
            return []
        h, w   = arr.shape[:2]
        bboxes = []
        for d in result.detections:
            bb = d.location_data.relative_bounding_box
            x1 = max(0, int(bb.xmin * w))
            y1 = max(0, int(bb.ymin * h))
            x2 = min(w, int((bb.xmin + bb.width)  * w))
            y2 = min(h, int((bb.ymin + bb.height) * h))
            if x2 > x1 and y2 > y1:
                bboxes.append([x1, y1, x2, y2])
        return _sort_by_area(bboxes)
    except Exception as e:
        log.warning("MediaPipe: %s", e)
        return []


def _detect_opencv(img: Image.Image) -> list[list[int]]:
    if not _HAS_CV2:
        return []
    try:
        casc  = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        gray  = np.array(img.convert("L"))
        faces = casc.detectMultiScale(gray, scaleFactor=1.1,
                                      minNeighbors=5, minSize=(60, 60))
        if not len(faces):
            return []
        bboxes = [[int(x), int(y), int(x+w), int(y+h)]
                  for x, y, w, h in faces]
        return _sort_by_area(bboxes)
    except Exception as e:
        log.warning("OpenCV: %s", e)
        return []


def _detect_all_faces(path: str,
                      img: Image.Image) -> tuple[list[list[int]], bool]:
    """
    Try RetinaFace → MediaPipe → OpenCV.
    Returns (face_bboxes, face_detected).
    If nothing found, returns full image bbox and face_detected=False.
    """
    bboxes: list[list[int]] = []

    if _HAS_RETINA:
        bboxes = _detect_retinaface(path)
        if bboxes:
            log.info("  RetinaFace: %d face(s)", len(bboxes))

    if not bboxes and _HAS_MP:
        bboxes = _detect_mediapipe(img)
        if bboxes:
            log.info("  MediaPipe: %d face(s)", len(bboxes))

    if not bboxes and _HAS_CV2:
        bboxes = _detect_opencv(img)
        if bboxes:
            log.info("  OpenCV: %d face(s)", len(bboxes))

    if not bboxes:
        log.warning("  No face detected — using full image bbox")
        w, h = img.size
        return [[0, 0, w, h]], False

    return bboxes, True


# ═════════════════════════════════════════════════════════════════════════════
#  4. NORMALISATION
# ═════════════════════════════════════════════════════════════════════════════

def _square_face_crop(img: Image.Image, bbox: list[int],
                      pad_pct: float = 0.15) -> Image.Image:
    """
    Produce a SQUARE RGB face crop centred on `bbox`.

    The square side is `max(bw, bh) * (1 + 2*pad_pct)`. When the square
    overruns the image bounds, reflection padding (BORDER_REFLECT_101) is
    applied to the source image so the returned crop is *always* exactly
    square. This eliminates the aspect-ratio distortion that otherwise
    occurs when the bbox is rectangular and we resize to a square target.

    Returns: RGB PIL.Image of shape (side, side).
    """
    x1, y1, x2, y2 = bbox
    bw, bh         = max(1, x2 - x1), max(1, y2 - y1)
    cx, cy         = (x1 + x2) // 2, (y1 + y2) // 2

    side = int(round(max(bw, bh) * (1.0 + 2.0 * pad_pct)))
    half = side // 2
    side = half * 2  # ensure even

    arr = np.array(img.convert("RGB"))           # H×W×3 RGB ndarray
    H, W = arr.shape[:2]

    left   = max(0, half - cx)
    top    = max(0, half - cy)
    right  = max(0, (cx + half) - W)
    bottom = max(0, (cy + half) - H)

    if left or top or right or bottom:
        if _HAS_CV2:
            arr = cv2.copyMakeBorder(arr, top, bottom, left, right,
                                     cv2.BORDER_REFLECT_101)
        else:
            arr = np.pad(arr, ((top, bottom), (left, right), (0, 0)),
                         mode="reflect")
        cx += left
        cy += top

    crop = arr[cy - half:cy + half, cx - half:cx + half]
    return Image.fromarray(crop)


def _make_efficientnet_input(image_path: str, face_bbox: list[int],
                             stem: str) -> str:
    """
    Build EfficientNet-B4's input EXACTLY as train_efficientnet.py would
    have produced it at validation time. Saved as a 380×380 PNG at
    `outputs/preprocessing/<stem>_face_380.png`. Downstream vlm.py just
    does ToTensor + Normalize on this file.

    Pipeline (replicates train_efficientnet.py:380-427 + 526-532):
      1. cv2.imread(path) → BGR
      2. Apply 25% padding to face_bbox (NOT 15%)
      3. Clip bbox to image bounds — no reflection, matches training
      4. Crop, then cv2.resize to 512×512 with INTER_LANCZOS4
      5. BGR → RGB → PIL
      6. PIL Resize(int(380*1.14))=433 with BILINEAR (torchvision default)
      7. PIL CenterCrop(380)
      8. Save as PNG (lossless)
    """
    out_path = str(OUTPUT_DIR / f"{stem}_face_380.png")

    if not _HAS_CV2:
        # cv2 unavailable — fall back to a pure-PIL approximation. This
        # path is exercised on minimal installs; production always has
        # cv2 because preprocessing's face detection requires it.
        with Image.open(image_path) as src:
            rgb = src.convert("RGB")
        x1, y1, x2, y2 = face_bbox
        bw, bh = x2 - x1, y2 - y1
        px, py = int(bw * 0.25), int(bh * 0.25)
        x1 = max(0, x1 - px); y1 = max(0, y1 - py)
        x2 = min(rgb.width, x2 + px); y2 = min(rgb.height, y2 + py)
        crop = rgb.crop((x1, y1, x2, y2)).resize((512, 512), Image.LANCZOS)
        crop = crop.resize((433, 433), Image.BILINEAR)
        left = (433 - 380) // 2
        crop = crop.crop((left, left, left + 380, left + 380))
        crop.save(out_path, format="PNG")
        return out_path

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"cv2.imread failed for {image_path}")
    H, W = bgr.shape[:2]

    x1, y1, x2, y2 = face_bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px, py = int(bw * 0.25), int(bh * 0.25)
    x1 = max(0, x1 - px); y1 = max(0, y1 - py)
    x2 = min(W, x2 + px); y2 = min(H, y2 + py)

    crop_bgr = bgr[y1:y2, x1:x2]
    crop_512 = cv2.resize(crop_bgr, (512, 512),
                          interpolation=cv2.INTER_LANCZOS4)

    crop_rgb = cv2.cvtColor(crop_512, cv2.COLOR_BGR2RGB)
    pil_512 = Image.fromarray(crop_rgb)

    pil_433 = pil_512.resize((433, 433), Image.BILINEAR)
    left = (433 - 380) // 2
    pil_380 = pil_433.crop((left, left, left + 380, left + 380))

    pil_380.save(out_path, format="PNG")
    return out_path


def _save_scene_resizes(img: Image.Image, stem: str,
                        sizes: tuple[int, ...]) -> dict[int, str]:
    """
    Save `<stem>_scene_<size>.png` — the ORIGINAL image resized to
    size×size with **BILINEAR** interpolation, saved **losslessly** as
    PNG.

    Why BILINEAR: torchvision's `transforms.Resize` defaults to BILINEAR
    on PIL inputs, and that is what train_texture.py val uses. The
    resampling filter changes the spectrum, and the model only ever saw
    bilinear-filtered images at training time.

    Why PNG (not JPEG): JPEG re-encoding (even at q=95/100) introduces
    DCT-quantisation noise that perturbs the model output relative to
    training. PNG preserves bit-exact pixels.
    """
    rgb = img.convert("RGB")
    paths: dict[int, str] = {}
    for size in sizes:
        out = OUTPUT_DIR / f"{stem}_scene_{size}.png"
        rgb.resize((size, size), Image.BILINEAR).save(out, format="PNG")
        paths[size] = str(out)
    return paths


# ═════════════════════════════════════════════════════════════════════════════
#  5. ELA  — Error Level Analysis
# ═════════════════════════════════════════════════════════════════════════════

def _compute_ela(img: Image.Image) -> float:
    """
    Re-save image at ELA_QUALITY and compute mean absolute pixel difference.

    Formula:
        1. Save img as JPEG at quality=75
        2. Reload the saved JPEG
        3. diff = |original - reloaded|  per pixel per channel
        4. ela_score = mean(diff) / 255 * amplify,  clamped to [0, 1]

    Interpretation:
        Unedited regions compress consistently → small diff → low score
        Edited/spliced regions have inconsistent compression → large diff → high score

    Range: 0.0 (clean) → 1.0 (heavily altered)

    NOTE: This score is most meaningful on original JPEG files.
          PNG or heavily recompressed files (WhatsApp) will show inflated scores.
    """
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=ELA_QUALITY)
    buf.seek(0)
    diff      = ImageChops.difference(img.convert("RGB"),
                                      Image.open(buf).convert("RGB"))
    diff_arr  = np.array(diff, dtype=np.float32)
    ela_score = float(np.mean(diff_arr) / 255.0) * ELA_AMPLIFY
    return round(min(1.0, ela_score), 6)


# ═════════════════════════════════════════════════════════════════════════════
#  CORE FUNCTION
# ═════════════════════════════════════════════════════════════════════════════

def run(image_path: str) -> PreprocessingResult:
    """
    Primary typed entry point — runs preprocessing on ONE image and returns
    a `PreprocessingResult` Pydantic object. Every downstream sub-agent
    receives this object as its input contract.

    A JSON snapshot is also written to `outputs/preprocessing/<stem>.json`
    and its path is exposed via `preprocessing_json_path` so legacy callers
    (metadata pipeline, batch_run.py) that still want a path can use it.
    """
    errors   = []
    abs_path = str(Path(image_path).resolve())

    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Image not found: {abs_path}")

    log.info("▶ preprocessing  |  %s", Path(abs_path).name)

    # 1. hashes (on raw bytes before any processing)
    sha256, md5 = _compute_hashes(abs_path)
    log.info("  SHA-256: %s…", sha256[:16])

    # 2. open image
    img = Image.open(abs_path)
    img.load()
    image_dims = list(img.size)   # [W, H]
    log.info("  dims: %s", image_dims)

    # 3. EXIF
    exif_meta = _extract_exif(abs_path)

    # 4. face detection — ALL faces
    face_bboxes, face_detected = _detect_all_faces(abs_path, img)
    face_count = len(face_bboxes) if face_detected else 0
    face_bbox  = face_bboxes[0]   # primary = largest
    log.info("  faces=%d  primary=%s", face_count, face_bbox)

    # 5. ELA score — MUST run on original image before any resizing.
    #    Resizing interpolates pixels and destroys the compression artifacts
    #    that ELA relies on. Always use the raw opened image here.
    try:
        ela_score = _compute_ela(img)
        log.info("  ela_score: %.6f  (on original %s image)", ela_score, image_dims)
    except Exception as e:
        errors.append(f"ela: {e}")
        ela_score = 0.0

    # 6. produce canonical model inputs. This is the ONLY place geometric
    #    resizing happens in the pipeline — downstream DL agents apply
    #    ToTensor + Normalize and feed the model directly.
    #
    #    Two artefact kinds, each replicating its model's training-time
    #    val transform exactly:
    #      • scene_<size>.png — original image BILINEAR-resized to
    #        size×size, saved losslessly (matches train_texture.py val).
    #        Consumed by NPR (256) and FreqNet (224).
    #      • face_380.png     — full EfficientNet val pipeline applied:
    #        cv2 face crop with 25% pad → cv2.resize(512, LANCZOS4) →
    #        PIL Resize(433, BILINEAR) → CenterCrop(380), saved
    #        losslessly (matches train_efficientnet.py val).
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(abs_path).stem

    # Scene-level resizes — NPR (256) and FreqNet (224).
    scene_paths = _save_scene_resizes(img, stem, SCENE_SIZES)
    scene_224_path = scene_paths[224]
    scene_256_path = scene_paths[256]

    # EfficientNet input — full training-pipeline replication.
    try:
        face_crop_380_path = _make_efficientnet_input(abs_path, face_bbox, stem)
    except Exception as e:
        errors.append(f"efficientnet_input: {e}")
        # Fallback: just resize the scene to 380 as a last resort.
        face_crop_380_path = str(OUTPUT_DIR / f"{stem}_face_380.png")
        img.convert("RGB").resize((380, 380), Image.BILINEAR) \
                          .save(face_crop_380_path, format="PNG")

    # Legacy alias — points at the 380 face crop (also the heat-map backdrop).
    norm_img_path = face_crop_380_path

    # ── snapshot dict — kept JSON-serialisable for the legacy json file ──────
    snapshot = {
        "image_path":           abs_path,
        "face_bbox":            face_bbox,
        "face_bboxes":          face_bboxes,
        "face_count":           face_count,
        "face_detected":        face_detected,
        "image_dims":           image_dims,
        "hash_sha256":          sha256,
        "hash_md5":             md5,
        "ela_score":            ela_score,
        "anomaly_score":        ela_score,
        "scene_224_path":       scene_224_path,        # FreqNet
        "scene_256_path":       scene_256_path,        # NPR
        "face_crop_380_path":   face_crop_380_path,    # EfficientNet
        "normalised_img_path":  norm_img_path,         # legacy alias = 380 crop
        "exif_metadata":        exif_meta,
        "errors":               errors,
    }

    json_path = str(OUTPUT_DIR / f"{stem}.json")
    with open(json_path, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)

    log.info("✔ preprocessing done  |  json → %s", json_path)

    # ── Pydantic contract returned to caller ──────────────────────────────────
    return PreprocessingResult(
        image_path=abs_path,
        hash_sha256=sha256,
        hash_md5=md5,
        face_bbox=face_bbox,
        face_bboxes=face_bboxes,
        face_count=face_count,
        face_detected=face_detected,
        face_crop_path=norm_img_path,             # legacy alias = 380 crop
        scene_224_path=scene_224_path,            # FreqNet
        scene_256_path=scene_256_path,            # NPR
        face_crop_380_path=face_crop_380_path,    # EfficientNet
        image_dims=image_dims,
        exif_metadata=exif_meta,
        ela_score=ela_score,
        anomaly_score=ela_score,
        preprocessing_json_path=json_path,
        errors=errors,
    )


def run_preprocessing(image_path: str) -> str:
    """
    Legacy entry point. Runs the typed `run()` and returns the path to the
    JSON snapshot written to `outputs/preprocessing/<stem>.json`.

    Kept because `preprocessing_metadata_agent/pipeline.py` and other
    stand-alone scripts depend on this signature. The orchestrator
    (master_agent.py) uses `run()` directly.
    """
    return run(image_path).preprocessing_json_path or ""


# ═════════════════════════════════════════════════════════════════════════════
#  LANGCHAIN TOOL
# ═════════════════════════════════════════════════════════════════════════════

class PreprocessingInput(BaseModel):
    image_path: str = Field(
        description="Path to the image file to analyse.")


class PreprocessingAgent(BaseTool):
    """
    LangChain tool — always run this FIRST.
    Input  : image_path
    Output : path to JSON file (pass to all subsequent agents)
    """
    name: str = "preprocessing_agent"
    description: str = (
        "Always run this tool FIRST on any image. "
        "Computes SHA-256/MD5 hashes, detects all face bounding boxes, "
        "normalises image to 512x512, computes ELA score (0=clean, 1=altered). "
        "Input: image_path (str). "
        "Output: path to JSON file with keys: "
        "image_path, face_bbox, face_bboxes, face_count, face_detected, "
        "image_dims, hash_sha256, hash_md5, ela_score. "
        "Pass the returned JSON path to all other agents."
    )
    args_schema: Type[BaseModel] = PreprocessingInput

    def _run(self, image_path: str) -> str:
        return run_preprocessing(image_path)

    async def _arun(self, image_path: str) -> str:
        return self._run(image_path)


# ═════════════════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python preprocessing_agent.py <image_path>")
        sys.exit(1)
    out = run_preprocessing(sys.argv[1])
    print(f"\nJSON → {out}\n")
    with open(out) as f:
        data = json.load(f)
    # print without exif clutter
    display = {k: v for k, v in data.items() if k != "exif_metadata"}
    print(json.dumps(display, indent=2))
    print(f"\nFaces : {data['face_count']}")
    for i, b in enumerate(data["face_bboxes"]):
        tag = " ← primary" if i == 0 else ""
        print(f"  Face {i+1} : {b}  ({b[2]-b[0]}×{b[3]-b[1]} px){tag}")
