"""
contracts.py — MFAD Multi-Factor AI Deepfake Detection System
=============================================================
Single source of truth for all agent I/O schemas.

This file defines, in order:

  1.  PYDANTIC MODELS  — strongly-typed I/O contracts. Every agent's `run()`
      consumes a `PreprocessingResult` and returns its own `*Result` model.
      `MasterReport` aggregates them and is the single object handed to
      `report_agent.generate()`.

  2.  LEGACY KEY LISTS — kept ONLY because `fusion/bayesian.py` and a couple
      of stand-alone training scripts still call `validate(dict, KEYS, ...)`.
      They are NOT used by the orchestrator path any more.

  3.  AUTHENTIC_BASELINES + FUSION_WEIGHTS + DECISION_THRESHOLDS — research-
      derived constants used by individual agents and by the fusion stage.

  4.  STUB_TEST_CASE — frozen example values for one historical test image,
      used only by integration tests.

The Pydantic models are the contract; everything else is supporting metadata.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


# ═════════════════════════════════════════════════════════════════════════════
#  PYDANTIC MODELS — the actual I/O contracts
# ═════════════════════════════════════════════════════════════════════════════

# `extra="allow"` is set on every model so that an agent's auxiliary fields
# (debug counters, model-specific extras) survive a round-trip without forcing
# every caller to update the schema in lockstep.
_BASE = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class PreprocessingResult(BaseModel):
    """
    Output of the preprocessing agent. INPUT to every other sub-agent.

    All bbox / face-crop / hash / EXIF preparation lives here so that the
    sub-agents never need to do their own image loading or face detection.
    Each sub-agent receives this whole object and reads the fields it needs.

    Helper methods (`load_image_pil`, `load_image_bgr`, `load_face_crop_pil`)
    return the exact in-memory form each downstream agent expects, so the
    image-loading boilerplate that used to live in every sub-agent now lives
    here on the contract.
    """
    model_config = _BASE

    # — chain of custody —
    image_path: str
    hash_sha256: str = ""
    hash_md5: str = ""

    # — face detection —
    face_bbox: List[int] = Field(default_factory=list)        # [x1, y1, x2, y2] primary
    face_bboxes: List[List[int]] = Field(default_factory=list)  # all faces
    face_count: int = 0
    face_detected: bool = False

    # — derived crops / paths the sub-agents consume —
    # Canonical model inputs — produced once in preprocessing, consumed
    # directly (no further geometric ops) by the model agents. The kind
    # of artefact (scene-resize vs face-crop) is what each model was
    # actually trained on:
    #   • scene_224 → FreqNet (trained on FF++ video frames)
    #   • scene_256 → NPR     (trained on a mix forced to 256×256)
    #   • face_380  → EfficientNet (trained on face crops only)
    face_crop_path: str = ""           # legacy alias = 380×380 face crop
    scene_224_path: str = ""           # FreqNet input
    scene_256_path: str = ""           # NPR input
    face_crop_380_path: str = ""       # EfficientNet (VLM) input + heatmap backdrop
    landmarks_path: Optional[str] = None
    icc_profile: Optional[str] = None

    # — image metadata —
    image_dims: List[int] = Field(default_factory=list)        # [W, H]
    exif_metadata: Dict[str, Any] = Field(default_factory=dict)

    # — preprocessing's own findings —
    ela_score: float = 0.0
    anomaly_score: float = 0.0          # mirrors ela_score (preprocessing has no separate verdict)

    # — bookkeeping —
    preprocessing_json_path: Optional[str] = None
    errors: List[str] = Field(default_factory=list)

    # ── helpers — every form a sub-agent might need ──────────────────────────
    def load_image_pil(self):
        """RGB PIL.Image of the original. Used by frequency, texture, vlm."""
        from PIL import Image
        return Image.open(self.image_path).convert("RGB")

    def load_image_bgr(self):
        """BGR np.ndarray of the original. Used by biological, geometry."""
        import cv2
        img = cv2.imread(self.image_path)
        if img is None:
            raise FileNotFoundError(f"cv2.imread failed for {self.image_path}")
        return img

    def load_face_crop_pil(self):
        """RGB PIL.Image of the legacy normalised face crop (now 380×380)."""
        from PIL import Image
        if not self.face_crop_path:
            raise FileNotFoundError("face_crop_path is empty")
        return Image.open(self.face_crop_path).convert("RGB")

    def load_scene_at(self, size: int):
        """
        RGB PIL.Image of the ORIGINAL image LANCZOS-resized to size×size.
        Used by FreqNet (224) and NPR (256), both of which are trained on
        scene-level frames rather than face crops.
        """
        from PIL import Image
        sized = {
            224: self.scene_224_path,
            256: self.scene_256_path,
        }.get(size, "")
        if not sized:
            raise FileNotFoundError(
                f"No scene resize available at size={size}"
            )
        return Image.open(sized).convert("RGB")

    def load_face_crop_at(self, size: int):
        """
        RGB PIL.Image of the face-cropped square at the requested size.
        Currently only 380 is produced (for EfficientNet); the helper is
        kept generic in case more face-crop sizes are added later.
        """
        from PIL import Image
        sized = {
            380: self.face_crop_380_path,
        }.get(size, "")
        path = sized or self.face_crop_path
        if not path:
            raise FileNotFoundError(
                f"No face crop available at size={size}"
            )
        return Image.open(path).convert("RGB")

    def face_bbox_xyxy(self) -> List[int]:
        """Primary face bbox in [x1, y1, x2, y2] form."""
        return list(self.face_bbox)


class GeometryResult(BaseModel):
    """Output of the geometry agent (§5.1)."""
    model_config = _BASE

    face_bbox: List[int] = Field(default_factory=list)
    symmetry_index: float = 0.0
    jaw_curvature_deg: float = 0.0
    ear_alignment_px: float = 0.0
    philtrum_length_mm: float = 0.0
    landmark_confidence: float = 0.0
    anomaly_score: float = 0.0
    agent_applicable: bool = False
    inter_ocular_dist: float = 0.0
    nasolabial_fold_depth: float = 0.0
    eye_aspect_ratio_l: float = 0.0
    eye_aspect_ratio_r: float = 0.0
    lip_thickness_ratio: Optional[float] = None  # None when mouth closed
    neck_face_boundary: str = ""
    overlay_image_path: Optional[str] = None
    error: Optional[str] = None


class FrequencyResult(BaseModel):
    """Output of the FreqNet frequency agent (§5.2)."""
    model_config = _BASE

    freqnet_fake_probability: float = 0.5
    anomaly_score: float = 0.5
    error: Optional[str] = None


class TextureResult(BaseModel):
    """Output of the NPR texture agent (§5.3)."""
    model_config = _BASE

    npr_fake_probability: float = 0.5
    texture_fake_probability: float = 0.5
    is_fake: bool = False
    anomaly_score: float = 0.5
    model_name: str = "NPR"
    model_version: str = "unknown"
    inference_ms: float = 0.0
    analyst_note: str = ""
    processing_notes: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class VLMResult(BaseModel):
    """Output of the VLM / Grad-CAM agent (§5.4)."""
    model_config = _BASE

    heatmap_path: str = ""
    vlm_caption: str = ""
    vlm_verdict: str = "UNCERTAIN"
    vlm_confidence: float = 0.5
    saliency_score: float = 0.5
    high_activation_regions: List[str] = Field(default_factory=list)
    medium_activation_regions: List[str] = Field(default_factory=list)
    low_activation_regions: List[str] = Field(default_factory=list)
    zone_gan_probability: float = 0.5
    gan_probability: float = 0.5
    anomaly_score: float = 0.5
    error: Optional[str] = None


class BiologicalResult(BaseModel):
    """Output of the biological-plausibility agent (§5.5)."""
    model_config = _BASE

    # raw measurements from analyse_image()
    biou_left: float = 0.5
    biou_right: float = 0.5
    avg_biou: float = 0.5
    iou_reflect: float = 0.0
    solidity: float = 1.0
    convexity: float = 1.0
    aspect: float = 1.0
    hu1: float = 0.0
    landmarks_found: bool = False
    prediction: str = "real"
    # contracts-aligned views (kept in sync inside the agent wrapper)
    pupil_biou: float = 0.5
    corneal_reflex_iou: float = 0.0
    pupil_solidity: float = 1.0
    reflection_count: int = 0
    anomaly_score: float = 0.5
    error: Optional[str] = None


class MetadataResult(BaseModel):
    """Output of the metadata / provenance agent (§5.6 + §7)."""
    model_config = _BASE

    image_path: str = ""
    face_bbox: List[int] = Field(default_factory=list)
    face_bboxes: List[List[int]] = Field(default_factory=list)
    # EXIF
    exif_camera_present: bool = False
    exif_camera_make: Optional[str] = None
    exif_camera_model: Optional[str] = None
    exif_datetime_original: Optional[str] = None
    exif_gps_present: bool = False
    software_tag: Optional[str] = None
    software_flagged: bool = False
    # ELA / forensic
    ela_chi2: float = 0.0
    ela_map_path: Optional[str] = None
    thumbnail_mismatch: bool = False
    prnu_score: float = 0.0
    prnu_absent: bool = False
    jpeg_quantisation_anomaly: bool = False
    # reference-comparison fields (populated only if reference agent ran)
    cosine_dist_authentic: Optional[float] = None
    cosine_dist_fake: Optional[float] = None
    facenet_dist: Optional[float] = None
    arcface_dist: Optional[float] = None
    shape_3dmm_dist: Optional[float] = None
    reference_verdict: Optional[str] = None
    # this agent's own anomaly score
    anomaly_score: float = 0.0
    exif_raw: Dict[str, Any] = Field(default_factory=dict)
    errors: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class FusionResult(BaseModel):
    """Output of bayesian_fusion()."""
    model_config = _BASE

    final_score: float = 0.5
    confidence_interval: List[float] = Field(default_factory=lambda: [0.0, 1.0])
    per_module_scores: Dict[str, float] = Field(default_factory=dict)
    decision: str = "UNCERTAIN"
    interpretation: str = ""
    model_auc_roc: float = 0.983
    false_positive_rate: float = 0.021
    calibration_ece: float = 0.014
    decision_threshold: float = 0.70


class MasterReport(BaseModel):
    """
    The complete artefact handed from master_agent → report_agent.
    The report agent reads ONLY this object — it has no idea where the data
    came from. Adding a new agent = adding a new field here.
    """
    model_config = _BASE

    # case admin
    case_id: str
    timestamp: str
    analyst_name: str
    image_path: str

    # per-agent typed outputs
    preprocessing: PreprocessingResult
    geometry: Optional[GeometryResult] = None
    frequency: Optional[FrequencyResult] = None
    texture: Optional[TextureResult] = None
    vlm: Optional[VLMResult] = None
    biological: Optional[BiologicalResult] = None
    metadata: Optional[MetadataResult] = None

    # fusion + report admin
    fusion: FusionResult
    errors: List[str] = Field(default_factory=list)


class ReportResult(BaseModel):
    """Return value of ReportGenerator.generate()."""
    model_config = _BASE

    report_path: str
    report_id: str
    generated_at: str
    compliance_standards: List[str] = Field(default_factory=list)
    analyst_name: str
    lab_accreditation: str
    hash_sha256_verified: bool


# ═════════════════════════════════════════════════════════════════════════════
#  LEGACY KEY LISTS  — kept for fusion/bayesian.py + stand-alone scripts
# ═════════════════════════════════════════════════════════════════════════════

PREPROCESSING_KEYS = [
    "image_path", "face_bbox", "hash_sha256", "face_crop_path",
    "normalized_path", "landmarks_path",
    "exif_camera_present", "ela_chi2", "thumbnail_mismatch",
    "prnu_absent", "software_tag", "icc_profile",
]

GEOMETRY_KEYS = [
    "symmetry_index", "jaw_curvature_deg", "ear_alignment_px",
    "philtrum_length_mm", "interocular_dist_px", "eye_aspect_ratio_l",
    "eye_aspect_ratio_r", "lip_thickness_ratio", "neck_face_boundary",
    "anomaly_score",
]

FREQUENCY_KEYS = ["freqnet_fake_probability", "anomaly_score"]

TEXTURE_KEYS = [
    "npr_fake_probability", "texture_fake_probability", "is_fake",
    "anomaly_score", "model_name", "model_version", "inference_ms",
    "analyst_note", "processing_notes",
]

BIOLOGICAL_KEYS = [
    "pupil_biou", "corneal_reflex_iou", "pupil_solidity",
    "reflection_count", "anomaly_score",
]

VLM_KEYS = [
    "heatmap_path", "vlm_caption", "vlm_verdict", "vlm_confidence",
    "saliency_score", "high_activation_regions", "medium_activation_regions",
    "low_activation_regions", "zone_gan_probability", "anomaly_score",
]

METADATA_KEYS = [
    "exif_camera_present", "ela_chi2", "thumbnail_mismatch", "prnu_absent",
    "software_tag", "jpeg_quantisation_anomaly", "cosine_dist_authentic",
    "cosine_dist_fake", "facenet_dist", "arcface_dist", "shape_3dmm_dist",
    "reference_verdict", "anomaly_score",
]

FUSION_KEYS = [
    "final_score", "confidence_interval", "per_module_scores", "decision",
    "interpretation", "model_auc_roc", "false_positive_rate",
    "calibration_ece", "decision_threshold",
]

REPORT_KEYS = [
    "report_path", "report_id", "generated_at", "compliance_standards",
    "analyst_name", "lab_accreditation", "hash_sha256_verified",
]

MODULE_SCORE_KEYS = [
    "geometry", "frequency", "texture",
    "vlm", "biological", "metadata",
]

# Frequency / FreqNet covers what was historically labelled `gan_artefact`;
# they are the same signal (CNN classifier on the frequency-domain residual),
# so we intentionally do not list a separate gan_artefact slot here.
FUSION_WEIGHTS = {
    "geometry":     0.15,
    "frequency":    0.25,
    "texture":      0.20,
    "vlm":          0.25,
    "biological":   0.15,
    "metadata":     0.15,
}

DEEPFAKE_THRESHOLD  = 0.70
AUTHENTIC_THRESHOLD = 0.35


def validate(output: dict, keys: list, agent_name: str) -> bool:
    """
    Legacy dict validator. Pydantic models are now the authoritative validator;
    this remains so fusion/bayesian.py and a couple of stand-alone scripts
    don't break.
    """
    missing = [k for k in keys if k not in output]
    if missing:
        raise ValueError(
            f"[contracts] {agent_name} output is missing required keys: {missing}\n"
            f"Got keys: {list(output.keys())}"
        )
    return True


# ═════════════════════════════════════════════════════════════════════════════
#  AUTHENTIC BASELINES — research-derived norms, not case measurements
# ═════════════════════════════════════════════════════════════════════════════

AUTHENTIC_BASELINES = {
    # §5.1 Geometry
    "symmetry_index_min":            0.92,
    "symmetry_index_max":            1.00,
    "jaw_curvature_deg_max":         5.0,
    "ear_alignment_px_max":          3.0,
    "philtrum_length_mm_min":        11.0,
    "philtrum_length_mm_max":        18.0,
    "interocular_dist_px_min":       58.0,
    "interocular_dist_px_max":       72.0,
    "eye_aspect_ratio_min":          0.28,
    "eye_aspect_ratio_max":          0.34,
    "lip_thickness_ratio_min":       0.18,
    "lip_thickness_ratio_max":       0.26,
    # §5.2 Frequency (FreqNet)
    "freqnet_fake_probability_threshold": 0.5,
    # §5.3 Texture
    "emd_max":                       0.08,
    "emd_suspicious":                0.15,
    "emd_anomalous":                 0.20,
    "seam_emd_threshold":            0.15,
    "lbp_uniformity_min":            0.85,
    "lbp_uniformity_critical":       0.70,
    "npr_authentic_max":             0.12,
    "npr_anomalous_min":             0.18,
    "gabor_variance_min":            0.025,
    "gabor_variance_critical":       0.015,
    "color_delta_e_min":             3.0,
    "texture_decision_threshold":    0.70,
    # §5.5 Biological
    "pupil_biou_min":                0.55,
    "corneal_reflex_iou_min":        0.15,
    "pupil_solidity_min":            0.90,
    "reflection_count_min":          4,
    # §7 Reference comparison
    "cosine_dist_same_person_max":   0.40,
}


# ═════════════════════════════════════════════════════════════════════════════
#  STUB TEST CASE — DFA-2025-TC-00471
#  Frozen measurements from one specific deepfake image. Used ONLY for
#  pipeline-flow integration tests. Real images yield different values.
# ═════════════════════════════════════════════════════════════════════════════

STUB_TEST_CASE_DFA_2025_TC_00471 = {
    "final_score":              0.950,
    "confidence_interval":      [0.931, 0.966],
    "model_auc_roc":            0.983,
    "false_positive_rate":      0.021,
    "calibration_ece":          0.014,
    "decision_threshold":       0.70,
    "per_module_scores": {
        "geometry":     0.884,
        "frequency":    0.912,
        "texture":      0.895,
        "vlm":          0.931,
        "biological":   0.826,
        "metadata":     0.973,
    },
    "symmetry_index":           0.74,
    "jaw_curvature_deg":        11.2,
    "ear_alignment_px":         8.7,
    "philtrum_length_mm":       20.4,
    "interocular_dist_px":      64.3,
    "eye_aspect_ratio_l":       0.31,
    "eye_aspect_ratio_r":       0.29,
    "lip_thickness_ratio":      0.22,
    "neck_face_boundary":       "sharp_edge",
    "freqnet_fake_probability": 0.912,
    "jaw_emd":                  0.193,
    "neck_emd":                 0.274,
    "cheek_emd":                0.211,
    "lbp_uniformity":           0.51,
    "rppg_snr":                 0.09,
    "corneal_deviation_deg":    14.3,
    "micro_texture_var":        0.012,
    "vascular_pearson_r":       0.41,
    "cosine_dist_authentic":    0.71,
    "cosine_dist_fake":         0.18,
    "facenet_dist":             0.71,
    "arcface_dist":             0.68,
    "shape_3dmm_dist":          0.58,
}
