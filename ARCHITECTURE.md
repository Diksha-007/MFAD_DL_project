# MFAD System Architecture

> Detailed technical specification of the Multi-Factor AI Deepfake Detection System architecture, design patterns, and component interactions.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Component Design](#3-component-design)
4. [State Management](#4-state-management)
5. [Agent Architecture](#5-agent-architecture)
6. [Fusion Engine](#6-fusion-engine)
7. [Data Flow](#7-data-flow)
8. [Error Handling](#8-error-handling)
9. [Performance Characteristics](#9-performance-characteristics)
10. [Scalability & Extensions](#10-scalability--extensions)

---

## 1. System Overview

### Core Principles

```
┌─────────────────────────────────────────────────────────┐
│        MFAD Architecture Design Principles              │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  1. MODULARITY                                          │
│     - Each agent is independent & testable             │
│     - No inter-agent dependencies                      │
│     - Agents communicate only via shared state         │
│                                                         │
│  2. GRACEFUL DEGRADATION                               │
│     - Single agent failure doesn't crash pipeline      │
│     - Failed agents emit zero-score stubs              │
│     - Fusion proceeds with remaining agents            │
│                                                         │
│  3. CONCURRENCY                                         │
│     - Agents run in parallel (asyncio)                 │
│     - Critical path: preprocess → vLM (bottleneck)    │
│     - Typical end-to-end: ~30 seconds                  │
│                                                         │
│  4. FORENSIC GRADE                                      │
│     - Immutable audit trail (SHA-256)                  │
│     - Chain-of-custody logging                         │
│     - Court-admissible PDF with signatures             │
│                                                         │
│  5. EXPLAINABILITY                                      │
│     - Per-agent scores visible                         │
│     - Fusion logic is deterministic                    │
│     - LLM narration explains findings                  │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 2. High-Level Architecture

### 2.1 Layered Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   PRESENTATION LAYER                    │
│                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │  CLI Tool    │  │  Flask REST  │  │  PDF Report  │ │
│  │              │  │  (web_app.py)│  │  (web page)  │ │
│  └──────────────┘  └──────────────┘  └──────────────┘ │
└────────────────────────┬─────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────┐
│               ORCHESTRATION LAYER                        │
│                                                         │
│  ┌────────────────────────────────────────────────────┐ │
│  │  master_agent.py (LangGraph StateGraph)            │ │
│  │                                                    │ │
│  │  • preprocess_node                                 │ │
│  │  • parallel_analysis_node (asyncio.gather)        │ │
│  │  • fusion_node (Bayesian log-odds)                │ │
│  │  • report_node (PDF + LLM narrative)              │ │
│  │  • abort_node (fatal error handler)               │ │
│  │                                                    │ │
│  └────────────────────────────────────────────────────┘ │
└────────────────────────┬─────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────┐
│                   AGENT LAYER                           │
│                                                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│  │Geometry  │ │Frequency │ │ Texture  │ │   VLM    │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘  │
│                                                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐               │
│  │Biological│ │ Metadata │ │Preprocessing              │
│  └──────────┘ └──────────┘ └──────────┘               │
│                                                         │
│  Each agent:                                           │
│  • Runs in parallel with others                       │
│  • Returns {anomaly_score ∈ [0,1], ...fields}        │
│  • Wrapped as LangChain @tool                         │
│  • Failures caught → zero-score stub                  │
│                                                         │
└────────────────────────┬─────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────┐
│                   FUSION LAYER                          │
│                                                         │
│  ┌────────────────────────────────────────────────────┐ │
│  │  fusion/bayesian.py                                │ │
│  │                                                    │ │
│  │  Input:  {agent_name → anomaly_score}             │ │
│  │  Output: {final_score, decision, CI}              │ │
│  │                                                    │ │
│  │  Method: Log-odds ensemble with bootstrap CI      │ │
│  └────────────────────────────────────────────────────┘ │
└────────────────────────┬─────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────┐
│                 REPORTING LAYER                         │
│                                                         │
│  ┌──────────────────────────────────────────────────┐  │
│  │  report_agent/                                   │  │
│  │  • generate.py (ReportGenerator)                 │  │
│  │  • template.py (ReportLab PDF layout)            │  │
│  │                                                  │  │
│  │  Outputs:                                        │  │
│  │  • 8-section PDF with legal certification        │  │
│  │  • JSON structured data                          │  │
│  │  • Chain-of-custody audit log                    │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### 2.2 Module Dependency Tree

```
master_agent.py (main entry point)
│
├─ contracts.py (validation & schema)
│  ├─ FUSION_WEIGHTS
│  ├─ MODULE_SCORE_KEYS
│  ├─ AUTHENTIC_BASELINES
│  └─ validate(output, keys, agent_name)
│
├─ agents/ (7 forensic modules)
│  ├─ preprocessing_agent.py
│  │  ├─ opencv (cv2.CascadeClassifier)
│  │  ├─ retinaface (RetinaFace detector)
│  │  ├─ mediapipe (FaceMesh)
│  │  └─ dlib (backup detector)
│  │
│  ├─ geometry.py
│  │  ├─ dlib (shape_predictor_68_face_landmarks)
│  │  └─ numpy (geometric computations)
│  │
│  ├─ frequency_agent.py
│  │  ├─ numpy (FFT, DCT)
│  │  ├─ scipy (signal processing)
│  │  └─ sklearn (SVM model from DCT features)
│  │
│  ├─ texture.py
│  │  ├─ numpy (Gram matrices)
│  │  ├─ scipy (Earth Mover's Distance)
│  │  ├─ skimage (LBP, Gabor)
│  │  └─ torch (optional ResNet features)
│  │
│  ├─ vlm.py
│  │  ├─ transformers (LLaVA-1.5-7B from HF)
│  │  ├─ torch
│  │  ├─ PIL
│  │  └─ langchain (integration)
│  │
│  ├─ biological_plausibility_agent.py
│  │  ├─ mediapipe (FaceMesh for pupil/cornea)
│  │  ├─ opencv (contour analysis)
│  │  └─ numpy
│  │
│  └─ metadata_agent.py
│     ├─ pillow (image loading)
│     ├─ exifread (EXIF parsing)
│     └─ skimage (Error Level Analysis)
│
├─ fusion/
│  └─ bayesian.py
│     ├─ numpy (log-odds, sigmoid, clamping)
│     └─ scipy (bootstrap resampling)
│
├─ report_agent/
│  ├─ generate.py
│  │  ├─ langchain (LLM orchestration)
│  │  ├─ ollama (ChatOllama for Mistral-7B)
│  │  └─ uuid (case ID generation)
│  │
│  └─ template.py
│     ├─ reportlab (PDF layout)
│     ├─ pydantic (data validation)
│     └─ matplotlib (heatmaps/radar charts)
│
└─ config.json (runtime configuration)
```

---

## 3. Component Design

### 3.1 Preprocessing Agent

**Role**: Gate & shared crop  
**Inputs**: Image file path  
**Outputs**: Face crop, bounding box, SHA-256 hash  
**Timeout**: 30s  
**Failure Mode**: Aborts entire pipeline

```
Image File
    │
    ├─→ SHA-256 Hash
    │   └─→ Stored in preprocessing.json
    │
    ├─→ Face Detection (cascade, RetinaFace, MediaPipe, dlib)
    │   ├─ If found: Extract crop + bbox
    │   └─ If NOT found: Set preprocess_ok = False
    │       └─ Routes to abort_node (no PDF)
    │
    ├─→ EXIF Extraction
    │   └─→ Stored for metadata agent
    │
    └─→ Preprocessing Output
        ├─ preprocessing_ok: bool
        ├─ face_bbox: [x, y, w, h]
        ├─ face_crop: 512×512 normalized image
        ├─ hash_sha256: string
        ├─ image_dims: [w, h]
        ├─ timestamp: ISO8601
        └─ stored at: outputs/preprocessing/<case_id>.json
```

### 3.2 Geometry Agent (§5.1)

**Role**: Facial structure analysis  
**Inputs**: Face crop, face bbox  
**Outputs**: Symmetry, jaw curvature, eye ratios, etc.

```
Face Crop (512×512)
    │
    ├─→ dlib 68-point Landmark Detection
    │   └─ Returns [x_i, y_i] for i=0..67
    │
    ├─→ Geometric Feature Extraction
    │   ├─ Symmetry Index: L/R eye distance, jaw symmetry
    │   ├─ Jaw Curvature: angle between chin points
    │   ├─ Ear Alignment: perpendicular distance
    │   ├─ Philtrum Length: nose-chin distance
    │   ├─ Interocular Distance: pupil spacing
    │   ├─ Eye Aspect Ratio: (H/W) for each eye
    │   ├─ Lip Thickness Ratio: upper/lower lip
    │   └─ Neck-Face Boundary: contour smoothness
    │
    ├─→ Comparison to Population Norms
    │   ├─ Load: AUTHENTIC_BASELINES from contracts.py
    │   ├─ For each metric m:
    │   │   z_score = (measured - mean) / std
    │   │   anomaly += |z_score| if |z_score| > threshold
    │   └─ Result: anomaly_score ∈ [0, 1]
    │
    └─→ Geometry Output
        ├─ anomaly_score: float
        ├─ symmetry_index: float [0, 1]
        ├─ jaw_curvature_deg: float
        ├─ ear_alignment_px: float
        ├─ philtrum_length: float
        ├─ interocular_dist_px: float
        ├─ eye_aspect_ratio_left: float
        ├─ eye_aspect_ratio_right: float
        ├─ lip_thickness_ratio: float
        └─ neck_face_boundary_smooth: float
```

### 3.3 Frequency Agent (§5.2)

**Role**: GAN frequency artefacts  
**Inputs**: Full image (original size)  
**Outputs**: FFT anomaly, SVM fake probability

```
Full Image
    │
    ├─→ Method A: FFT Radial Spectrum (Durall et al.)
    │   ├─ Convert to grayscale
    │   ├─ Compute 2D FFT
    │   ├─ Average magnitude in annular bands:
    │   │   - Mid band:  [8, 16] px (real ≈ 0 dB, StyleGAN2 ≈ +9 dB)
    │   │   - High band: [16, 32] px
    │   ├─ Compare to expected offsets (from config)
    │   └─ fft_mid_anomaly_db, fft_high_anomaly_db
    │
    ├─→ Method B: DCT/FFT Features + SVM (Frank et al.)
    │   ├─ Divide image into patches
    │   ├─ Extract DCT & FFT coefficients per patch
    │   ├─ Compute features: energy, kurtosis, peak-to-avg
    │   ├─ Normalize with fitted scaler
    │   ├─ SVM inference: svm_fake_probability
    │   └─ Stored in: preprocess_image → extract_features → model
    │
    ├─→ Fusion Inside Agent
    │   └─ anomaly_score = 0.40 × fft_norm + 0.60 × svm_fake_probability
    │
    └─→ Frequency Output
        ├─ anomaly_score: float
        ├─ fft_mid_anomaly_db: float
        ├─ fft_high_anomaly_db: float
        ├─ svm_fake_probability: float
        └─ gan_probability: float (used by fusion as gan_artefact slot)
```

### 3.4 Texture Agent (§5.3)

**Role**: Skin texture & seam consistency  
**Inputs**: Face crop  
**Outputs**: Texture anomaly, seam detection

```
Face Crop (512×512)
    │
    ├─→ Gram Matrix Features
    │   ├─ Extract conv layer activations (ResNet-inspired)
    │   ├─ Compute Gram matrices at 3 scales
    │   ├─ Compare to authentic baseline Gram matrices
    │   └─ gram_matrix_distance: float
    │
    ├─→ LBP (Local Binary Pattern) Uniformity
    │   ├─ Compute LBP for all pixels (radius, points from config)
    │   ├─ Count uniform patterns (< 4 bit transitions)
    │   └─ lbp_uniformity: float [0, 1] (high = authentic)
    │
    ├─→ Earth Mover's Distance (Texture Seams)
    │   ├─ Divide face into zones: jaw, neck, cheek, forehead
    │   ├─ Extract Gabor filter responses per zone
    │   ├─ Compute Wasserstein distance between adjacent zones
    │   ├─ High EMD in boundary zones → seam detected
    │   └─ zone_emd_*: float per zone
    │
    ├─→ Gabor Features
    │   ├─ Filter at multiple orientations & scales
    │   ├─ Compute energy, entropy per orientation
    │   └─ gabor_energy, gabor_entropy: float
    │
    └─→ Texture Output
        ├─ anomaly_score: float
        ├─ gram_matrix_distance: float
        ├─ lbp_uniformity: float
        ├─ seam_detected: bool
        ├─ zone_emd_jaw: float
        ├─ zone_emd_neck: float
        ├─ zone_emd_cheek: float
        ├─ gabor_energy: float
        └─ gabor_entropy: float
```

### 3.5 VLM Agent (§5.4) — LLaVA-1.5-7B

**Role**: Vision-language reasoning  
**Inputs**: Face crop (512×512)  
**Outputs**: Caption, verdict, confidence  
**Timeout**: 120s (model loading + inference)

```
Face Crop (512×512)
    │
    ├─→ LLaVA-1.5-7B Model Load (cached in ~/.cache/huggingface)
    │   └─ Model: llava-hf/llava-1.5-7b-hf (~14 GB)
    │
    ├─→ Forensic Prompt Inference
    │   │
    │   └─ System prompt:
    │       "Analyze this facial image for signs of synthetic generation
    │        or manipulation. Focus on: artifact patterns, texture
    │        inconsistencies, uncanny features. Respond with verdict:
    │        REAL / FAKE / UNCERTAIN"
    │
    ├─→ Generation
    │   ├─ Max tokens: 256
    │   ├─ Temperature: 0.7
    │   └─ Output: vlm_caption (free-form reasoning)
    │
    ├─→ Parse Verdict
    │   ├─ If caption contains "REAL": vlm_verdict = "REAL"
    │   ├─ If caption contains "FAKE": vlm_verdict = "FAKE"
    │   └─ Else: vlm_verdict = "UNCERTAIN"
    │       → confidence_adjustment (lower CI bounds)
    │
    ├─→ Grad-CAM Heatmap (Future: EfficientNet-B4 integration)
    │   ├─ Hook into model layer
    │   ├─ Compute gradient w.r.t. output logits
    │   ├─ Generate saliency map
    │   └─ Classify zones: high/medium/low artifact density
    │
    └─→ VLM Output
        ├─ anomaly_score: float
        ├─ vlm_caption: string
        ├─ vlm_verdict: "REAL" | "FAKE" | "UNCERTAIN"
        ├─ vlm_confidence: float [0, 1]
        ├─ saliency_score: float
        ├─ zone_gan_probability: float
        ├─ high_artifact_zones: list
        ├─ medium_artifact_zones: list
        ├─ low_artifact_zones: list
        └─ heatmap_path: str (path to saved PNG)
```

### 3.6 Biological Agent (§5.5)

**Role**: Pupil shape & corneal reflection  
**Inputs**: Face crop + landmarks  
**Outputs**: BIoU, corneal reflection IoU

```
Face Crop + 468 MediaPipe Landmarks
    │
    ├─→ Pupil Detection & BIoU (Biologically-inspired IoU)
    │   ├─ Extract eye region for left & right eyes
    │   ├─ Detect pupil boundary via contour analysis
    │   ├─ Compute pupil shape (ellipse fitting)
    │   ├─ Compute BIoU: intersection / union
    │   │   - Authentic eyes: BIoU ≈ 0.85–0.95
    │   │   - Synthetic eyes: BIoU < 0.70
    │   ├─ Per eye: biou_left, biou_right
    │   └─ Aggregate: biou_avg = mean(left, right)
    │
    ├─→ Corneal Reflection (Specular Highlight)
    │   ├─ Detect bright blobs (specularity)
    │   ├─ For each eye, measure IoU w.r.t. expected pupil location
    │   │   - Authentic: corneal reflection above pupil, IoU ≈ 0.2–0.4
    │   │   - Synthetic: misaligned or missing
    │   ├─ iou_reflect_left, iou_reflect_right
    │   └─ Aggregate: iou_reflect_avg = mean(left, right)
    │
    ├─→ Shape Analysis
    │   ├─ Compute pupil solidity: area / convex hull area
    │   ├─ Compute pupil convexity: perimeter² / (4π × area)
    │   ├─ Compute aspect ratio (eccentricity)
    │   └─ Hu moments (shape descriptors)
    │
    ├─→ Anomaly Score
    │   └─ anomaly_score = 0.6·(1 − biou_avg) + 0.4·max(0, 1 − 2·iou_reflect_avg)
    │       (clamped to [0, 1])
    │
    └─→ Biological Output
        ├─ anomaly_score: float
        ├─ biou_left: float
        ├─ biou_right: float
        ├─ biou_avg: float
        ├─ iou_reflect_left: float
        ├─ iou_reflect_right: float
        ├─ iou_reflect_avg: float
        ├─ solidity: float
        ├─ convexity: float
        ├─ aspect_ratio: float
        ├─ hu1: float (Hu moment)
        ├─ reflection_count: int
        ├─ rppg_snr: float (mapped from biou)
        ├─ corneal_deviation_deg: float
        └─ micro_texture_var: float (mapped from solidity)
```

### 3.7 Metadata Agent (§5.6)

**Role**: EXIF, camera provenance, ELA artifacts  
**Inputs**: Image file, preprocessing JSON  
**Outputs**: Metadata anomaly, ELA score

```
Image File + EXIF
    │
    ├─→ EXIF Analysis
    │   ├─ Camera present: bool (true = more authentic signal)
    │   ├─ Software tag: string (Photoshop/GIMP = suspicious)
    │   ├─ GPS coordinates: (lat, lon) if present
    │   ├─ DateTime created vs modified: time delta
    │   └─ Flash mode, metering mode (unusual values flag synthetic)
    │
    ├─→ Error Level Analysis (ELA)
    │   ├─ Re-save image at 95% JPEG quality
    │   ├─ Compute absolute difference to original
    │   ├─ Compute χ² statistic on error distribution
    │   ├─ High χ² in certain zones → manipulation
    │   ├─ Generate ELA heatmap PNG
    │   └─ ela_chi2: float, ela_map_path: str
    │
    ├─→ Thumbnail Mismatch
    │   ├─ Extract embedded thumbnail
    │   ├─ Compare to full image (downsampled)
    │   ├─ Mismatch → potential manipulation
    │   └─ thumbnail_mismatch: bool
    │
    ├─→ PRNU (Photo Response Non-Uniformity)
    │   ├─ Estimate camera sensor PRNU pattern
    │   ├─ Correlate against known camera databases
    │   ├─ High correlation = camera verified
    │   ├─ Low correlation = synthetic or unknown device
    │   └─ prnu_score: float [0, 1]
    │
    └─→ Metadata Output
        ├─ anomaly_score: float
        ├─ exif_camera_present: bool
        ├─ software_tag: string (null if not Photoshop/GIMP)
        ├─ gps_coordinates: (float, float) or null
        ├─ datetime_mismatch: bool
        ├─ ela_chi2: float
        ├─ ela_map_path: str
        ├─ thumbnail_mismatch: bool
        ├─ prnu_score: float
        ├─ prnu_match_device: string or null
        └─ time_modified_created_delta: int (seconds)
```

---

## 4. State Management

### 4.1 MFADState TypedDict

```python
class MFADState(TypedDict):
    # Input
    image_path: str                  # Original file path
    case_id: str                     # Minted by preprocessing
    analyst_name: str                # From CLI / API
    
    # Preprocessing
    preprocessing: dict              # Full preprocessing output
    face_bbox: list[int]            # [x, y, w, h]
    preprocess_ok: bool             # Face detected?
    
    # Agent outputs (keyed by agent name)
    agent_outputs: dict[str, dict]  # {agent_name → full agent output dict}
    
    # Fusion result
    fusion: dict                     # {final_score, decision, CI, ...}
    
    # Reflection loop (future)
    reflection_passes: int           # Counter for re-runs on UNCERTAIN
    
    # Reporting
    report_path: str                 # Path to generated PDF
    master_report: MasterReport      # Pydantic model
    master_output: dict              # Serialized report
    
    # Error tracking
    errors: list[str]                # Non-fatal errors
    fatal_error: str | None          # Fatal error → abort
```

### 4.2 State Transitions

```
Initial State
    ├─ image_path: "path/to/image.jpg"
    ├─ case_id: None (set by preprocess_node)
    ├─ analyst_name: "Dr. Aditya Nigam"
    ├─ preprocess_ok: None (set by preprocess_node)
    └─ agent_outputs: {} (initially empty)
         │
         ▼
preprocess_node (gating)
    ├ If face_detected:
    │   ├─ case_id ← generate_case_id()
    │   ├─ preprocess_ok ← True
    │   └─ face_bbox ← detected bbox
    │      ▼
    │  parallel_analysis_node (concurrent)
    │      ├─ agent_outputs["geometry"] ← geometry_tool(...)
    │      ├─ agent_outputs["frequency"] ← frequency_tool(...)
    │      ├─ agent_outputs["texture"] ← texture_tool(...)
    │      ├─ agent_outputs["vlm"] ← vlm_tool(...)
    │      ├─ agent_outputs["biological"] ← biological_tool(...)
    │      ├─ agent_outputs["metadata"] ← metadata_tool(...)
    │      └─ reflection_passes ← 0
    │         ▼
    │      fusion_node (deterministic)
    │         ├─ Extract anomaly_score from each agent
    │         ├─ Compute log_odds_i = w_i × log(s_i / (1−s_i))
    │         ├─ final_score ← sigmoid(Σ log_odds_i)
    │         ├─ decision ← threshold(final_score)
    │         ├─ CI ← bootstrap resampling
    │         └─ fusion ← {final_score, decision, CI, ...}
    │            ▼
    │         report_node (PDF generation)
    │            ├─ Flatten agent outputs → ctx dict
    │            ├─ Call Mistral-7B for narrative
    │            ├─ Build PDF via ReportLab
    │            ├─ report_path ← outputs/DFA-XXXX.pdf
    │            └─ master_output ← report
    │               ▼
    │             END (success)
    │
    └─ Else (no face):
        ├─ preprocess_ok ← False
        ├─ fatal_error ← "No face detected"
        └─ abort_node
           ├─ Write outputs/DFA-XXXX_ABORTED.json
           ├─ decision ← "INCONCLUSIVE"
           └─ END (failure)
```

---

## 5. Agent Architecture

### 5.1 LangChain @tool Wrapper Pattern

```python
from langchain.tools import tool
from typing import Annotated

@tool
def geometry_tool(
    image_path: Annotated[str, "Path to image file"],
    face_bbox: Annotated[list, "Bounding box [x, y, w, h]"]
) -> dict:
    """
    Analyze facial geometry (§5.1).
    Returns dict with anomaly_score ∈ [0, 1] and geometry metrics.
    """
    try:
        result = run_geometry_agent(image_path, face_bbox)
        return result  # {anomaly_score, symmetry_index, ...}
    except Exception as e:
        return {"anomaly_score": 0.0, "error": str(e)}

# In master_agent.py:
@tool
def safe_run(tool_fn, *args, **kwargs):
    """Wraps tool invocation with exception handling."""
    try:
        return tool_fn(*args, **kwargs)
    except Exception as e:
        return {"anomaly_score": 0.0, "error": str(e)}
```

### 5.2 Agent Lifecycle

```
┌──────────────────────────────────────┐
│    Agent Invocation Lifecycle        │
├──────────────────────────────────────┤
│                                      │
│  1. REGISTRY ENTRY                   │
│     {name, tool, invoke_args,        │
│      score_key, fusion_module}       │
│                                      │
│  2. PARALLEL INVOCATION               │
│     asyncio.to_thread(                │
│         tool.invoke(args)             │
│     )                                 │
│                                      │
│  3. SAFE WRAP                        │
│     try:                              │
│       result = tool(...)              │
│     except:                           │
│       result = {score: 0.0, ...}     │
│                                      │
│  4. RETURN                           │
│     agent_outputs[name] ← result     │
│     errors.append(...) if fail       │
│                                      │
│  5. VALIDATION                       │
│     validate(result, expected_keys)  │
│     or skip silently                 │
│                                      │
└──────────────────────────────────────┘
```

### 5.3 Agent Registry (Single Source of Truth)

```python
def _make_registry(state: MFADState) -> list[dict]:
    """
    Define which agents run, in what order, with what arguments.
    Modify this function to enable/disable agents or change parameters.
    """
    return [
        {
            "name": "preprocessing",
            "tool": preprocessing_tool,
            "invoke_args": {"image_path": state["image_path"]},
            "score_key": "anomaly_score",
            "fusion_module": "preprocessing",
            "enabled": True
        },
        {
            "name": "geometry",
            "tool": geometry_tool,
            "invoke_args": {
                "image_path": state["image_path"],
                "face_bbox": state.get("face_bbox")
            },
            "score_key": "anomaly_score",
            "fusion_module": "geometry",
            "enabled": True
        },
        # ... 5 more entries
    ]
```

---

## 6. Fusion Engine

### 6.1 Bayesian Log-Odds Ensemble

Mathematical formulation:

```
For each module i with:
  - anomaly_score: sᵢ ∈ [0, 1]
  - weight: wᵢ from FUSION_WEIGHTS

1. Clamp: sᵢ ← max(ε, min(1−ε, sᵢ))  where ε = 1e−6

2. Log-odds: log_oddsᵢ = wᵢ · log(sᵢ / (1 − sᵢ))

3. Total: total = Σᵢ log_oddsᵢ

4. Final score: final_score = sigmoid(total) = 1 / (1 + e^(−total))

5. Decision:
   if final_score ≥ 0.70: DEEPFAKE
   if final_score ≤ 0.35: AUTHENTIC
   else: UNCERTAIN

6. 95% CI (Bootstrap):
   - Resample modules with replacement (seed=42, n=1000)
   - Compute final_score for each resample
   - CI = [percentile(2.5), percentile(97.5)]
```

### 6.2 Fusion Implementation

```python
def bayesian_fusion(agent_outputs: dict[str, dict]) -> dict:
    """
    Ensemble agent anomaly scores via log-odds.
    
    Args:
        agent_outputs: {agent_name → {anomaly_score, ...}}
    
    Returns:
        {final_score, decision, confidence_interval, ...}
    """
    
    # Extract scores
    scores = {}
    for agent_name, output in agent_outputs.items():
        if output is None or "anomaly_score" not in output:
            continue
        s = output["anomaly_score"]
        if s is None or not isinstance(s, (int, float)):
            continue
        scores[agent_name] = float(s)
    
    if not scores:
        return {"final_score": 0.5, "decision": "UNCERTAIN", ...}
    
    # Compute log-odds
    log_odds_sum = 0.0
    for agent_name, score in scores.items():
        weight = FUSION_WEIGHTS.get(agent_name, 0.15)
        clamped = np.clip(score, 1e-6, 1 - 1e-6)
        log_odds = weight * np.log(clamped / (1 - clamped))
        log_odds_sum += log_odds
    
    # Final score
    final_score = 1.0 / (1.0 + np.exp(-log_odds_sum))
    
    # Decision
    if final_score >= DEEPFAKE_THRESHOLD:
        decision = "DEEPFAKE"
    elif final_score <= AUTHENTIC_THRESHOLD:
        decision = "AUTHENTIC"
    else:
        decision = "UNCERTAIN"
    
    # 95% CI (bootstrap)
    ci = compute_bootstrap_ci(scores, FUSION_WEIGHTS, n=1000)
    
    return {
        "final_score": final_score,
        "decision": decision,
        "confidence_interval": ci,
        "per_module_scores": {k: v for k, v in scores.items()},
        "interpretation": interpret_score(final_score),
        "timestamp": datetime.now().isoformat()
    }
```

### 6.3 Fusion Weights Rationale

| Weight | Justification |
|--------|---|
| **0.25** (Frequency) | GAN frequency fingerprints are highly reliable across all GAN types |
| **0.25** (VLM) | Vision-language models capture high-level semantic anomalies |
| **0.20** (Texture) | Skin texture consistency is a strong authentic indicator |
| **0.15** (Geometry) | Facial geometry is robust but can have natural variation |
| **0.15** (Biological) | Pupil/corneal reflection is specific but doesn't generalize well to all fakes |
| **0.15** (Metadata) | EXIF & provenance are easily spoofed, low priority |

---

## 7. Data Flow

### 7.1 End-to-End Request Flow

```
┌────────────────────────────────────────────────────────────┐
│ 1. USER SUBMITS REQUEST                                    │
│                                                            │
│  CLI: python master_agent.py image.jpg --analyst "Dr. XYZ" │
│  OR                                                         │
│  Web: POST /api/analyze {image, subject_name, analyst}    │
└────────┬───────────────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────────────────────────┐
│ 2. FLASK WEB_APP (if web request)                          │
│                                                            │
│  Save to temp: /tmp/IMG_XXXXXX.jpg                         │
│  Extract form data: subject_name, submitting_party, analyst│
│  Route to analyse_image()                                  │
└────────┬───────────────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────────────────────────┐
│ 3. master_agent.analyse_image(image_path, analyst_name)   │
│                                                            │
│  Create initial MFADState                                  │
│  Compile LangGraph StateGraph                              │
│  Execute app.invoke(state)                                 │
└────────┬───────────────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────────────────────────┐
│ 4. preprocess_node                                         │
│                                                            │
│  SHA-256 hash image file                                   │
│  Detect face (RetinaFace → MediaPipe → dlib)              │
│  If no face: preprocess_ok ← False → abort_node            │
│  If face found:                                            │
│    - Extract face_bbox                                     │
│    - Crop & normalize (512×512)                            │
│    - Save to preprocessing JSON                            │
│    - preprocess_ok ← True → continue                       │
└────────┬───────────────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────────────────────────┐
│ 5. parallel_analysis_node (asyncio.gather)                │
│                                                            │
│  Launch 7 agents concurrently:                             │
│                                                            │
│  ├─ geometry_tool(image, face_bbox)                       │
│  │  └─ ~2-5 seconds                                        │
│  │                                                         │
│  ├─ frequency_tool(image)                                 │
│  │  └─ ~5-8 seconds (FFT + SVM)                           │
│  │                                                         │
│  ├─ texture_tool(face_crop)                               │
│  │  └─ ~3-5 seconds (Gram + EMD + LBP)                    │
│  │                                                         │
│  ├─ vlm_tool(face_crop)                    ◄── BOTTLENECK │
│  │  └─ ~15-20 seconds (LLaVA inference)                   │
│  │                                                         │
│  ├─ biological_tool(face_crop, landmarks)                 │
│  │  └─ ~1-2 seconds (MediaPipe + BIoU)                    │
│  │                                                         │
│  └─ metadata_tool(image, exif_dict)                       │
│     └─ ~2-3 seconds (ELA + PRNU)                          │
│                                                            │
│  Wait for all to complete (max 25 seconds)                │
│  Collect results → agent_outputs dict                     │
└────────┬───────────────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────────────────────────┐
│ 6. fusion_node (bayesian_fusion)                           │
│                                                            │
│  For each agent_output:                                    │
│    - Extract anomaly_score                                │
│    - Clamp ± ε                                             │
│    - Compute log_odds_i = w_i × log(sᵢ/(1−sᵢ))           │
│                                                            │
│  Sum: total = Σ log_odds_i                                 │
│  sigmoid: final_score = 1/(1+e^(−total))                   │
│  decision: threshold(final_score)                          │
│  CI: bootstrap (n=1000)                                    │
│                                                            │
│  Result: fusion dict                                       │
└────────┬───────────────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────────────────────────┐
│ 7. report_node (PDF + LLM narrative)                       │
│                                                            │
│  Flatten all agent outputs → ctx dict                      │
│  (ctx can have 100+ keys from all agents)                  │
│                                                            │
│  Call Mistral-7B:                                          │
│    "Summarize findings in 3 sentences for court report"    │
│    → narrative_text                                        │
│                                                            │
│  Call ReportGenerator:                                     │
│    build_report(ctx) → 8-section PDF                       │
│                                                            │
│  Save:                                                     │
│    - outputs/DFA-2026-TC-XXXXXX.pdf                        │
│    - outputs/DFA-2026-TC-XXXXXX.json                       │
│                                                            │
│  Return: {report_path, report_id, master_output}          │
└────────┬───────────────────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────────────────────────────┐
│ 8. RETURN RESULT TO USER                                   │
│                                                            │
│  CLI: Print verdict + report path                          │
│  Web: Return JSON {status, case_id, decision, score, ...}  │
│       + Store in session cache                             │
│                                                            │
│  User can:                                                 │
│    - Download PDF from web                                 │
│    - View JSON structured data                             │
│    - Email PDF to court/stakeholders                       │
└────────────────────────────────────────────────────────────┘
```

---

## 8. Error Handling

### 8.1 Error Scenarios & Recovery

```
┌─────────────────────────────────────────────────────────┐
│ ERROR HANDLING MATRIX                                   │
├─────────────────────────────────────────────────────────┤
│                                                         │
│ SCOPE: FATAL (Pipeline Aborts)                          │
│ ├─ No face detected                                     │
│ │  └─ Result: abort_node → INCONCLUSIVE, no PDF        │
│ │                                                       │
│ ├─ Image file not found                                │
│ │  └─ FileNotFoundError → exit                         │
│ │                                                       │
│ └─ Image unreadable (corrupt, unsupported format)      │
│    └─ PILError → exit                                  │
│                                                         │
│ SCOPE: DEGRADED (Agent Fails, Fusion Continues)        │
│ ├─ Geometry agent timeout (15s)                        │
│ │  └─ Return {anomaly_score: 0.0, error: "timeout"}   │
│ │     → Fusion drops geometry, uses remaining 6 agents │
│ │                                                       │
│ ├─ VLM agent OOM (LLaVA too large)                     │
│ │  └─ Return {anomaly_score: 0.0, error: "OOM"}       │
│ │     → Fusion drops VLM, uses remaining 6 agents      │
│ │                                                       │
│ ├─ Frequency SVM model missing                         │
│ │  └─ Return {anomaly_score: 0.0, error: "no model"}  │
│ │     → Fusion drops frequency, uses remaining 6       │
│ │                                                       │
│ ├─ Metadata ELA computation fails                      │
│ │  └─ Return {anomaly_score: 0.0, error: "ELA fail"}  │
│ │     → Fusion drops metadata, uses remaining 6        │
│ │                                                       │
│ └─ All agents fail                                      │
│    └─ Fusion returns {final_score: 0.5, decision:      │
│       "UNCERTAIN"} — maximum entropy result             │
│                                                         │
│ SCOPE: REPORTING (Report Generation Fails)             │
│ ├─ ReportLab PDF generation fails                      │
│ │  └─ Fall back: save JSON dump to outputs/            │
│ │     + Email JSON to analyst                          │
│ │                                                       │
│ ├─ Ollama unreachable (LLM narrative)                  │
│ │  └─ Fallback: deterministic narrative string         │
│ │     + PDF still generated with all metrics            │
│ │                                                       │
│ └─ Output directory permission denied                  │
│    └─ Raise IOError → user must fix permissions        │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### 8.2 Error Propagation

```python
def safe_run(tool_fn, *args, **kwargs) -> dict:
    """
    Wraps any agent tool invocation.
    Never raises; always returns dict with anomaly_score key.
    """
    try:
        result = tool_fn(*args, **kwargs)
        if not isinstance(result, dict):
            return {"anomaly_score": 0.0, "error": "non-dict return"}
        if "anomaly_score" not in result:
            return {"anomaly_score": 0.0, "error": "missing anomaly_score"}
        return result
    except TimeoutError:
        return {"anomaly_score": 0.0, "error": "timeout"}
    except MemoryError:
        return {"anomaly_score": 0.0, "error": "OOM"}
    except Exception as e:
        return {"anomaly_score": 0.0, "error": str(e)[:100]}

# In fusion_node:
for agent_name, output in agent_outputs.items():
    if output.get("error"):
        errors.append(f"{agent_name}: {output['error']}")
        scores[agent_name] = None  # Skip in fusion
        continue
    scores[agent_name] = output["anomaly_score"]
```

---

## 9. Performance Characteristics

### 9.1 Timing Breakdown

```
Test Image: 1920×1080 JPEG (~500 KB)

Total E2E: ~32 seconds

Breakdown:
  ├─ Preprocessing (face detection)         2.3 sec
  │  ├─ SHA-256 hash                      0.2 sec
  │  ├─ RetinaFace load + inference       1.8 sec
  │  └─ Face crop & normalize             0.3 sec
  │
  ├─ Parallel Analysis (concurrent)       20.1 sec (bottleneck: VLM)
  │  ├─ Geometry (dlib 68pt)              3.2 sec
  │  ├─ Frequency (FFT + SVM)             6.8 sec
  │  ├─ Texture (Gram + EMD)              4.1 sec
  │  ├─ VLM (LLaVA inference)            17.3 sec ◄── LONGEST
  │  ├─ Biological (MediaPipe BIoU)       1.5 sec
  │  └─ Metadata (ELA + PRNU)             2.9 sec
  │
  ├─ Fusion (Bayesian + bootstrap)         0.8 sec
  │  ├─ Log-odds computation              0.2 sec
  │  └─ Bootstrap CI (n=1000)             0.6 sec
  │
  └─ Reporting (PDF generation)            8.2 sec
     ├─ Ollama Mistral narrative          3.5 sec (network)
     ├─ ReportLab PDF rendering           4.2 sec
     └─ File I/O                          0.5 sec

Memory Usage:
  ├─ Base (Python + libraries)            ~400 MB
  ├─ LLaVA model (GPU)                    ~14 GB (VRAM)
  ├─ RetinaFace + dlib                    ~200 MB
  ├─ Image processing buffers             ~300 MB
  └─ PDF generation                       ~150 MB
  └─ TOTAL PEAK                          ~15 GB (GPU + CPU)

Throughput (with GPU):
  ├─ Single image: ~32 seconds
  ├─ Sequential (10 images): ~5.3 minutes
  └─ Parallel batching (future): could reach 4–5 images/min
```

### 9.2 Scalability Limits

```
Current Constraints:
  ├─ LLaVA model: 14 GB GPU memory
  │  └─ Limits batch size to 1 (no batching in current design)
  │
  ├─ Ollama daemon: single connection
  │  └─ Serializes narrative generation
  │
  ├─ PDF generation: single-threaded ReportLab
  │  └─ Can't parallelize PDF writes
  │
  └─ Disk I/O: sequential writes to outputs/
     └─ Can't parallelize file creation

Future Optimizations:
  ├─ Quantize LLaVA to 8-bit (halve VRAM to ~7 GB)
  ├─ Batch image preprocessing (3–5 images at once)
  ├─ Cache fusion weights & bootstrap samples
  ├─ Use async PDF generation (reportlab-async)
  ├─ Distributed Ollama (multiple replicas)
  └─ GPU clustering (fan out to N GPUs via Ray)
```

---

## 10. Scalability & Extensions

### 10.1 Adding a New Agent

Step-by-step guide:

```
Step 1: Create agent module
  └─ agents/my_feature_agent.py
     └─ Implement run(ctx_or_args) → dict
        └─ Must include "anomaly_score" key

Step 2: Wrap as LangChain tool
  └─ master_agent.py, line ~150
     └─ @tool
        def my_feature_tool(...) -> dict:

Step 3: Register agent
  └─ _make_registry(state), line ~300
     └─ Add entry to registry list

Step 4: Add to fusion schema
  └─ contracts.py
     ├─ Add to MODULE_SCORE_KEYS
     ├─ Add to FUSION_WEIGHTS
     └─ Add output key list to validate()

Step 5: Test
  └─ pytest tests/test_my_agent.py

Step 6: Update config
  └─ config.json
     └─ Add timeout, parameters for new agent
```

### 10.2 Extending Fusion Method

Current: Bayesian log-odds ensemble  
Alternative methods:

```python
# Option A: Product of Posteriors (naive Bayes)
posterior = ∏ P(fake | feature_i)^w_i

# Option B: Weighted Average
final = Σ w_i × s_i

# Option C: Stacked Generalization
meta_model.predict([s_1, s_2, ..., s_n])

# To switch methods:
# 1. Implement new fusion function in fusion/
# 2. Modify fusion_node to call new function
# 3. Test on known ground truth
# 4. Update FUSION_WEIGHTS if needed
```

### 10.3 Model Replacement

To swap an agent's underlying model:

```python
# Example: Replace dlib with MediaPipe for landmarks

# Current (geometry.py):
from dlib import shape_predictor
predictor = shape_predictor("shape_predictor_68_face_landmarks.dat")

# New (geometry.py):
from mediapipe import FaceMesh
mesh = FaceMesh()
landmarks = mesh.process(image)

# Test:
pytest tests/test_geometry.py --model=mediapipe
```

---

## Summary

MFAD is built on a **modular, concurrent, fault-tolerant** architecture:

- **7 independent agents** analyze images from different angles
- **Bayesian fusion** combines scores with explainable log-odds
- **LangGraph orchestration** manages dataflow and state
- **Graceful degradation** ensures robustness (no single point of failure)
- **Court-grade reporting** with SHA-256 chain-of-custody and legal certification
- **~32 seconds** end-to-end per image (VLM inference is bottleneck)

Extension points are clear: register new agents, swap fusion methods, or replace underlying models without modifying core orchestration logic.
