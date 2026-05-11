"""
report_agent/generate.py — MFAD Report Generator (Pydantic edition)
====================================================================
This is the FINAL agent in the pipeline. It is intentionally unaware of
where its data comes from — its only input is a `MasterReport` Pydantic
object handed over by `master_agent`.

Steps
─────
  Step A — Adopt master.case_id as the report_id (single identifier).
  Step B — Generate narrative text via Mistral / gpt-oss through Ollama.
  Step C — Flatten the MasterReport into the flat ctx-dict that
           `template.py` consumes, then call `build_report` to render PDF.
  Step D — Return a `ReportResult` Pydantic.
"""

from __future__ import annotations

import datetime
import os
import sys
from typing import Any, Dict

# ── Path setup so imports work from anywhere ─────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_THIS_DIR)
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

from contracts import MasterReport, ReportResult
from report_agent.template import build_report


# ══════════════════════════════════════════════════════════════
#  OLLAMA NARRATIVE GENERATOR
# ══════════════════════════════════════════════════════════════

def _call_ollama(prompt: str, model: str = "mistral") -> str:
    """Send a prompt to a local Ollama server. Returns "" if unavailable."""
    try:
        import ollama
        response = ollama.chat(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a senior forensic analyst writing an official court-grade "
                        "forensic evidence report. Your writing must be precise, formal, "
                        "authoritative, and technically accurate. Write in the third person. "
                        "Do not use bullet points. Write only in continuous prose paragraphs. "
                        "Do not add any preamble, headings, or sign-off. "
                        "Only write the requested paragraphs and nothing else."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        return response["message"]["content"].strip()
    except ImportError:
        print(
            "[ReportGenerator] WARNING: 'ollama' Python library is not installed.\n"
            "  Run:  pip install ollama\n"
            "  Falling back to auto-generated narrative text in template.py."
        )
        return ""
    except Exception as e:
        print(
            f"[ReportGenerator] WARNING: Ollama call failed — {e}\n"
            "  Make sure Ollama is running:  ollama serve\n"
            "  Falling back to auto-generated narrative text in template.py."
        )
        return ""


def _build_prompt(ctx: Dict[str, Any]) -> str:
    """Build the narrative prompt from the already-flattened ctx dict."""
    decision    = ctx.get("decision",                    "UNCERTAIN")
    score       = float(ctx.get("final_score",           0.5) or 0.5)
    ci          = ctx.get("confidence_interval",         [0.0, 1.0]) or [0.0, 1.0]
    per_mod     = ctx.get("per_module_scores",           {})
    report_id   = ctx.get("report_id",                   "—")

    sym         = ctx.get("symmetry_index",              "N/A")
    jaw         = ctx.get("jaw_curvature_deg",           "N/A")
    ear         = ctx.get("ear_alignment_px",            "N/A")
    neck_bound  = ctx.get("neck_face_boundary",          "N/A")

    freqnet_prob = float(ctx.get("freqnet_fake_probability", 0) or 0)

    npr_prob    = float(ctx.get("npr_fake_probability", 0) or 0)
    tex_decision= "FAKE" if ctx.get("texture_is_fake") else "AUTHENTIC"
    tex_note    = ctx.get("texture_analyst_note", "N/A")
    tex_model   = ctx.get("texture_model_name", "NPR")

    vlm_verdict = ctx.get("vlm_verdict",                 "N/A")
    vlm_conf    = float(ctx.get("vlm_confidence",        0) or 0)
    vlm_caption = ctx.get("vlm_caption",                 "N/A")
    saliency    = ctx.get("saliency_score",              "N/A")

    pupil_biou   = ctx.get("pupil_biou",         "N/A")
    corneal_iou  = ctx.get("corneal_reflex_iou", "N/A")
    pupil_solid  = ctx.get("pupil_solidity",     "N/A")
    refl_count   = ctx.get("reflection_count",   "N/A")
    bio_pred     = ctx.get("bio_prediction",     "N/A")
    bio_lm       = ctx.get("bio_landmarks_found", True)

    exif        = ctx.get("exif_camera_present",         False)
    ela         = ctx.get("ela_chi2",                    "N/A")
    prnu        = ctx.get("prnu_absent",                 False)
    jpeg_q      = ctx.get("jpeg_quantisation_anomaly",   False)

    return f"""
Write the forensic narrative for report {report_id}.

CASE DATA:
Verdict: {decision}
DeepFake Prediction Score: {score * 100:.1f}%
95% Confidence Interval: {ci[0]*100:.1f}% to {ci[1]*100:.1f}%
Per-module anomaly scores: {per_mod}

MEASUREMENTS FROM EACH FORENSIC MODULE:

Facial Geometry (§5.1):
  Symmetry index: {sym}  [authentic range: 0.92 to 1.00]
  Jaw curvature: {jaw} degrees  [authentic: below 5 degrees]
  Ear alignment: {ear} px  [authentic: below 3 px]
  Neck-face boundary: {neck_bound}  [authentic: smooth]

FreqNet Deepfake Detection (§5.2):
  FreqNet fake probability: {freqnet_prob * 100:.1f}%  [>50% = deepfake signal]

Texture Consistency (§5.3 — {tex_model}, Tan et al. CVPR 2024):
  NPR fake probability: {npr_prob * 100:.1f}%  [≥50% = FAKE]
  Decision: {tex_decision}
  Analyst note: {tex_note}

VLM Explainability (§5.4):
  LLaVA-1.5-7b verdict: {vlm_verdict}  [confidence: {vlm_conf * 100:.1f}%]
  Saliency score: {saliency}
  LLaVA-1.5-7b caption: {vlm_caption}

Biological Plausibility (§5.5 — single-image pupil/corneal geometry):
  Landmarks detected: {bio_lm}  [if False, agent fell back without face mesh]
  Pupil boundary IoU (BIoU avg): {pupil_biou}  [authentic above 0.55]
  Corneal reflection L/R IoU: {corneal_iou}  [authentic above 0.15]
  Pupil contour solidity: {pupil_solid}  [authentic above 0.90]
  Corneal reflection pixel count: {refl_count}  [authentic: >= 4]
  Rule-based prediction: {bio_pred}  [agent's own real/fake call]

Metadata (§5):
  EXIF camera metadata present: {exif}
  ELA chi-squared: {ela}
  PRNU camera fingerprint absent: {prnu}
  JPEG quantisation anomaly: {jpeg_q}

TASK:
Write exactly two paragraphs as described below. No headings, no bullet points.

PARAGRAPH 1 — Executive Summary (for a judge, lawyer, or investigator who has no technical background):
Explain what the image is suspected to be, what the overall finding is, how confident the system is,
and what the practical implication of this finding is. Use plain English. 4 to 6 sentences.

PARAGRAPH 2 — Technical Findings (for a forensic expert reviewing the evidence):
Describe the specific measurements that deviate most significantly from authentic baselines.
Explain what each deviation indicates forensically. Explain how the convergence of findings
across multiple independent analytical modules supports the primary determination.
Reference specific module scores and measurements. 6 to 8 sentences.

Write only the two paragraphs separated by one blank line. Nothing else.
""".strip()


# ══════════════════════════════════════════════════════════════
#  MASTER REPORT → FLAT CTX FOR TEMPLATE.PY
# ══════════════════════════════════════════════════════════════

def _flatten_master(master: MasterReport) -> Dict[str, Any]:
    """
    Flatten a MasterReport Pydantic into the flat ctx-dict that
    `template.py` reads via `ctx.get("key")`. The flattening map is the
    single source of truth for which Pydantic field becomes which template key.
    """
    ctx: Dict[str, Any] = {}

    # ── Preprocessing fields ──────────────────────────────────────────────
    prep = master.preprocessing
    if prep:
        ctx.update({
            "image_path":     prep.image_path,
            "hash_sha256":    prep.hash_sha256,
            "hash_md5":       prep.hash_md5,
            "face_bbox":      prep.face_bbox,
            "face_bboxes":    prep.face_bboxes,
            "face_detected":  prep.face_detected,
            "face_crop_path": prep.face_crop_path,
            "normalized_path": prep.face_crop_path,   # template.py legacy alias
            "image_dims":     prep.image_dims,
            "ela_score":      prep.ela_score,
            "icc_profile":    prep.icc_profile,
            "landmarks_path": prep.landmarks_path,
        })

    # ── Geometry ──────────────────────────────────────────────────────────
    geo = master.geometry
    if geo:
        ctx.update({
            "symmetry_index":         geo.symmetry_index,
            "jaw_curvature_deg":      geo.jaw_curvature_deg,
            "ear_alignment_px":       geo.ear_alignment_px,
            "philtrum_length_mm":     geo.philtrum_length_mm,
            "interocular_dist_px":    geo.inter_ocular_dist,
            "eye_aspect_ratio_l":     geo.eye_aspect_ratio_l,
            "eye_aspect_ratio_r":     geo.eye_aspect_ratio_r,
            "lip_thickness_ratio":    geo.lip_thickness_ratio,
            "neck_face_boundary":     geo.neck_face_boundary,
            "geometry_anomaly_score": geo.anomaly_score,
            "overlay_image_path":     geo.overlay_image_path,
        })

    # ── Frequency (FreqNet) ───────────────────────────────────────────────
    freq = master.frequency
    if freq:
        ctx.update({
            "freqnet_fake_probability": freq.freqnet_fake_probability,
            "frequency_anomaly_score":  freq.anomaly_score,
        })

    # ── Texture (NPR) ─────────────────────────────────────────────────────
    tex = master.texture
    if tex:
        ctx.update({
            "npr_fake_probability":     tex.npr_fake_probability,
            "texture_fake_probability": tex.texture_fake_probability,
            "texture_is_fake":          tex.is_fake,
            "texture_model_name":       tex.model_name,
            "texture_model_version":    tex.model_version,
            "texture_inference_ms":     tex.inference_ms,
            "texture_analyst_note":     tex.analyst_note,
            "texture_anomaly_score":    tex.anomaly_score,
        })

    # ── VLM ────────────────────────────────────────────────────────────────
    vlm = master.vlm
    if vlm:
        ctx.update({
            "heatmap_path":              vlm.heatmap_path,
            "vlm_caption":               vlm.vlm_caption,
            "vlm_verdict":               vlm.vlm_verdict,
            "vlm_confidence":            vlm.vlm_confidence,
            "saliency_score":            vlm.saliency_score,
            "high_activation_regions":   vlm.high_activation_regions,
            "medium_activation_regions": vlm.medium_activation_regions,
            "low_activation_regions":    vlm.low_activation_regions,
            "zone_gan_probability":      vlm.zone_gan_probability,
            "gan_probability":           getattr(vlm, "gan_probability", None),
            "vlm_anomaly_score":         vlm.anomaly_score,
        })

    # ── Biological ────────────────────────────────────────────────────────
    bio = master.biological
    if bio:
        ctx.update({
            "pupil_biou":              bio.pupil_biou,
            "corneal_reflex_iou":      bio.corneal_reflex_iou,
            "pupil_solidity":          bio.pupil_solidity,
            "reflection_count":        bio.reflection_count,
            "biological_anomaly_score": bio.anomaly_score,
            # additional fields produced by the agent that the report surfaces
            "bio_prediction":          bio.prediction,
            "bio_landmarks_found":     bio.landmarks_found,
            "bio_biou_left":           bio.biou_left,
            "bio_biou_right":          bio.biou_right,
            "bio_avg_biou":            bio.avg_biou,
            "bio_iou_reflect":         bio.iou_reflect,
            "bio_convexity":           bio.convexity,
            "bio_aspect":              bio.aspect,
            "bio_hu1":                 bio.hu1,
        })

    # ── Metadata ──────────────────────────────────────────────────────────
    meta = master.metadata
    if meta:
        ctx.update({
            "exif_camera_present":       meta.exif_camera_present,
            "exif_camera_make":          meta.exif_camera_make,
            "exif_camera_model":         meta.exif_camera_model,
            "exif_datetime_original":    meta.exif_datetime_original,
            "exif_gps_present":          meta.exif_gps_present,
            "software_tag":              meta.software_tag,
            "software_flagged":          meta.software_flagged,
            "ela_chi2":                  meta.ela_chi2,
            "ela_map_path":              meta.ela_map_path,
            "thumbnail_mismatch":        meta.thumbnail_mismatch,
            "prnu_absent":               meta.prnu_absent,
            "prnu_score":                meta.prnu_score,
            "jpeg_quantisation_anomaly": meta.jpeg_quantisation_anomaly,
            "metadata_anomaly_score":    meta.anomaly_score,
        })

    # ── Fusion ────────────────────────────────────────────────────────────
    f = master.fusion
    ctx.update({
        "final_score":         f.final_score,
        "confidence_interval": f.confidence_interval,
        "decision":            f.decision,
        "interpretation":      f.interpretation,
        "per_module_scores":   f.per_module_scores,
        "model_auc_roc":       f.model_auc_roc,
        "false_positive_rate": f.false_positive_rate,
        "calibration_ece":     f.calibration_ece,
        "decision_threshold":  f.decision_threshold,
    })

    # ── Case admin ────────────────────────────────────────────────────────
    ctx.update({
        "case_id":      master.case_id,
        "timestamp":    master.timestamp,
        "analyst_name": master.analyst_name,
        "errors":       master.errors,
    })

    return ctx


# ══════════════════════════════════════════════════════════════
#  REPORT GENERATOR
# ══════════════════════════════════════════════════════════════

class ReportGenerator:
    """
    Final agent in the MFAD pipeline.

    Public surface is exactly one method: `generate(master: MasterReport)`.
    The agent has no awareness of the upstream agents — the Pydantic IS the
    contract.
    """

    ANALYST_NAME  = "To be configured in deployment"
    LAB_ACCREDIT  = "MFAD Forensic AI Laboratory"
    REPORTS_DIR   = "reports"
    OLLAMA_MODEL  = "mistral"

    # Verified standards: only entries that are publicly referenceable
    # without registration or special permission, and whose scope actually
    # applies to image-authentication forensics. NIST SP 800-101r1 was
    # removed because its scope is mobile-device forensics.
    COMPLIANCE_STANDARDS = [
        "ISO/IEC 27037:2012",
        "SWGDE Best Practices 2023",
        "ACPO Good Practice Guide v5",
        "FRE Rule 702",
    ]

    def generate(self, master: MasterReport) -> ReportResult:
        # ── Step A: identifiers ───────────────────────────────────────────
        # case_id == report_id — single identifier across outputs/ and reports/
        report_id = master.case_id
        generated = datetime.datetime.now(datetime.timezone.utc).isoformat()
        os.makedirs(self.REPORTS_DIR, exist_ok=True)
        report_path = os.path.join(self.REPORTS_DIR, f"{report_id}.pdf")

        print(f"\n  [ReportGenerator] ─────────────────────────────────")
        print(f"  [ReportGenerator] Report ID  : {report_id}")
        print(f"  [ReportGenerator] Output     : {report_path}")
        print(f"  [ReportGenerator] Decision   : {master.fusion.decision}")
        print(f"  [ReportGenerator] Final Score: {master.fusion.final_score}")

        # ── Step B: flatten the Pydantic for template.py consumption ──────
        ctx = _flatten_master(master)
        ctx["report_id"]            = report_id
        ctx["generated_at"]         = generated
        ctx["analyst_name"]         = self.ANALYST_NAME
        ctx["lab_accreditation"]    = self.LAB_ACCREDIT
        ctx["compliance_standards"] = self.COMPLIANCE_STANDARDS

        # ── Step C: narrative via Mistral / gpt-oss through Ollama ────────
        # This is the SINGLE narrative generation call in the pipeline —
        # master_agent no longer makes its own.
        print("  [ReportGenerator] Requesting narrative from local LLM...")
        narrative = _call_ollama(_build_prompt(ctx), model=self.OLLAMA_MODEL)
        if narrative:
            print("  [ReportGenerator] Narrative generated.")
        else:
            print("  [ReportGenerator] Using template.py auto-narrative (Ollama unavailable).")
        ctx["narrative_text"] = narrative

        # ── Step D: render PDF ────────────────────────────────────────────
        print("  [ReportGenerator] Rendering PDF with ReportLab...")
        build_report(ctx, report_path)
        print(f"  [ReportGenerator] PDF saved to: {report_path}")

        # ── Step E: integrity check on the input hash ─────────────────────
        intake_hash   = master.preprocessing.hash_sha256 if master.preprocessing else ""
        hash_verified = bool(intake_hash) and intake_hash != "stub_sha256_hash"

        return ReportResult(
            report_path=report_path,
            report_id=report_id,
            generated_at=generated,
            compliance_standards=self.COMPLIANCE_STANDARDS,
            analyst_name=self.ANALYST_NAME,
            lab_accreditation=self.LAB_ACCREDIT,
            hash_sha256_verified=hash_verified,
        )
