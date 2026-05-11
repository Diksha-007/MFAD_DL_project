"""
master_agent.py — MFAD LangGraph Orchestrator (Pydantic edition)
================================================================
Framework : LangGraph (StateGraph) + LangChain tools

Topology
────────
  [START]
      │
      ▼
  preprocess_node          — runs preprocessing_agent.run(); aborts on no face.
      │ preprocess_ok=True
      ▼
  parallel_analysis_node   — fans out to every sub-agent concurrently.
      │                      Each sub-agent receives the SAME
      │                      `PreprocessingResult` Pydantic and returns its
      │                      own typed `*Result` Pydantic.
      ▼
  fusion_node              — reads `anomaly_score` off each typed result,
      │                      runs `bayesian_fusion`, wraps the dict in a
      │                      `FusionResult` Pydantic.
      ▼
  report_node              — assembles the `MasterReport` Pydantic and hands
      │                      it (and only it) to the report agent. The report
      │                      agent reads no other state.
      ▼
  [END]

Adding a new agent
──────────────────
1. Define `<NewAgent>Result` in `contracts.py`.
2. Add `<new_agent>: Optional[<NewAgent>Result] = None` to `MasterReport`.
3. Implement `agents/<new_agent>.py:run(prep: PreprocessingResult) -> <NewAgent>Result`.
4. Register an entry in `_AGENT_REGISTRY` below.
5. (Optional) add the score key to `fusion_node`'s `direct_map`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import traceback
import uuid
from datetime import datetime
from typing import Any, Callable, Optional

# ── LangGraph ─────────────────────────────────────────────────────────────────
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver

# ── Typing ────────────────────────────────────────────────────────────────────
from typing_extensions import TypedDict

# ── Path setup ────────────────────────────────────────────────────────────────
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

# ── Internal imports ──────────────────────────────────────────────────────────
from contracts import (
    PreprocessingResult,
    GeometryResult,
    FrequencyResult,
    TextureResult,
    VLMResult,
    BiologicalResult,
    MetadataResult,
    FusionResult,
    MasterReport,
)
from fusion.bayesian import bayesian_fusion

# Sub-agent modules — imported lazily inside the registry to avoid loading
# 14GB of weights at import time during unit tests.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("master_agent")


# ══════════════════════════════════════════════════════════════════════════════
#  GPU ALLOCATION & AUTO-DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def _detect_available_gpus() -> list[int]:
    """Detect available CUDA GPUs."""
    try:
        import torch
        if torch.cuda.is_available():
            return list(range(torch.cuda.device_count()))
    except Exception:
        pass
    return []


def _get_gpu_allocation() -> tuple[int, int]:
    """
    Resolve GPU IDs for 2-GPU parallel execution.
    
    Resolution order:
      1. MFAD_GPU_0 and MFAD_GPU_1 environment variables (user override)
      2. Auto-detect available GPUs:
         - 2+ GPUs: use GPU 0 and GPU 1
         - 1 GPU: use same GPU twice (lazy loading still prevents deadlock)
         - 0 GPUs: use CPU (all agents run on CPU)
    
    Examples:
      # Use specific GPUs
      export MFAD_GPU_0=0 MFAD_GPU_1=2
      python master_agent.py ...
      
      # Use same GPU twice (single GPU system)
      export MFAD_GPU_0=0 MFAD_GPU_1=0
      python master_agent.py ...
      
      # Auto-detect (default)
      python master_agent.py ...
    """
    # Check environment variables first
    gpu_0_env = os.environ.get("MFAD_GPU_0", "").strip()
    gpu_1_env = os.environ.get("MFAD_GPU_1", "").strip()
    
    if gpu_0_env and gpu_1_env:
        try:
            gpu_0 = int(gpu_0_env)
            gpu_1 = int(gpu_1_env)
            log.info(
                "[Master] GPU allocation from env: GPU_0=%d, GPU_1=%d",
                gpu_0, gpu_1
            )
            return gpu_0, gpu_1
        except ValueError:
            log.warning(
                "[Master] Invalid MFAD_GPU_0/MFAD_GPU_1 values: %s, %s — ignoring",
                gpu_0_env, gpu_1_env
            )
    
    # Auto-detect
    available = _detect_available_gpus()
    
    if len(available) >= 2:
        log.info("[Master] Auto-detected %d GPUs — using GPU 0 and GPU 1", len(available))
        return 0, 1
    elif len(available) == 1:
        log.warning(
            "[Master] Only 1 GPU detected — using same GPU (0) for both batches. "
            "Lazy transformation loading prevents deadlock."
        )
        return 0, 0
    else:
        log.warning("[Master] No GPUs detected — all agents will run on CPU")
        return -1, -1  # -1 signals CPU mode


_MFAD_GPU_0, _MFAD_GPU_1 = _get_gpu_allocation()


# ══════════════════════════════════════════════════════════════════════════════
#  AGENT REGISTRY
#  Each entry pairs a logical name with:
#    runner       — callable(prep) → Pydantic Result
#    result_field — name of the field on `MasterReport` where the result lands
#    fusion_module — fusion module key (None = not fed into fusion)
# ══════════════════════════════════════════════════════════════════════════════

def _runner(module_path: str, attr: str = "run") -> Callable:
    """Lazy-import a module-level `run` function so heavy weights load only
    when an agent is actually called."""
    def _call(prep: PreprocessingResult):
        import importlib
        module = importlib.import_module(module_path)
        return getattr(module, attr)(prep)
    return _call


def _vlm_runner(prep: PreprocessingResult):
    """VLMAgent is a class, not a module-level run() — adapt it here."""
    from agents.vlm import VLMAgent
    return VLMAgent().run(prep)


_AGENT_REGISTRY: list[dict] = [
    {
        "name":          "geometry",
        "runner":        _runner("agents.geometry"),
        "result_field":  "geometry",
        "fusion_module": "geometry",
        "enabled":       True,
    },
    {
        "name":          "frequency",
        "runner":        _runner("agents.frequency_agent"),
        "result_field":  "frequency",
        "fusion_module": "frequency",
        "enabled":       True,
    },
    {
        "name":          "texture",
        "runner":        _runner("agents.texture_agent"),
        "result_field":  "texture",
        "fusion_module": "texture",
        "enabled":       True,
    },
    {
        "name":          "vlm",
        "runner":        _vlm_runner,
        "result_field":  "vlm",
        "fusion_module": "vlm",
        "enabled":       True,
    },
    {
        "name":          "biological",
        "runner":        _runner("agents.biological_plausibility_agent"),
        "result_field":  "biological",
        "fusion_module": "biological",
        "enabled":       True,
    },
    {
        "name":          "metadata",
        "runner":        _runner("agents.metadata_agent"),
        "result_field":  "metadata",
        "fusion_module": "metadata",
        "enabled":       True,
    },
]


# ══════════════════════════════════════════════════════════════════════════════
#  LANGGRAPH STATE
# ══════════════════════════════════════════════════════════════════════════════

class MFADState(TypedDict, total=False):
    # ── Input ─────────────────────────────────────────────────────────────
    image_path:   str
    case_id:      str
    analyst_name: str

    # ── Preprocessing ─────────────────────────────────────────────────────
    preprocessing: PreprocessingResult
    preprocess_ok: bool

    # ── Per-agent typed outputs (logical name → Pydantic model) ──────────
    agent_outputs: dict      # e.g. {"geometry": GeometryResult(...), ...}

    # ── Fusion ────────────────────────────────────────────────────────────
    fusion: FusionResult

    # ── Reflection loop ──────────────────────────────────────────────────
    reflection_passes: int

    # ── Output ────────────────────────────────────────────────────────────
    master_report: MasterReport
    report_path:   str

    # ── Errors ────────────────────────────────────────────────────────────
    errors:      list
    fatal_error: Optional[str]


# ══════════════════════════════════════════════════════════════════════════════
#  NODE 1 — PREPROCESSING (CLIP gate)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_node(state: MFADState) -> MFADState:
    """
    Gate node — pipeline is blocked until preprocessing succeeds.
    On success: state["preprocessing"] holds a PreprocessingResult Pydantic.
    On failure: routes to abort_node.
    
    OPTIMIZATION: Pre-loads LLaVA model early (before parallel agents run)
    to save time and avoid concurrent torchvision deadlock.
    """
    log.info("▶ preprocess_node | %s", state["image_path"])
    errors = list(state.get("errors", []))

    try:
        from agents.preprocessing_agent import run as run_preprocessing
        prep: PreprocessingResult = run_preprocessing(state["image_path"])

        if not prep.face_detected:
            log.warning("CLIP gate: no face detected — aborting pipeline")
            return {
                **state,
                "preprocessing": prep,
                "preprocess_ok": False,
                "fatal_error":   "No face detected. Pipeline aborted.",
                "errors":        errors,
            }

        log.info(
            "  ✓ face_bbox=%s  sha256=%.16s...",
            prep.face_bbox, prep.hash_sha256,
        )
        
        # ── PRE-LOAD LLAVA (flexible GPU strategy) ─────────────────────
        # Load LLaVA early on the heavy GPU to save time and avoid
        # concurrent torchvision deadlock when parallel agents start.
        # Works on 1-GPU systems too (lazy loading prevents deadlock).
        if _MFAD_GPU_1 >= 0:
            log.info("  ▶ Pre-loading LLaVA-1.5-7b (GPU %d) for VLM agent...", _MFAD_GPU_1)
            try:
                from agents.vlm import _preload_llava_model
                _preload_llava_model(gpu_id=_MFAD_GPU_1)
                log.info("  ✓ LLaVA pre-loaded successfully")
            except Exception as e:
                log.warning("  ⚠ LLaVA pre-load failed (non-fatal): %s", e)
                errors.append(f"LLaVA pre-load: {e}")
        else:
            log.info("  ▶ Pre-loading LLaVA-1.5-7b (CPU mode)...")
            try:
                from agents.vlm import _preload_llava_model
                _preload_llava_model(gpu_id=-1)
                log.info("  ✓ LLaVA pre-loaded on CPU")
            except Exception as e:
                log.warning("  ⚠ LLaVA pre-load failed (non-fatal): %s", e)
                errors.append(f"LLaVA pre-load: {e}")
        
        return {
            **state,
            "preprocessing": prep,
            "preprocess_ok": True,
            "agent_outputs": {},
            "errors":        errors,
        }

    except Exception as exc:
        log.error("preprocess_node crash:\n%s", traceback.format_exc())
        return {
            **state,
            "preprocess_ok": False,
            "fatal_error":   f"Preprocessing crashed: {exc}",
            "errors":        errors + [f"preprocessing: {exc}"],
        }


# ══════════════════════════════════════════════════════════════════════════════
#  NODE 2 — PARALLEL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def parallel_analysis_node(state: MFADState) -> MFADState:
    """
    Distributes agents intelligently across available GPUs:
      - 2+ GPUs: Use 2 different GPUs in parallel batches (no contention)
      - 1 GPU: Use same GPU for both batches with lazy loading (prevents deadlock)
      - 0 GPUs: Run on CPU with lazy loading
    
    GPU allocation strategy:
      GPU 0 batch (lighter):   Geometry, Frequency, Metadata
      GPU 1 batch (heavy/pre): Texture, VLM (pre-loaded), Biological
    
    Both batches run concurrently; within each batch, agents run sequentially
    (or on same GPU) with lazy transformation loading to avoid PyTorch deadlock.
    
    Environment variables:
      MFAD_GPU_0, MFAD_GPU_1  — override auto-detected GPU IDs
    """
    pass_num = state.get("reflection_passes", 0) + 1
    
    if _MFAD_GPU_0 == -1:
        log.info("▶ parallel_analysis_node (CPU mode) | pass #%d", pass_num)
    elif _MFAD_GPU_0 == _MFAD_GPU_1:
        log.info("▶ parallel_analysis_node (1-GPU mode: GPU %d) | pass #%d", _MFAD_GPU_0, pass_num)
    else:
        log.info("▶ parallel_analysis_node (2-GPU mode: GPU %d + GPU %d) | pass #%d",
                 _MFAD_GPU_0, _MFAD_GPU_1, pass_num)

    prep = state["preprocessing"]
    if not isinstance(prep, PreprocessingResult):
        prep = PreprocessingResult.model_validate(prep)

    errors: list[str] = list(state.get("errors", []))
    agent_outputs: dict[str, Any] = dict(state.get("agent_outputs", {}))

    active = [a for a in _AGENT_REGISTRY if a.get("enabled", True)]

    # GPU allocation: group agents to avoid deadlock
    gpu_0_agents = [a for a in active if a["name"] in ("geometry", "frequency", "metadata")]
    gpu_1_agents = [a for a in active if a["name"] in ("texture", "vlm", "biological")]

    async def run_batch(agents: list[dict], gpu_id: int, batch_name: str):
        """
        Run a batch of agents sequentially on a given GPU (or CPU if gpu_id=-1).
        Each agent uses lazy-loaded torchvision transforms to avoid deadlock.
        """
        # Set GPU environment for this batch
        if gpu_id >= 0:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            os.environ["MFAD_GPU"] = str(gpu_id)
            device_label = f"GPU{gpu_id}"
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            os.environ["MFAD_GPU"] = ""
            device_label = "CPU"
        
        results = {}
        
        for descriptor in agents:
            name = descriptor["name"]
            runner = descriptor["runner"]
            try:
                # Run agent with lazy-loaded transforms (no concurrent torchvision access)
                result = await asyncio.to_thread(runner, prep)
                score = getattr(result, "anomaly_score", "N/A")
                log.info("  ✓ [%s] %-12s | anomaly_score=%s", device_label, name, score)
                results[name] = result
            except Exception as exc:
                log.error("  ✗ [%s] %-12s | %s", device_label, name, exc)
                errors.append(f"{name}: {exc}")
                results[name] = _empty_result_for(name, str(exc))
        
        return results

    async def run_all() -> dict[str, Any]:
        """Run both batches concurrently (even if on same GPU — lazy loading prevents deadlock)."""
        batch_0_task = run_batch(gpu_0_agents, _MFAD_GPU_0, "Batch0")
        batch_1_task = run_batch(gpu_1_agents, _MFAD_GPU_1, "Batch1")
        
        results_0, results_1 = await asyncio.gather(batch_0_task, batch_1_task)
        return {**results_0, **results_1}

    new_outputs = asyncio.run(run_all())
    agent_outputs.update(new_outputs)

    return {
        **state,
        "agent_outputs":     agent_outputs,
        "errors":            errors,
        "reflection_passes": pass_num,
    }


def _empty_result_for(name: str, error: str):
    """Return a default-instance Pydantic Result for the given agent name,
    so a single agent crash does not break fusion or the report."""
    cls = {
        "geometry":   GeometryResult,
        "frequency":  FrequencyResult,
        "texture":    TextureResult,
        "vlm":        VLMResult,
        "biological": BiologicalResult,
        "metadata":   MetadataResult,
    }.get(name)
    if cls is None:
        return None
    return cls(anomaly_score=0.0, error=error)


# ══════════════════════════════════════════════════════════════════════════════
#  NODE 3 — BAYESIAN FUSION
# ══════════════════════════════════════════════════════════════════════════════

def fusion_node(state: MFADState) -> MFADState:
    """
    Builds `per_module_scores` from each typed agent result, runs Bayesian
    fusion, and wraps the dict in a `FusionResult` Pydantic.
    """
    log.info("▶ fusion_node")

    agent_outputs: dict[str, Any] = state.get("agent_outputs", {})

    direct_map = {
        "geometry":   "geometry",
        "frequency":  "frequency",
        "texture":    "texture",
        "vlm":        "vlm",
        "biological": "biological",
        "metadata":   "metadata",
    }

    per_module_scores: dict[str, float] = {}
    for agent_name, fusion_key in direct_map.items():
        result = agent_outputs.get(agent_name)
        if result is None:
            continue
        if getattr(result, "error", None):
            continue
        score = getattr(result, "anomaly_score", None)
        if score is not None:
            per_module_scores[fusion_key] = float(score)

    # NOTE: there is no separate `gan_artefact` slot — FreqNet IS the GAN-artefact
    # detector (CNN over the frequency-domain residual). Aliasing it under a
    # second key would double-count the same signal in log-odds fusion.

    log.info("  module scores: %s", {k: f"{v:.3f}" for k, v in per_module_scores.items()})

    fusion_dict = bayesian_fusion(per_module_scores, compute_ci=True)
    fusion_result = FusionResult.model_validate(fusion_dict)

    log.info(
        "  final_score=%.4f  decision=%s  CI=%s",
        fusion_result.final_score,
        fusion_result.decision,
        fusion_result.confidence_interval,
    )

    return {**state, "fusion": fusion_result}


# ══════════════════════════════════════════════════════════════════════════════
#  NODE 4 — REPORT GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def report_node(state: MFADState) -> MFADState:
    """
    Assemble the `MasterReport` Pydantic and hand it (and only it) to the
    report agent. The report agent receives no flat ctx, no extra kwargs —
    the Pydantic IS the contract.
    """
    log.info("▶ report_node")

    case_id        = state.get("case_id", f"DFA-{datetime.now().year}-TC-UNKNOWN")
    analyst_name   = state.get("analyst_name", "MFAD-System")
    timestamp      = datetime.now().isoformat(timespec="seconds")
    agent_outputs  = state.get("agent_outputs", {})
    fusion_result  = state.get("fusion") or FusionResult()
    preprocessing  = state.get("preprocessing")

    # Defensive: the bayesian result is already a FusionResult, but ensure it.
    if not isinstance(fusion_result, FusionResult):
        fusion_result = FusionResult.model_validate(fusion_result)

    master = MasterReport(
        case_id=case_id,
        timestamp=timestamp,
        analyst_name=analyst_name,
        image_path=state.get("image_path", ""),
        preprocessing=preprocessing,
        geometry=agent_outputs.get("geometry"),
        frequency=agent_outputs.get("frequency"),
        texture=agent_outputs.get("texture"),
        vlm=agent_outputs.get("vlm"),
        biological=agent_outputs.get("biological"),
        metadata=agent_outputs.get("metadata"),
        fusion=fusion_result,
        errors=state.get("errors", []),
    )

    # Always persist the master JSON snapshot — useful even if PDF rendering
    # fails. case_id is the single identifier for both JSON and PDF.
    os.makedirs("outputs", exist_ok=True)
    json_path = os.path.abspath(f"outputs/{case_id}.json")
    with open(json_path, "w") as f:
        json.dump(master.model_dump(mode="json"), f, indent=2, default=str)
    log.info("  ✓ master JSON → %s", json_path)

    # Hand the Pydantic — and nothing else — to the report agent.
    report_path = json_path
    try:
        from report_agent.generate import ReportGenerator
        rg = ReportGenerator()
        rg.ANALYST_NAME = analyst_name
        report_output = rg.generate(master)
        report_path   = os.path.abspath(report_output.report_path)
        log.info("  ✓ PDF report generated → %s", report_path)
    except Exception as exc:
        log.warning("  PDF generation failed (%s) — JSON snapshot retained at %s",
                    exc, json_path)

    return {
        **state,
        "master_report": master,
        "report_path":   report_path,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  ABORT NODE
# ══════════════════════════════════════════════════════════════════════════════

def abort_node(state: MFADState) -> MFADState:
    """Terminal node — preprocessing gate fired. Writes a minimal error JSON."""
    log.error("▶ abort_node | %s", state.get("fatal_error", "unknown"))
    os.makedirs("outputs", exist_ok=True)
    case_id = state.get("case_id", "UNKNOWN")
    error_report = {
        "case_id":     case_id,
        "image_path":  state.get("image_path", ""),
        "timestamp":   datetime.now().isoformat(),
        "status":      "ABORTED",
        "fatal_error": state.get("fatal_error", "Unknown error"),
        "errors":      state.get("errors", []),
        "fusion": {
            "final_score": None,
            "decision":    "INCONCLUSIVE",
        },
    }
    report_path = os.path.abspath(f"outputs/{case_id}_ABORTED.json")
    with open(report_path, "w") as f:
        json.dump(error_report, f, indent=2, default=str)
    return {
        **state,
        "report_path": report_path,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  CONDITIONAL EDGES
# ══════════════════════════════════════════════════════════════════════════════

def route_after_preprocess(state: MFADState) -> str:
    return "parallel_analysis_node" if state.get("preprocess_ok") else "abort_node"


def should_reflect(state: MFADState) -> str:
    """
    ADD REFLECTION LOOP HERE (currently unused).
    """
    MAX_PASSES = 2
    fusion = state.get("fusion") or FusionResult()
    score  = fusion.final_score
    passes = state.get("reflection_passes", 0)
    if 0.45 <= score <= 0.65 and passes < MAX_PASSES:
        log.info("  Reflection: score=%.3f ambiguous, pass %d/%d", score, passes, MAX_PASSES)
        return "reflect"
    return "report"


# ══════════════════════════════════════════════════════════════════════════════
#  GRAPH BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_graph() -> StateGraph:
    """
    START → preprocess_node
                ├─ ok=True  → parallel_analysis_node → fusion_node → report_node → END
                └─ ok=False → abort_node → END
    """
    graph = StateGraph(MFADState)

    graph.add_node("preprocess_node",        preprocess_node)
    graph.add_node("parallel_analysis_node", parallel_analysis_node)
    graph.add_node("fusion_node",            fusion_node)
    graph.add_node("report_node",            report_node)
    graph.add_node("abort_node",             abort_node)

    graph.add_edge(START, "preprocess_node")

    graph.add_conditional_edges(
        "preprocess_node",
        route_after_preprocess,
        {
            "parallel_analysis_node": "parallel_analysis_node",
            "abort_node":             "abort_node",
        },
    )

    graph.add_edge("parallel_analysis_node", "fusion_node")
    graph.add_edge("fusion_node",            "report_node")
    graph.add_edge("report_node",            END)
    graph.add_edge("abort_node",             END)

    return graph


# ── Compiled graph (module-level singleton) ──────────────────────────────────
_compiled_graph = None


def get_compiled_graph(use_checkpointing: bool = False):
    global _compiled_graph
    if _compiled_graph is None:
        g = build_graph()
        if use_checkpointing:
            _compiled_graph = g.compile(checkpointer=MemorySaver())
        else:
            _compiled_graph = g.compile()
    return _compiled_graph


# ══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def analyse_image(image_path: str, analyst_name: str = "MFAD-System") -> MasterReport:
    """
    Public entry point. Run the full MFAD pipeline on one image and return
    the complete MasterReport Pydantic.

    The MasterReport is also persisted to `outputs/{case_id}.json` and a PDF
    report is rendered to `reports/{case_id}.pdf` (case_id is the single
    identifier used end-to-end).
    """
    year    = datetime.now().strftime("%Y")
    case_id = f"DFA-{year}-TC-{uuid.uuid4().hex[:8].upper()}"

    log.info("=" * 60)
    log.info("  MFAD Pipeline Start")
    log.info("  case_id    : %s", case_id)
    log.info("  image_path : %s", image_path)
    log.info("  analyst    : %s", analyst_name)
    log.info("=" * 60)

    compiled = get_compiled_graph()

    initial_state: MFADState = {
        "image_path":        image_path,
        "case_id":           case_id,
        "analyst_name":      analyst_name,
        "reflection_passes": 0,
        "errors":            [],
        "agent_outputs":     {},
    }

    final_state = compiled.invoke(initial_state)

    master: MasterReport | None = final_state.get("master_report")
    if master is None:
        # CLIP-gate path: build a minimal MasterReport so the API contract holds.
        master = MasterReport(
            case_id=case_id,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            analyst_name=analyst_name,
            image_path=image_path,
            preprocessing=final_state.get("preprocessing") or PreprocessingResult(image_path=image_path),
            fusion=FusionResult(decision="INCONCLUSIVE"),
            errors=final_state.get("errors", [])
                   + ([final_state["fatal_error"]] if final_state.get("fatal_error") else []),
        )

    log.info("=" * 60)
    log.info("  MFAD Pipeline Complete")
    log.info("  decision   : %s", master.fusion.decision)
    log.info("  score      : %s", master.fusion.final_score)
    log.info("  report     : %s", final_state.get("report_path", "N/A"))
    log.info("=" * 60)

    return master


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="MFAD — Multimodal Forensic Agent for Deepfake Detection"
    )
    parser.add_argument("image_path",    help="Path to image (jpg/png)")
    parser.add_argument("--analyst",     default="MFAD-CLI")
    parser.add_argument("--output-json", action="store_true",
                        help="Print full master JSON to stdout")
    parser.add_argument("--gpu", default=None,
                        help="GPU id(s) to expose via CUDA_VISIBLE_DEVICES "
                             "(e.g. '0', '1', '0,1'). Use 'cpu' to force CPU. "
                             "Must be set BEFORE the first torch import — "
                             "this flag does that for you.")
    args = parser.parse_args()

    # GPU selection must happen before any agent (and thus torch) is imported.
    # All agent modules are lazy-imported inside _runner / _vlm_runner /
    # _geometry_runner, so setting this here is early enough.
    if args.gpu is not None:
        if str(args.gpu).lower() == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            log.info("GPU: forced CPU (CUDA_VISIBLE_DEVICES='')")
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            log.info("GPU: CUDA_VISIBLE_DEVICES=%s", args.gpu)

    master = analyse_image(args.image_path, analyst_name=args.analyst)

    if args.output_json:
        print(json.dumps(master.model_dump(mode="json"), indent=2, default=str))
    else:
        f = master.fusion
        print(f"\n{'─'*55}")
        print(f"  Case ID  : {master.case_id}")
        print(f"  Decision : {f.decision}")
        print(f"  Score    : {(f.final_score or 0):.1%}")
        print(f"  CI 95%   : {f.confidence_interval}")
        print(f"{'─'*55}\n")
