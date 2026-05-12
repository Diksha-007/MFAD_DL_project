"""
web_app.py — Flask web interface for MFAD detection pipeline.

Wraps master_agent.py without modifying it. Provides:
- HTML form for image + metadata submission
- REST API endpoints for analysis
- PDF report download with custom lab/analyst info
"""

from __future__ import annotations

import base64
import json
import logging
import os
import sys
import tempfile
from datetime import datetime
from io import BytesIO
from pathlib import Path

import torch
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename

# Add parent dir to path for imports
_PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(_PROJECT_ROOT))

from contracts import MasterReport
from master_agent import analyse_image
from report_agent.template import build_report

# Configure logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("web_app")

# Flask app config
app = Flask(__name__, static_folder=str(_PROJECT_ROOT / 'templates'), static_url_path='/static', template_folder=str(_PROJECT_ROOT / 'templates'))
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB max upload
app.config['UPLOAD_FOLDER'] = str(_PROJECT_ROOT / 'uploads')
app.config['REPORTS_FOLDER'] = str(_PROJECT_ROOT / 'reports')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORTS_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

# In-memory cache for analysis results (analysis_id -> {report, metadata})
ANALYSIS_CACHE = {}

# Lab & analyst configuration
LAB_CONFIG = {
    "lab_name": "MANAS Lab",
    "lead_analyst": "Dr. Aditya Nigam",
    "reviewing_analyst": "Dev Nagaich",
}


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Serve the main web interface."""
    return render_template('index.html', lab_config=LAB_CONFIG)


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    API endpoint for deepfake analysis (facial analysis only).
    
    Form fields:
    - image: uploaded image file
    - subject_name: whose image it is (e.g., "John Doe", "Unknown")
    - reviewing_analyst: name of reviewing analyst
    """
    try:
        # Validate request
        if 'image' not in request.files:
            return jsonify({"error": "No image provided"}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_file(file.filename):
            return jsonify({"error": f"File type not allowed. Allowed: {ALLOWED_EXTENSIONS}"}), 400
        
        # Get metadata from form
        subject_name = request.form.get('subject_name', 'Unknown').strip()
        submitting_party = request.form.get('submitting_party', 'Not Specified').strip()
        reviewing_analyst = request.form.get('reviewing_analyst', 'Dev Nagaich').strip()
        
        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        temp_path = Path(app.config['UPLOAD_FOLDER']) / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        file.save(str(temp_path))
        
        log.info(f"[API] Analyzing: {temp_path.name} | Subject: {subject_name} | Submitting: {submitting_party} | Reviewing: {reviewing_analyst}")
        
        # Run full analysis pipeline with fixed lead analyst (analyse_image returns MasterReport)
        master_report = analyse_image(str(temp_path), analyst_name=LAB_CONFIG['lead_analyst'])
        
        # Store in cache for PDF generation
        analysis_id = temp_path.stem
        ANALYSIS_CACHE[analysis_id] = {
            "master_report": master_report,
            "subject_name": subject_name,
            "submitting_party": submitting_party,
            "reviewing_analyst": reviewing_analyst,
            "image_path": str(temp_path),
            "timestamp": datetime.now(),
        }
        
        # Serialize report to JSON
        report_json = json.loads(master_report.model_dump_json()) if hasattr(master_report, 'model_dump_json') else master_report.model_dump(mode='json')
        
        # Extract key findings for summary
        fusion = master_report.fusion if hasattr(master_report, 'fusion') else None
        summary = {
            "case_id": master_report.case_id,
            "decision": fusion.decision if fusion else "UNKNOWN",
            "score": float(fusion.final_score or 0) if fusion else 0.0,
            "confidence_interval": str(fusion.confidence_interval) if fusion else "N/A",
        }
        
        # Serialize result
        result = {
            "status": "success",
            "analysis_id": analysis_id,
            "timestamp": datetime.now().isoformat(),
            "image_file": filename,
            "subject_name": subject_name,
            "reviewing_analyst": reviewing_analyst,
            "summary": summary,
            "report": report_json,
        }
        
        log.info(f"[API] Analysis complete: {temp_path.name} -> Decision: {summary['decision']} ({summary['score']:.1%})")
        return jsonify(result), 200
    
    except Exception as e:
        log.error(f"[API] Error during analysis: {e}", exc_info=True)
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500


@app.route('/api/report/<analysis_id>', methods=['GET'])
def get_report(analysis_id: str):
    """
    Generate and download PDF report for a completed analysis.
    
    Query params:
    - format: "pdf" (default), "json"
    """
    try:
        if analysis_id not in ANALYSIS_CACHE:
            return jsonify({"error": f"Analysis {analysis_id} not found. Has it been completed?"}), 404
        
        cached = ANALYSIS_CACHE[analysis_id]
        master_report = cached["master_report"]
        report_format = request.args.get('format', 'pdf').lower()
        
        if report_format == 'json':
            result = {
                "analysis_id": analysis_id,
                "timestamp": cached["timestamp"].isoformat(),
                "subject_name": cached["subject_name"],
                "reviewing_analyst": cached["reviewing_analyst"],
                "report": json.loads(master_report.model_dump_json()) if hasattr(master_report, 'model_dump_json') else master_report.model_dump(mode='json'),
            }
            return jsonify(result), 200
        
        elif report_format == 'pdf':
            pdf_bytes = generate_pdf_report_with_metadata(
                master_report,
                subject_name=cached["subject_name"],
                submitting_party=cached["submitting_party"],
                reviewing_analyst=cached["reviewing_analyst"],
                image_path=cached["image_path"],
            )
            
            return send_file(
                BytesIO(pdf_bytes),
                mimetype='application/pdf',
                as_attachment=True,
                download_name=f"MANAS_Lab_{cached['subject_name']}_{analysis_id}.pdf"
            )
        
        else:
            return jsonify({"error": f"Unknown format: {report_format}. Use 'pdf' or 'json'."}), 400
    
    except Exception as e:
        log.error(f"[API] Error generating report: {e}", exc_info=True)
        return jsonify({"error": f"Report generation failed: {str(e)}"}), 500


def generate_pdf_report_with_metadata(master_report: MasterReport, subject_name: str,
                                      submitting_party: str, reviewing_analyst: str,
                                      image_path: str) -> bytes:
    """
    Generate a complete PDF report with all analysis results and metadata.
    """
    ctx = {
        "lab_name": LAB_CONFIG["lab_name"],
        "lead_analyst": LAB_CONFIG["lead_analyst"],
        "reviewing_analyst": reviewing_analyst,
        "subject_name": subject_name,
        "submitting_party": submitting_party,
        "case_id": master_report.case_id,
        "timestamp": datetime.now().isoformat(),
        "image_path": image_path,
    }
    
    # Extract all agent results
    for agent_name in ['preprocessing', 'geometry', 'frequency', 'texture', 'vlm', 'biological', 'metadata', 'fusion']:
        if hasattr(master_report, agent_name):
            agent_result = getattr(master_report, agent_name)
            if agent_result:
                ctx.update(agent_result.model_dump() if hasattr(agent_result, 'model_dump') else vars(agent_result))
    
    # Write to temporary file and read bytes
    with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
        tmp_path = tmp.name
    try:
        build_report(ctx, tmp_path)
        with open(tmp_path, 'rb') as f:
            pdf_bytes = f.read()
        return pdf_bytes
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.route('/api/status', methods=['GET'])
def status():
    """Health check endpoint."""
    gpu_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if gpu_available else 0
    
    return jsonify({
        "status": "online",
        "timestamp": datetime.now().isoformat(),
        "lab": LAB_CONFIG['lab_name'],
        "lead_analyst": LAB_CONFIG['lead_analyst'],
        "reviewing_analyst": LAB_CONFIG['reviewing_analyst'],
        "cuda_available": gpu_available,
        "gpu_count": gpu_count,
    }), 200


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large errors."""
    return jsonify({"error": "File too large. Max size: 50 MB"}), 413


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({"error": "Endpoint not found"}), 404


if __name__ == '__main__':
    log.info(f"Starting MANAS Lab web interface...")
    log.info(f"Lab: {LAB_CONFIG['lab_name']}")
    log.info(f"Lead Analyst: {LAB_CONFIG['lead_analyst']}")
    log.info(f"Reviewing Analyst: {LAB_CONFIG['reviewing_analyst']}")
    
    # Run Flask on localhost:5000
    app.run(host="0.0.0.0", port=5000)
