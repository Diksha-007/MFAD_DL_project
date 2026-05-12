#!/bin/bash
# startup_web.sh — Start MANAS Lab web interface

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "═══════════════════════════════════════════════════════════════════════════"
echo "🚀 MANAS Lab Web Interface Startup"
echo "═══════════════════════════════════════════════════════════════════════════"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.9+"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "✓ Python $PYTHON_VERSION detected"

# Check if Flask is installed
if ! python3 -c "import flask" 2>/dev/null; then
    echo ""
    echo "⚠️  Flask not installed. Installing dependencies..."
    pip install -q Flask==3.1.3 Werkzeug==3.1.2
    echo "✓ Dependencies installed"
fi

# Verify master_agent can be imported
if ! python3 -c "import master_agent" 2>/dev/null; then
    echo "❌ Cannot import master_agent. Make sure you're in the MFAD directory."
    exit 1
fi

echo ""
echo "═══════════════════════════════════════════════════════════════════════════"
echo "📊 Lab Configuration"
echo "═══════════════════════════════════════════════════════════════════════════"
echo "Lab Name:        MANAS Lab"
echo "Lead Analyst:    Dr. Aditya Nigam"
echo "Reviewing Analyst: Dev Nagaich"
echo ""
echo "═══════════════════════════════════════════════════════════════════════════"
echo "🌐 Starting Web Server"
echo "═══════════════════════════════════════════════════════════════════════════"
echo ""
echo "✓ Open your browser and navigate to:"
echo "   👉 http://127.0.0.1:5000"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Run the Flask app
python3 web_app.py
