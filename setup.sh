#!/bin/bash
set -e

echo "=== Reasoning Object Tracking - Setup ==="

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate

echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "Installing SAM 3..."
pip install git+https://github.com/facebookresearch/sam3.git

echo ""
echo "=== Setup complete ==="
echo "Activate with: source venv/bin/activate"
echo "Run with: uvicorn backend.app:app --host 0.0.0.0 --port 8001"
