import os
from pathlib import Path

import torch

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# Model settings
GEMMA_MODEL_ID = "google/gemma-4-E4B-it"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16

# Pipeline settings
KEYFRAME_INTERVAL = 30  # Run Gemma reasoning every N frames
MAX_UPLOAD_SIZE_MB = 500
FRAME_JPEG_QUALITY = 85

# Server settings
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8001"))
