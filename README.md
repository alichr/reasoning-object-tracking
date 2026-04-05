# Reasoning Object Tracking

Real-time object tracking system where **Gemma 4** reasons about what to track and **SAM 3** performs precise segmentation and tracking. Upload a video, describe what you want to track in natural language, and watch the system reason and track in real-time.

## How It Works

```
User: "track the person about to cross the street"
                    |
                    v
         Gemma 4 (reasoning)
    Analyzes frame → reasons about query
    → outputs: ["woman in red jacket near crosswalk"]
                    |
                    v
           SAM 3 (tracking)
    Segments & tracks identified objects
    across all video frames
                    |
                    v
        Every 30 frames (keyframes):
    Gemma re-evaluates → describes behavior
    → optionally updates tracking targets
                    |
                    v
      Annotated frames streamed to browser
      via WebSocket in real-time
```

The key insight: users give **abstract, high-level queries** (e.g., "follow the fastest moving object") and Gemma 4 translates those into **concrete object descriptions** that SAM 3 can segment and track. Gemma periodically re-evaluates to describe object behavior and update targets as the scene changes.

## Architecture

- **Gemma 4 E4B** — 4B parameter multimodal model with vision support (~5 GB VRAM)
- **SAM 3** — Segment Anything Model 3 for video segmentation and tracking (~4 GB VRAM)
- **FastAPI** backend with WebSocket streaming
- **Vanilla HTML/JS/CSS** frontend — no build step

## Requirements

- NVIDIA GPU with 12+ GB VRAM (tested on A6000 Pro 96 GB)
- Python 3.10+
- CUDA 12+

## Setup

```bash
git clone https://github.com/alichr/reasoning-object-tracking.git
cd reasoning-object-tracking

# Automated setup
chmod +x setup.sh
./setup.sh

# Or manual setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/sam3.git
```

Models are downloaded automatically from HuggingFace on first run.

## Usage

```bash
source venv/bin/activate
uvicorn backend.app:app --host 0.0.0.0 --port 8001
```

Open `http://localhost:8001` in your browser (or `http://<server-ip>:8001` from another machine).

1. Upload a video
2. Type a tracking query (e.g., "track the red car", "follow the person on the left")
3. Watch Gemma reason about the scene and SAM track the objects in real-time

## Project Structure

```
backend/
├── app.py                  # FastAPI entry point, model loading
├── config.py               # Model IDs, device settings, constants
├── models/
│   ├── gemma.py            # Gemma 4 E4B: identify_targets(), analyze_keyframe()
│   └── sam.py              # SAM 3: tracking sessions, propagation
├── pipeline/
│   ├── tracker.py          # Orchestrator: Gemma → SAM pipeline
│   ├── frame_extractor.py  # Video → JPEG frames
│   └── annotator.py        # Draw masks, boxes, labels on frames
└── routers/
    ├── upload.py            # POST /upload
    └── ws.py               # WebSocket /ws/track/{job_id}

frontend/
├── index.html
├── style.css
└── app.js
```

## Performance

Tested on NVIDIA A6000 Pro (96 GB):

| Component | Metric |
|-----------|--------|
| SAM 3 tracking | ~14 FPS |
| Gemma 4 reasoning | ~0.7s per keyframe |
| End-to-end pipeline | ~6-8 FPS |
| Total VRAM | ~9 GB |

## License

MIT
