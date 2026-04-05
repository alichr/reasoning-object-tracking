import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def extract_and_save(
    video_path: str, output_dir: str, fps: float | None = None
) -> tuple[int, float]:
    """Extract frames from video and save as numbered JPEGs.

    SAM 3's video predictor expects a directory of JPEG frames.

    Args:
        video_path: Path to the input video file.
        output_dir: Directory to save extracted JPEG frames.
        fps: Target FPS for extraction. None = use video's native FPS.

    Returns:
        (frame_count, original_fps)
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(
        f"Video: {total_frames} frames at {original_fps:.1f} FPS"
    )

    # Calculate frame interval for target FPS
    if fps and fps < original_fps:
        frame_interval = original_fps / fps
    else:
        frame_interval = 1.0
        fps = original_fps

    frame_count = 0
    source_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Only save frames at the target FPS interval
        if source_idx >= frame_count * frame_interval:
            frame_path = output / f"{frame_count:06d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            frame_count += 1

        source_idx += 1

    cap.release()
    logger.info(f"Extracted {frame_count} frames to {output_dir}")
    return frame_count, original_fps


def load_frame(frame_path: str) -> np.ndarray:
    """Load a single frame as BGR numpy array."""
    frame = cv2.imread(frame_path)
    if frame is None:
        raise ValueError(f"Cannot read frame: {frame_path}")
    return frame


def frame_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert BGR frame to RGB."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
