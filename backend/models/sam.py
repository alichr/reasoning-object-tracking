import logging
from dataclasses import dataclass, field

import numpy as np
import torch

logger = logging.getLogger(__name__)

_predictor = None


@dataclass
class FrameResult:
    """Result for a single frame from SAM 3 tracking."""
    frame_index: int
    object_ids: list[int] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)  # List of H x W binary masks
    boxes: list[list[float]] = field(default_factory=list)  # List of [x1, y1, x2, y2]


class TrackingSession:
    """Manages a SAM 3 video tracking session."""

    def __init__(self, video_dir: str, text_prompts: list[str]):
        self.video_dir = video_dir
        self.text_prompts = text_prompts
        self._session_id: str | None = None

    def initialize(self, frame_index: int = 0):
        """Start tracking session with text prompts on the given frame."""
        global _predictor

        logger.info(
            f"Starting tracking session with prompts: {self.text_prompts} "
            f"on frame {frame_index}"
        )

        # Start a session — returns {"session_id": ...}
        result = _predictor.start_session(resource_path=self.video_dir)
        self._session_id = result["session_id"]

        # Add text prompts for each object to track
        for obj_id, prompt in enumerate(self.text_prompts):
            _predictor.add_prompt(
                session_id=self._session_id,
                frame_idx=frame_index,
                text=prompt,
                obj_id=obj_id,
            )
            logger.info(f"Added text prompt obj_id={obj_id}: '{prompt}'")

    def propagate(self):
        """Propagate tracking through all frames. Yields FrameResult per frame."""
        global _predictor

        # propagate_in_video yields {"frame_index": int, "outputs": dict}
        # outputs keys: out_obj_ids, out_probs, out_boxes_xywh, out_binary_masks, frame_stats
        for item in _predictor.propagate_in_video(
            self._session_id,
            propagation_direction="forward",
        ):
            frame_idx = item["frame_index"]
            outputs = item["outputs"]

            obj_ids = outputs["out_obj_ids"]        # (N,) numpy
            binary_masks = outputs["out_binary_masks"]  # (N, H, W) numpy
            boxes_xywh = outputs["out_boxes_xywh"]  # (N, 4) numpy

            result = FrameResult(frame_index=frame_idx)
            for i, obj_id in enumerate(obj_ids):
                result.object_ids.append(int(obj_id))
                result.masks.append(binary_masks[i])  # H x W binary

                # Convert xywh to xyxy
                x, y, w, h = boxes_xywh[i]
                box = [float(x), float(y), float(x + w), float(y + h)]
                result.boxes.append(box)

            yield result

    def add_new_targets(self, text_prompts: list[str], frame_index: int):
        """Add new tracking targets mid-video (called when Gemma updates targets)."""
        global _predictor

        next_id = len(self.text_prompts)
        for i, prompt in enumerate(text_prompts):
            obj_id = next_id + i
            _predictor.add_prompt(
                session_id=self._session_id,
                frame_idx=frame_index,
                text=prompt,
                obj_id=obj_id,
            )
            self.text_prompts.append(prompt)
            logger.info(f"Added new target obj_id={obj_id}: '{prompt}'")

    def close(self):
        """Clean up the tracking session."""
        global _predictor
        if self._session_id is not None and _predictor is not None:
            try:
                _predictor.close_session(self._session_id)
            except Exception as e:
                logger.warning(f"Error closing session: {e}")
        self._session_id = None


def load_model():
    """Load SAM 3 video predictor."""
    global _predictor
    logger.info("Loading SAM 3 model...")

    from sam3.model_builder import build_sam3_video_predictor

    _predictor = build_sam3_video_predictor()
    logger.info("SAM 3 model loaded successfully")


def create_session(video_dir: str, text_prompts: list[str]) -> TrackingSession:
    """Create a new tracking session."""
    return TrackingSession(video_dir=video_dir, text_prompts=text_prompts)
