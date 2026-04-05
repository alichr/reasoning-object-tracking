import asyncio
import logging
import tempfile
from pathlib import Path
from typing import Awaitable, Callable

import cv2
import numpy as np
from PIL import Image

from backend.config import KEYFRAME_INTERVAL
from backend.models import gemma, sam
from backend.pipeline.annotator import annotate_frame
from backend.pipeline.frame_extractor import extract_and_save, frame_to_rgb

logger = logging.getLogger(__name__)


async def process_video(
    video_path: str,
    user_query: str,
    on_frame: Callable[[bytes, dict], Awaitable[None]],
):
    """Main pipeline: Gemma reasons → SAM tracks → annotated frames streamed.

    Args:
        video_path: Path to uploaded video file.
        user_query: User's abstract tracking query.
        on_frame: Async callback receiving (jpeg_bytes, metadata_dict) per frame.
    """
    with tempfile.TemporaryDirectory() as frames_dir:
        # Step 1: Extract frames
        logger.info(f"Extracting frames from {video_path}")
        frame_count, original_fps = extract_and_save(video_path, frames_dir)
        if frame_count == 0:
            raise ValueError("No frames extracted from video")

        # Step 2: Gemma reasons about frame 0 to identify tracking targets
        frame0_path = Path(frames_dir) / "000000.jpg"
        frame0_bgr = cv2.imread(str(frame0_path))
        frame0_pil = Image.fromarray(frame_to_rgb(frame0_bgr))

        logger.info(f"Gemma analyzing frame 0 for query: '{user_query}'")
        targets = await asyncio.to_thread(
            gemma.identify_targets, frame0_pil, user_query
        )
        logger.info(f"Gemma identified targets: {targets}")

        # Send initial reasoning info
        await on_frame(b"", {
            "type": "init",
            "targets": targets,
            "frame_count": frame_count,
            "fps": original_fps,
        })

        # Step 3: Start SAM tracking session with Gemma's descriptions
        session = sam.create_session(frames_dir, targets)
        session.initialize(frame_index=0)

        # State for async keyframe reasoning
        current_reasoning = ""
        reasoning_lock = asyncio.Lock()

        async def _run_keyframe_reasoning(frame_bgr: np.ndarray, labels: list[str]):
            """Run Gemma reasoning on a keyframe in the background."""
            nonlocal current_reasoning
            pil_img = Image.fromarray(frame_to_rgb(frame_bgr))
            result = await asyncio.to_thread(
                gemma.analyze_keyframe, pil_img, labels, user_query
            )
            async with reasoning_lock:
                current_reasoning = result.get("behavior", "")

                # Handle dynamic target updates
                updated = result.get("updated_targets")
                if updated and isinstance(updated, list):
                    logger.info(f"Gemma updated targets: {updated}")
                    # Note: adding new targets mid-tracking is complex;
                    # for now we log it. Full re-init would be needed for
                    # removing targets.

        # Step 4: Propagate tracking and stream results
        try:
            reasoning_task = None

            for frame_result in session.propagate():
                idx = frame_result.frame_index

                # Load the original frame for annotation
                frame_path = Path(frames_dir) / f"{idx:06d}.jpg"
                frame_bgr = cv2.imread(str(frame_path))

                # Map object IDs to labels
                labels = []
                for obj_id in frame_result.object_ids:
                    if obj_id < len(targets):
                        labels.append(targets[obj_id])
                    else:
                        labels.append(f"object_{obj_id}")

                # Kick off keyframe reasoning (non-blocking)
                if idx % KEYFRAME_INTERVAL == 0 and idx > 0:
                    if reasoning_task is None or reasoning_task.done():
                        reasoning_task = asyncio.create_task(
                            _run_keyframe_reasoning(frame_bgr, labels)
                        )

                # Get current reasoning text
                async with reasoning_lock:
                    reasoning_text = current_reasoning

                # Annotate and send frame
                jpeg_bytes = await asyncio.to_thread(
                    annotate_frame,
                    frame_bgr,
                    frame_result.masks,
                    frame_result.boxes,
                    labels,
                    reasoning_text,
                )

                metadata = {
                    "type": "frame",
                    "frame_index": idx,
                    "objects": [
                        {
                            "id": obj_id,
                            "label": label,
                            "box": box,
                        }
                        for obj_id, label, box in zip(
                            frame_result.object_ids, labels, frame_result.boxes
                        )
                    ],
                    "reasoning": reasoning_text,
                }

                await on_frame(jpeg_bytes, metadata)

                # Small yield to allow WebSocket sends to flush
                await asyncio.sleep(0)

            # Wait for any pending reasoning task
            if reasoning_task and not reasoning_task.done():
                await reasoning_task

        finally:
            session.close()

        await on_frame(b"", {"type": "done"})
