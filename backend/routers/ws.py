import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.pipeline.tracker import process_video
from backend.routers.upload import jobs

logger = logging.getLogger(__name__)

router = APIRouter()


@router.websocket("/ws/track/{job_id}")
async def track_websocket(websocket: WebSocket, job_id: str):
    """WebSocket endpoint that streams tracking results to the browser."""
    await websocket.accept()

    job = jobs.get(job_id)
    if not job:
        await websocket.send_json({"type": "error", "message": "Job not found"})
        await websocket.close()
        return

    video_path = job["video_path"]
    query = job["query"]

    logger.info(f"Starting tracking for job {job_id}: query='{query}'")

    async def on_frame(jpeg_bytes: bytes, metadata: dict):
        """Callback to send frame data over WebSocket."""
        try:
            # Send metadata as JSON text message
            await websocket.send_json(metadata)

            # Send frame as binary message (if non-empty)
            if jpeg_bytes:
                await websocket.send_bytes(jpeg_bytes)
        except WebSocketDisconnect:
            raise
        except Exception as e:
            logger.error(f"Error sending frame: {e}")

    try:
        await process_video(video_path, query, on_frame)
    except WebSocketDisconnect:
        logger.info(f"Client disconnected for job {job_id}")
    except Exception as e:
        logger.error(f"Pipeline error for job {job_id}: {e}", exc_info=True)
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        # Clean up job
        jobs.pop(job_id, None)
        try:
            await websocket.close()
        except Exception:
            pass
