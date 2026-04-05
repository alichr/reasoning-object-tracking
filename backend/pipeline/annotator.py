import cv2
import numpy as np

from backend.config import FRAME_JPEG_QUALITY

# Distinct colors for different tracked objects (BGR)
COLORS = [
    (0, 255, 0),    # Green
    (255, 0, 0),    # Blue
    (0, 0, 255),    # Red
    (255, 255, 0),  # Cyan
    (0, 255, 255),  # Yellow
    (255, 0, 255),  # Magenta
    (128, 255, 0),  # Spring green
    (255, 128, 0),  # Azure
]


def annotate_frame(
    frame: np.ndarray,
    masks: list[np.ndarray],
    boxes: list[list[float]],
    labels: list[str],
    reasoning_text: str | None = None,
) -> bytes:
    """Draw masks, bounding boxes, and labels on a frame.

    Args:
        frame: BGR image (H, W, 3).
        masks: List of binary masks (H, W) per object.
        boxes: List of [x1, y1, x2, y2] per object.
        labels: List of label strings per object.
        reasoning_text: Optional reasoning text to overlay.

    Returns:
        JPEG-encoded bytes of the annotated frame.
    """
    overlay = frame.copy()

    for i, (mask, box, label) in enumerate(zip(masks, boxes, labels)):
        color = COLORS[i % len(COLORS)]

        # Draw semi-transparent mask
        colored_mask = np.zeros_like(frame)
        colored_mask[mask > 0] = color
        overlay = cv2.addWeighted(overlay, 1.0, colored_mask, 0.35, 0)

        # Draw bounding box
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        # Draw label background + text
        label_text = f"{label}"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(overlay, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            overlay, label_text, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA,
        )

    # Draw reasoning text at the bottom
    if reasoning_text:
        h, w = overlay.shape[:2]
        # Dark background bar
        cv2.rectangle(overlay, (0, h - 40), (w, h), (0, 0, 0), -1)
        cv2.putText(
            overlay, reasoning_text[:120], (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )

    # Encode to JPEG
    _, buf = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, FRAME_JPEG_QUALITY])
    return buf.tobytes()
