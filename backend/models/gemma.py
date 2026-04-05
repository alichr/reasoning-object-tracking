import json
import logging
from typing import Optional

import torch
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

from backend.config import DTYPE, GEMMA_MODEL_ID

logger = logging.getLogger(__name__)

_processor: Optional[AutoProcessor] = None
_model: Optional[Gemma4ForConditionalGeneration] = None


def load_model():
    """Load Gemma 4 E4B model and processor."""
    global _processor, _model
    logger.info(f"Loading Gemma model: {GEMMA_MODEL_ID}")
    _processor = AutoProcessor.from_pretrained(GEMMA_MODEL_ID)
    _model = Gemma4ForConditionalGeneration.from_pretrained(
        GEMMA_MODEL_ID,
        torch_dtype=DTYPE,
        device_map="auto",
    )
    _model.eval()
    logger.info("Gemma model loaded successfully")


def _generate(image: Image.Image, prompt: str, max_new_tokens: int = 256) -> str:
    """Run a single inference with image + text prompt."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    input_text = _processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = _processor(
        text=input_text, images=[image], return_tensors="pt"
    ).to(_model.device)

    with torch.inference_mode():
        output_ids = _model.generate(**inputs, max_new_tokens=max_new_tokens)

    # Decode only the generated tokens (skip the input)
    generated_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    return _processor.decode(generated_ids, skip_special_tokens=True).strip()


def identify_targets(image: Image.Image, user_query: str) -> list[str]:
    """Analyze frame 0 and reason about what objects to track.

    Given an abstract user query, returns concrete object descriptions
    that SAM 3 can use as text prompts.
    """
    prompt = (
        f"The user wants to track objects in this video. Their request is: \"{user_query}\"\n\n"
        "Look at this frame and reason about which specific objects match the user's request. "
        "Return a JSON array of short, concrete object descriptions that a segmentation model "
        "can use to find and track these objects. Each description should be a noun phrase "
        "identifying the object visually (e.g., \"red car on the left\", \"person in blue jacket\").\n\n"
        "Return ONLY the JSON array, no other text. Example: [\"red car\", \"person in blue jacket\"]"
    )
    response = _generate(image, prompt, max_new_tokens=128)

    # Parse JSON array from response
    try:
        # Try to find a JSON array in the response
        start = response.index("[")
        end = response.index("]") + 1
        targets = json.loads(response[start:end])
        if isinstance(targets, list) and all(isinstance(t, str) for t in targets):
            logger.info(f"Identified targets: {targets}")
            return targets
    except (ValueError, json.JSONDecodeError):
        pass

    # Fallback: split by commas or use the whole response
    logger.warning(f"Could not parse JSON from Gemma response: {response}")
    targets = [t.strip().strip('"\'') for t in response.split(",") if t.strip()]
    return targets if targets else [user_query]


def analyze_keyframe(
    image: Image.Image,
    tracked_labels: list[str],
    user_query: str,
) -> dict:
    """Analyze a keyframe to describe object behavior and optionally update targets.

    Returns:
        {
            "behavior": str,  # Description of what objects are doing
            "updated_targets": list[str] | None  # New targets if scene changed, else None
        }
    """
    labels_str = ", ".join(f'"{l}"' for l in tracked_labels)
    prompt = (
        f"You are tracking these objects in a video: [{labels_str}]\n"
        f"The user's original request was: \"{user_query}\"\n\n"
        "Analyze this frame and respond with a JSON object:\n"
        "1. \"behavior\": Briefly describe what the tracked objects are doing and any interactions.\n"
        "2. \"updated_targets\": If the scene has changed significantly and different objects "
        "should now be tracked to fulfill the user's request, provide a new list of object "
        "descriptions. Otherwise set to null.\n\n"
        "Return ONLY the JSON object. Example:\n"
        "{\"behavior\": \"The red car is turning left at the intersection\", \"updated_targets\": null}"
    )
    response = _generate(image, prompt, max_new_tokens=200)

    try:
        start = response.index("{")
        end = response.rindex("}") + 1
        result = json.loads(response[start:end])
        if "behavior" in result:
            return {
                "behavior": str(result["behavior"]),
                "updated_targets": result.get("updated_targets"),
            }
    except (ValueError, json.JSONDecodeError):
        pass

    logger.warning(f"Could not parse JSON from Gemma keyframe response: {response}")
    return {"behavior": response, "updated_targets": None}
