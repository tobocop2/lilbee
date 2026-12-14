"""Vision-model OCR helpers: prompt resolution and OpenAI-compatible image messages.

PDF rasterisation and the page loop now live inside xberg (the registered
lilbee-vision OCR backend); this module only builds the single-image request the
provider's ``vision_ocr`` sends to the vision server.
"""

OCR_PROMPT = (
    "Extract ALL text from this page as clean markdown. "
    "Preserve table structure using markdown table syntax. "
    "Include all rows, columns, headers, and page text exactly as shown."
)

FIGURE_CAPTION_PROMPT = (
    "Describe this figure in two sentences. Name every label, axis, number and arrow it shows."
)

# Lowercase family token (as in the model ref or GGUF path) -> the model's
# documented OCR prompt. Unlisted models fall back to OCR_PROMPT.
_NATIVE_OCR_PROMPTS: tuple[tuple[str, str], ...] = (
    ("deepseek-ocr", "<|grounding|>Convert the document to markdown."),
    ("glm-ocr", "OCR"),
)


def resolve_ocr_prompt(model_ref: str) -> str:
    """Return *model_ref*'s native OCR prompt, or the generic one if it has none."""
    needle = model_ref.lower()
    for family, prompt in _NATIVE_OCR_PROMPTS:
        if family in needle:
            return prompt
    return OCR_PROMPT


def image_part(media_type: str, b64: str) -> dict:
    """The OpenAI-compatible ``image_url`` content part for base64 image data."""
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}}


def _png_part(png_bytes: bytes) -> dict:
    """The content part for raw PNG bytes."""
    import base64

    return image_part("image/png", base64.b64encode(png_bytes).decode("ascii"))


def build_vision_messages(prompt: str, png_bytes: bytes) -> list[dict]:
    """Build OpenAI-compatible messages with image content for vision models.

    Uses the multipart content format expected by llama.cpp's mtmd pipeline.
    """
    return [
        {
            "role": "user",
            "content": [
                _png_part(png_bytes),
                {"type": "text", "text": prompt},
            ],
        }
    ]
