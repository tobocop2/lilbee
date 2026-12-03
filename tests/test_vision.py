"""Tests for the vision-message helpers (prompt resolution + image messages)."""

from __future__ import annotations


class TestResolveOcrPrompt:
    def test_native_prompt_for_known_family(self) -> None:
        from lilbee.vision import resolve_ocr_prompt

        assert resolve_ocr_prompt("vendor/glm-ocr-1b") == "OCR"
        assert resolve_ocr_prompt("deepseek-ocr").startswith("<|grounding|>")

    def test_generic_prompt_for_unknown_model(self) -> None:
        from lilbee.vision import OCR_PROMPT, resolve_ocr_prompt

        assert resolve_ocr_prompt("vendor/qwen-vl") == OCR_PROMPT


class TestImagePart:
    def test_builds_the_data_url_part(self) -> None:
        from lilbee.vision import image_part

        assert image_part("image/webp", "QUJD") == {
            "type": "image_url",
            "image_url": {"url": "data:image/webp;base64,QUJD"},
        }

    def test_png_bytes_are_encoded_into_the_part(self) -> None:
        import base64

        from lilbee.vision import build_vision_messages

        png_bytes = b"\x89PNG\r\n\x1a\n"
        part = build_vision_messages("p", png_bytes)[0]["content"][0]
        url = part["image_url"]["url"]
        assert url.startswith("data:image/png;base64,")
        assert base64.b64decode(url.split(",", 1)[1]) == png_bytes


class TestBuildVisionMessages:
    def test_builds_openai_format(self) -> None:
        from lilbee.vision import build_vision_messages

        messages = build_vision_messages("describe this", b"fake-png")
        assert len(messages) == 1
        msg = messages[0]
        assert msg["role"] == "user"
        content = msg["content"]
        assert isinstance(content, list)
        assert len(content) == 2
        assert content[0]["type"] == "image_url"
        assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert content[1]["type"] == "text"
        assert content[1]["text"] == "describe this"
