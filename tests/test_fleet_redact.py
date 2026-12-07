"""The shared redaction helper hides each credential shape and leaves ordinary text alone."""

from __future__ import annotations

import pytest

from lilbee.providers.fleet.redact import redact_output

_HEX40 = "0123456789abcdef0123456789abcdef01234567"


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        pytest.param("Authorization: Token s3cr3tvalue9876 sent", "s3cr3tvalue9876", id="token"),
        pytest.param('"Authorization": "Token s3cr3tvalue9876"', "s3cr3tvalue9876", id="json"),
        pytest.param("GET /v1/models?key=AIzaSyD4mple9876 failed", "AIzaSyD4mple9876", id="query"),
        pytest.param("GET /v1?a=1&x-amz-signature=ab12cd34 failed", "ab12cd34", id="signature"),
        pytest.param("Cookie: session=abcd1234efgh; theme=dark", "abcd1234efgh", id="cookie"),
        pytest.param("Set-Cookie: sid=zz99yy88; Path=/", "zz99yy88", id="set-cookie"),
        pytest.param("aws_secret_access_key = wJalrXUtnFEMI/K7MDENG", "wJalrXUtnFEMI", id="aws"),
        pytest.param("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI", "wJalrXUtnFEMI", id="aws-upper"),
        pytest.param(f"leaked {_HEX40} here", _HEX40, id="hex40"),
        pytest.param(f"hash={_HEX40}", _HEX40, id="hex40-after-hash-key"),
        pytest.param(f"X-Hub-Signature: sha1={_HEX40}", _HEX40, id="hex40-after-sha1-key"),
        pytest.param("GET /v1?client_secret=abcd1234ef", "abcd1234ef", id="query-client-secret"),
        pytest.param("fetch https://user:p@ss@host.example/m failed", "ss@host", id="url-at"),
        pytest.param("fetch https://user:hunter2pass@host.example/m", "hunter2pass", id="url"),
    ],
)
def test_each_secret_shape_is_hidden(text: str, secret: str) -> None:
    shown = redact_output(text)
    assert secret not in shown
    assert "[redacted]" in shown


def test_a_url_password_with_an_at_sign_keeps_the_host() -> None:
    shown = redact_output("fetch https://user:p@ss@host.example/m failed")
    assert shown == "fetch https://[redacted]@host.example/m failed"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(f"built from commit {_HEX40} ok", id="labeled-git-hash"),
        pytest.param(f"/cache/models--x/snapshots/{_HEX40}/m.gguf", id="snapshot-path"),
        pytest.param(f"HEAD is now at {_HEX40} Fix the parser", id="git-reset-line"),
        pytest.param(f"Merge {_HEX40} into {_HEX40}", id="git-merge-line"),
        pytest.param(f"commit_hash={_HEX40}", id="commit-hash-key"),
        pytest.param(f"models/model-{_HEX40}.gguf", id="hash-in-file-name"),
        pytest.param(f"cache/{_HEX40}.json", id="hash-file-name"),
        pytest.param("https://api.example/v1/items?sort_key=name&cache-key=x", id="key-like-names"),
        pytest.param(f"sha256 {_HEX40}{_HEX40[:24]}", id="sha256"),
        pytest.param("loaded Qwen3-Embedding-0.6B-Q8_0.gguf from /models/cache/abc", id="model"),
        pytest.param("ggml_cuda_init: found 1 CUDA devices: Device 0: NVIDIA 1070 Ti", id="gpu"),
        pytest.param("max_tokens = 4096 token_count: 12 key not found", id="token-words"),
        pytest.param("https://models.example/m.gguf?download=true&rev=main", id="query"),
        pytest.param("Authorization: required for this model", id="authorization-word"),
        pytest.param("cookie jar is empty", id="cookie-word"),
    ],
)
def test_ordinary_diagnostic_text_is_unchanged(text: str) -> None:
    assert redact_output(text) == text
