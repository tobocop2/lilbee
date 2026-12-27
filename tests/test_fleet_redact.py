"""The shared redaction helper hides each credential shape and leaves ordinary text alone."""

from __future__ import annotations

import json

import pytest

from lilbee.providers.fleet.redact import (
    REDACTED,
    SHAPES,
    KeyPart,
    closes_private_key,
    ends_inside_private_key,
    next_key_part,
    private_key_tail,
    redact_output,
)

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
        pytest.param("fetch https://tokabc123@host.example/m", "tokabc123", id="url-user-only"),
        pytest.param("fetch https://tokabc123:@host.example/m", "tokabc123", id="url-empty-pw"),
        pytest.param("fetch https://:hunter2pass@host.example/m", "hunter2pass", id="url-pw-only"),
        pytest.param("fetch https://tokabc123@host.example?a=b@c", "tokabc123", id="url-query-at"),
        pytest.param("fetch https://me@corp.io@host.example/m", "me@corp.io", id="url-user-at"),
        pytest.param(
            "fetch https://me@corp.io:hunter2pass@host.example/m",
            "hunter2pass",
            id="url-email-user",
        ),
        pytest.param("clone https://tokabc123@[::1]:8080/r.git", "tokabc123", id="url-ipv6"),
        pytest.param('["https://tokabc123@h.example","a@b.io"]', "tokabc123", id="url-user-json"),
        pytest.param("https://tokabc123@h.example,a@b.io", "tokabc123", id="url-user-comma"),
        pytest.param('["https://:hunter2pw@h.example","a@b.io"]', "hunter2pw", id="url-pw-json"),
        pytest.param("https://:hunter2pw@h.example,a@b.io", "hunter2pw", id="url-pw-comma"),
        pytest.param("fetch http://tokabc123@host.example/m", "tokabc123", id="url-user-http"),
        pytest.param("clone git+https://tokabc123@host.example/r", "tokabc123", id="url-user-git"),
        pytest.param("fetch HTTPS://tokabc123@host.example/m", "tokabc123", id="url-user-upper"),
        pytest.param("dial redis://:hunter2pw@host.example/0", "hunter2pw", id="url-pw-redis"),
        pytest.param("fetch https://us?er:hunter2pw@h/m", "hunter2pw", id="url-query-in-user"),
        pytest.param("fetch https://us#er:hunter2pw@h/m", "hunter2pw", id="url-hash-in-user"),
        pytest.param("fetch https://us[1]:hunter2pw@h/m", "hunter2pw", id="url-bracket-in-user"),
        pytest.param("fetch https://user:48151?x@h/m", "48151", id="url-digit-pw"),
    ],
)
def test_each_secret_shape_is_hidden(text: str, secret: str) -> None:
    shown = redact_output(text)
    assert secret not in shown
    assert "[redacted]" in shown


def test_a_url_password_with_an_at_sign_keeps_the_host() -> None:
    shown = redact_output("fetch https://user:p@ss@host.example/m failed")
    assert shown == "fetch https://[redacted]@host.example/m failed"


def test_one_part_url_credentials_on_two_lines_are_both_hidden() -> None:
    shown = redact_output("a https://tokabc123@one.example\nb https://:hunter2pass@two.example")
    assert shown == "a https://[redacted]@one.example\nb https://[redacted]@two.example"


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
        pytest.param("Set HF_ENDPOINT, or unset HF_ENDPOINT.", id="hub-address-setting"),
    ],
)
def test_ordinary_diagnostic_text_is_unchanged(text: str) -> None:
    assert redact_output(text) == text


_HF_TOKEN_SAMPLE = "hf_AbCdEf123456"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(f"X-Custom: {_HF_TOKEN_SAMPLE}", id="header"),
        pytest.param(f"GET https://hub.example/u/{_HF_TOKEN_SAMPLE}/m", id="address"),
        pytest.param(f"UPLOAD_ARG={_HF_TOKEN_SAMPLE}", id="environment-line"),
        pytest.param(f'{{"value": "{_HF_TOKEN_SAMPLE}"}}', id="json"),
        pytest.param(
            "Traceback (most recent call last):\n"
            '  File "x.py", line 1, in <module>\n'
            f"ValueError: cannot use {_HF_TOKEN_SAMPLE}",
            id="traceback",
        ),
        pytest.param(rf"first line\n{_HF_TOKEN_SAMPLE}", id="escaped-newline"),
        pytest.param(rf"first line\T{_HF_TOKEN_SAMPLE}", id="escaped-tab-upper"),
    ],
)
def test_a_hub_token_is_hidden_wherever_it_stands(text: str) -> None:
    assert redact_output(text) == text.replace(_HF_TOKEN_SAMPLE, REDACTED)


_SHAPE_SAMPLES: list[tuple[str, str, str]] = [
    (
        "pem-private-key",
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkq9w0B\n-----END PRIVATE KEY-----",
        "MIIEvQIBADANBgkq9w0B",
    ),
    ("bearer", "Authorization: Bearer abc123def456", "abc123def456"),
    ("basic", "Authorization: Basic dXNlcjpwYXNzd29yZDEyMw==", "dXNlcjpwYXNzd29yZDEyMw"),
    ("authorization-scheme", "Authorization: Token s3cr3tvalue9876", "s3cr3tvalue9876"),
    ("cookie", '{"Cookie": "session=abcd1234efgh"}', "abcd1234efgh"),
    ("hf-token", "using hf_AbCdEf123456", "AbCdEf123456"),
    ("github-token", "ghp_a1a1a1a1a1a1a1a1a1a1a1", "a1a1a1a1a1a1a1a1a1a1a1"),
    ("openai-key", "key sk-abcdefghij0123456789", "abcdefghij0123456789"),
    ("aws-key-id", "id AKIAABCDEFGHIJKLMNOP", "AKIAABCDEFGHIJKLMNOP"),
    ("slack-token", "xoxb-1234567890-abcdefghijk", "abcdefghijk"),
    ("jwt", "jwt eyJhbGciOi.eyJzdWIiOi.sigpart12", "sigpart12"),
    ("url-credential", "GET https://user:hunter2pass@host.example/m", "hunter2pass"),
    ("query-named-secret", "GET /v1/models?key=AIzaSyD4mple9876", "AIzaSyD4mple9876"),
    ("query-sensitive-name", "GET /o?X-Goog-Signature=0f1e2d3c4b5a6978", "0f1e2d3c4b5a6978"),
    ("named-secret", "password=hunter2", "hunter2"),
    (
        "sensitive-name-with-credential",
        "X-Session-Id: 9f8e7d6c5b4a39281706",
        "9f8e7d6c5b4a39281706",
    ),
    ("hex40", f"leaked {_HEX40} here", _HEX40),
]


def test_every_shape_has_a_sample_row() -> None:
    names = [shape.name for shape in SHAPES]
    sampled = {name for name, _text, _secret in _SHAPE_SAMPLES}
    assert names
    assert len(names) == len(set(names))
    assert sampled == set(names)


@pytest.mark.parametrize(
    ("name", "text", "secret"), [pytest.param(*row, id=row[0]) for row in _SHAPE_SAMPLES]
)
def test_each_shape_hides_its_sample(name: str, text: str, secret: str) -> None:
    shape = next(shape for shape in SHAPES if shape.name == name)
    assert shape.pattern.search(text) is not None
    assert secret not in redact_output(text)


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        pytest.param('{"Cookie": "session=abcd1234efgh"}', "abcd1234efgh", id="cookie-json-key"),
        pytest.param("Authorization: abcd1234efgh5678", "abcd1234efgh5678", id="bare-auth"),
        pytest.param('{"Authorization": "abcd1234efgh5678"}', "abcd1234efgh5678", id="bare-json"),
        pytest.param("?X-Goog-Signature=0f1e2d3c4b5a6978", "0f1e2d3c4b5a6978", id="goog-sig"),
        pytest.param(f"X-Hub-Token-{_HEX40}", _HEX40, id="hex-after-dash"),
        pytest.param(f"{_HEX40}.secret", _HEX40, id="hex-before-dot-word"),
        pytest.param(f"retry into {_HEX40}", _HEX40, id="hex-after-into"),
        pytest.param(f"Merge {_HEX40} failed", _HEX40, id="hex-after-merge"),
        pytest.param(f"rev {_HEX40}", _HEX40, id="hex-after-rev"),
        pytest.param("X-Api-Key: abcd1234efgh5678", "abcd1234efgh5678", id="api-key-header"),
        pytest.param('{"client_secret": "abcd1234efgh"}', "abcd1234efgh", id="client-secret-json"),
        pytest.param("?accessToken=abcd1234efgh5678", "abcd1234efgh5678", id="camel-token"),
        pytest.param("?code=abcd1234efgh5678&state=1", "abcd1234efgh5678", id="query-code"),
        pytest.param("-----BEGIN RSA PRIVATE KEY-----\nabc", "abc", id="pem-without-end"),
    ],
)
def test_the_shapes_of_the_open_issues_are_hidden(text: str, secret: str) -> None:
    assert secret not in redact_output(text)


def test_a_shape_inside_a_json_string_is_hidden() -> None:
    body = json.dumps({"detail": 'first\n{"Authorization": "Token s3cr3tvalue9876"}'})
    assert "s3cr3tvalue9876" not in redact_output(body)
    escaped = json.dumps({"detail": f"first\nX-Hub-Token-{_HEX40}"})
    assert _HEX40 not in redact_output(escaped)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Enter password: to continue", id="password-prompt"),
        pytest.param("Authorization: missing for this route", id="authorization-prose"),
        pytest.param(f"git reset --hard {_HEX40}", id="git-reset"),
        pytest.param(f"resolved revision={_HEX40}", id="revision-label"),
        pytest.param(f"Merge {_HEX40} into {_HEX40[::-1]}", id="merge-line"),
        pytest.param(f"wrote blobs/{_HEX40}.json", id="blob-path"),
        pytest.param(f"C:\\cache\\{_HEX40}.json", id="windows-path"),
        pytest.param('{"detail": "Authorization: required"}', id="prose-in-json"),
        pytest.param("sort_key=name&limit=20", id="short-query-values"),
        pytest.param("max_tokens = 4096 session ended", id="token-count-prose"),
        pytest.param("GET https://host.example/users/a@b.io", id="url-at-in-path"),
        pytest.param("GET https://host.example?mail=a@b.io", id="url-at-in-query"),
        pytest.param("GET https://host.example#a@b.io", id="url-at-in-fragment"),
        pytest.param("GET https://host.example:8080/a@b.io", id="url-port-path-at"),
        pytest.param("GET http://[::1]:8080/a@b.io", id="url-ipv6-path-at"),
        pytest.param('["https://host.example","a@b.io"]', id="url-then-mail-in-json"),
        pytest.param("GET https://:@host.example/m", id="url-empty-userinfo"),
        pytest.param("mail a@b.io about https://host.example", id="mail-beside-url"),
        pytest.param("git clone ssh://git@host.example/r.git", id="ssh-user"),
        pytest.param("pip install git+ssh://git@host.example/r.git", id="git-ssh-user"),
        pytest.param("dial mongodb://admin@host.example/db", id="mongodb-user"),
        pytest.param("get ftp://anonymous@host.example/f", id="ftp-user"),
        pytest.param("pull docker://name@sha256:00", id="docker-digest"),
        pytest.param("resolve pkg://name@1.2.3", id="pkg-version"),
        pytest.param("open mailto:a@b.io", id="mailto"),
    ],
)
def test_ordinary_text_next_to_a_shape_name_is_unchanged(text: str) -> None:
    assert redact_output(text) == text


def test_a_word_after_a_quoted_name_is_still_hidden() -> None:
    shown = redact_output('{"password": "hunter"}')
    assert "hunter" not in shown
    assert REDACTED in shown


def test_a_15_letter_word_after_a_sensitive_name_and_colon_stays_readable() -> None:
    text = "session: abcdefghijklmno"
    assert redact_output(text) == text


def test_a_16_letter_word_after_a_sensitive_name_and_colon_is_hidden() -> None:
    shown = redact_output("session: abcdefghijklmnop")
    assert "abcdefghijklmnop" not in shown
    assert REDACTED in shown


_OTHER40 = "fedcba9876543210fedcba9876543210fedcba98"


def test_a_secret_after_a_git_line_is_hidden_and_the_git_hash_stays() -> None:
    text = f"commit {_HEX40}\nleaked {_OTHER40}\n"
    shown = redact_output(text)
    assert _HEX40 in shown
    assert _OTHER40 not in shown


def test_a_secret_on_the_same_line_after_a_git_hash_is_hidden() -> None:
    shown = redact_output(f"commit {_HEX40} token {_OTHER40}")
    assert _HEX40 in shown
    assert _OTHER40 not in shown


def test_a_hash_at_the_start_of_a_git_line_stays() -> None:
    text = f"commit {_HEX40}"
    assert redact_output(text) == text
    assert redact_output(f"x\n{text}") == f"x\n{text}"


def test_a_hash_right_after_a_label_at_the_start_of_the_text_stays() -> None:
    text = f"revision={_HEX40}"
    assert redact_output(text) == text


@pytest.mark.parametrize("dropped", ["query-named-secret", "query-sensitive-name"])
def test_a_query_shape_is_the_only_one_that_hides_its_sample(
    dropped: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the shape, its sample shows: no other shape covers the same text."""
    from lilbee.providers.fleet import redact

    text, secret = next((t, s) for n, t, s in _SHAMPLES if n == dropped)
    monkeypatch.setattr(redact, "SHAPES", tuple(s for s in SHAPES if s.name != dropped))
    assert secret in redact_output(text)


_SHAMPLES = [
    # A short value: the named-secret and the long-value shapes both skip it.
    ("query-named-secret", "GET /v1/models?key=ab12", "ab12"),
    # A value under 16 characters: the long-value shape skips it.
    ("query-sensitive-name", "GET /o?X-Goog-Signature=0f1e2d3c4b", "0f1e2d3c4b"),
]


@pytest.mark.parametrize(("name", "text", "secret"), _SHAMPLES, ids=[row[0] for row in _SHAMPLES])
def test_a_query_sample_is_hidden_with_its_shape(name: str, text: str, secret: str) -> None:
    assert name in {shape.name for shape in SHAPES}
    assert secret not in redact_output(text)


_BEGIN = "-----BEGIN PRIVATE KEY-----\n"
_END = "-----END PRIVATE KEY-----\n"


@pytest.mark.parametrize(
    ("line", "closes"),
    [
        ("-----END PRIVATE KEY-----\n", True),
        ("-----end rsa private key-----", True),
        ("abc\n", False),
    ],
)
def test_a_line_closes_a_private_key_only_when_it_holds_the_end_marker(
    line: str, closes: bool
) -> None:
    assert closes_private_key(line) is closes


@pytest.mark.parametrize(
    ("text", "open_"),
    [
        ("plain text\n", False),
        (f"{_BEGIN}abc\n", True),
        (f"{_BEGIN}abc\n{_END}", False),
        (f"{_BEGIN}abc\n{_END}{_BEGIN}", True),
    ],
)
def test_a_text_ends_inside_a_private_key_only_when_the_block_is_open(
    text: str, open_: bool
) -> None:
    assert ends_inside_private_key(text) is open_


@pytest.mark.parametrize(
    ("line", "tail"),
    [
        ("-----END PRIVATE KEY----- done", " done"),
        ("-----END RSA PRIVATE KEY-----", ""),
        ("no marker here", ""),
    ],
)
def test_the_text_after_a_private_key_end_marker_is_the_tail_of_the_line(
    line: str, tail: str
) -> None:
    assert private_key_tail(line) == tail


@pytest.mark.parametrize(
    ("line", "part", "after"),
    [
        ("Proc-Type: 4,ENCRYPTED", KeyPart.OPEN, KeyPart.HEADERS),
        ("  dek-info: AES-128-CBC,0123", KeyPart.HEADERS, KeyPart.HEADERS),
        ("Proc-Type: 4,ENCRYPTED", KeyPart.BODY, None),
        ("", KeyPart.HEADERS, KeyPart.BODY),
        ("  \r", KeyPart.HEADERS, KeyPart.BODY),
        ("", KeyPart.OPEN, None),
        ("", KeyPart.BODY, None),
        ("QUJDREVG+/==", KeyPart.OPEN, KeyPart.BODY),
        (" QUJD \r", KeyPart.BODY, KeyPart.BODY),
        ("request 5 finished", KeyPart.BODY, None),
        ("Traceback (most recent call last):", KeyPart.OPEN, None),
    ],
)
def test_a_line_inside_a_private_key_moves_the_part_or_ends_the_key(
    line: str, part: KeyPart, after: KeyPart | None
) -> None:
    assert next_key_part(line, part) is after
