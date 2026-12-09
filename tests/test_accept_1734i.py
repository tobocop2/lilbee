"""Acceptance rows for #1734 part 1: opt-in ingest of the images a chat request carries.

Copied with accept_1734.py (its request helpers) into tests/ of a clone at origin/main and
run with ``pytest -s``. Requests go through the real Litestar routes (/v1/messages,
/v1/messages/count_tokens, /v1/chat/completions) to a fake engine. Ingest is observed at
the end of the existing upload path: the documents folder, and the sync that
``add_uploads_stream`` runs (a recording stub). The oracle is the table in
rulings/1734.md (``## Image ingest``), written here as plain data and hashlib; it never
calls the code under test.

Row kinds: FIX = red at the base (ingest on, an image the rule ingests); HOLD = green at
the base and at the head (setting off, or an image the rule never ingests, or a context
that must not change); CONTROL = proves the instrument (the upload path itself).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from litestar import Litestar
from litestar.testing import AsyncTestClient

from tests.test_accept_1734 import (  # noqa: F401  (_auth is a fixture)
    REF,
    FakeEngine,
    Images,
    Rows,
    _auth,
    a_image,
    drop_count,
    image_parts_in,
    install,
    post,
    text,
    w_image,
)

from lilbee.server.anthropic_api.routes import anthropic_router
from lilbee.server.chat_completions_api.routes import completions_router

EXT = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif", "image/webp": "webp"}
FOLDER = "agent-images"
SETTING = "ingest_chat_images"
MESSAGES = "/v1/messages"
CHAT = "/v1/chat/completions"


@dataclass(frozen=True)
class Img:
    media: str
    data: str

    @property
    def raw(self) -> bytes:
        return base64.b64decode(self.data)

    @property
    def name(self) -> str:
        return f"{FOLDER}/{hashlib.sha256(self.raw).hexdigest()[:32]}.{EXT[self.media]}"

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()[:32]


def img(n: int, media: str = "image/png") -> Img:
    return Img(media, base64.b64encode(f"agent-image-{n}".encode()).decode())


# ---------------------------------------------------------------- the instrument


class Library:
    """What the upload path did: the documents folder and the sync calls."""

    def __init__(self, documents: Path) -> None:
        self.documents = documents
        self.sync_calls = 0
        self.fail = False
        self.gate: asyncio.Event | None = None

    def files(self) -> dict[str, bytes]:
        return {
            p.relative_to(self.documents).as_posix(): p.read_bytes()
            for p in sorted(self.documents.rglob("*"))
            if p.is_file()
        }

    def mtimes(self) -> dict[str, int]:
        return {
            p.relative_to(self.documents).as_posix(): p.stat().st_mtime_ns
            for p in self.documents.rglob("*")
            if p.is_file()
        }

    async def fake_sync(self, **_kwargs: Any) -> Any:
        from lilbee.server.models import SyncSummary

        self.sync_calls += 1
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            raise RuntimeError("sync failed")
        return SyncSummary()


async def settle(lib: Library, want: set[str], seconds: float = 3.0) -> dict[str, bytes]:
    """Wait for the folder to hold *want*, then wait a little more for surplus files."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and set(lib.files()) != want:
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.3 if want else 0.4)
    return lib.files()


def set_setting(monkeypatch: Any, on: bool) -> bool:
    from lilbee.core.config import cfg

    try:
        monkeypatch.setattr(cfg, SETTING, on)
    except (AttributeError, ValueError):
        return False
    return True


# ---------------------------------------------------------------- cases


def user_turn(*images: Img, with_text: bool = True) -> dict[str, Any]:
    parts = ([text("q")] if with_text else []) + [a_image(i.media, i.data) for i in images]
    return {"role": "user", "content": parts}


def tool_turn(*images: Img, tid: str = "toolu_1") -> list[dict[str, Any]]:
    use = {"type": "tool_use", "id": tid, "name": "look", "input": {}}
    result = {
        "type": "tool_result",
        "tool_use_id": tid,
        "content": [text("seen"), *[a_image(i.media, i.data) for i in images]],
    }
    return [
        {"role": "assistant", "content": [text("calling"), use]},
        {"role": "user", "content": [result]},
    ]


def role_image(role: str, image: Img) -> dict[str, Any]:
    return {"role": role, "content": [text(f"{role}-text"), a_image(image.media, image.data)]}


ASSISTANT = {"role": "assistant", "content": [text("ok")]}
NEXT = {"role": "user", "content": "next"}
URL_IMAGE = {"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:9/x.png"}}


@dataclass
class Step:
    """One request: its messages, the images the rule ingests from it, its status."""

    messages: list[dict[str, Any]]
    ingested: list[Img]  # every image the rule feeds to ingest, duplicates kept
    dropped: int = 0  # images no model reads, counted when the model has vision
    status: int = 200


def anthropic_cases() -> dict[str, list[Step]]:
    a, b, c = img(1), img(2, "image/jpeg"), img(3, "image/webp")
    a_jpeg = Img("image/jpeg", a.data)
    return {
        "user-one": [Step([user_turn(a)], [a])],
        "tool-result-one": [Step([user_turn(), *tool_turn(a)], [a])],
        "user-and-tool-result": [Step([user_turn(a), *tool_turn(b)], [a, b])],
        "three-distinct": [Step([user_turn(a, b, c)], [a, b, c])],
        "same-image-twice-in-a-turn": [Step([user_turn(a, a)], [a, a])],
        "same-image-in-two-turns": [Step([user_turn(a), ASSISTANT, user_turn(a)], [a, a])],
        "history-resent-with-a-new-image": [
            Step([user_turn(a)], [a]),
            Step([user_turn(a), ASSISTANT, user_turn(b)], [a, b]),
        ],
        "identical-request-twice": [Step([user_turn(a)], [a]), Step([user_turn(a)], [a])],
        "same-bytes-under-two-media-types": [
            Step([user_turn(a)], [a]),
            Step([user_turn(a_jpeg)], [a_jpeg]),
        ],
        "assistant-image-dropped": [Step([user_turn(), role_image("assistant", a), NEXT], [], 1)],
        "system-image-dropped": [Step([user_turn(), role_image("system", a), NEXT], [], 1)],
        "user-image-beside-assistant-image": [
            Step([user_turn(a), role_image("assistant", b), NEXT], [a], 1)
        ],
        "bad-image-beside-a-good-one": [
            Step([{"role": "user", "content": [text("q"), a_image(a.media, a.data), URL_IMAGE]}], [], 0, 400)
        ],
        "bad-tool-result-image-beside-a-good-one": [
            Step(
                [
                    user_turn(a),
                    *tool_turn(),
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [URL_IMAGE]}]},
                ],
                [],
                0,
                400,
            )
        ],
        "images-only-request": [Step([user_turn(a, with_text=False)], [a])],  # 400 without vision
    }


def chat_cases() -> dict[str, list[Step]]:
    a, b = img(11), img(12, "image/jpeg")
    call = {"id": "c1", "type": "function", "function": {"name": "look", "arguments": "{}"}}
    return {
        "user-one": [Step([{"role": "user", "content": [text("q"), w_image(a.media, a.data)]}], [a])],
        "same-image-twice": [
            Step([{"role": "user", "content": [text("q"), w_image(a.media, a.data), w_image(a.media, a.data)]}], [a, a])
        ],
        "history-resent-with-a-new-image": [
            Step([{"role": "user", "content": [text("q"), w_image(a.media, a.data)]}], [a]),
            Step(
                [
                    {"role": "user", "content": [text("q"), w_image(a.media, a.data)]},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": [text("n"), w_image(b.media, b.data)]},
                ],
                [a, b],
            ),
        ],
        "tool-message-image-dropped": [
            Step(
                [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "c1", "content": [text("seen"), w_image(a.media, a.data)]},
                ],
                [],
                1,
            )
        ],
        "assistant-image-dropped": [
            Step(
                [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": [text("a"), w_image(a.media, a.data)]},
                    {"role": "user", "content": "next"},
                ],
                [],
                1,
            )
        ],
        "url-image": [
            Step(
                [{"role": "user", "content": [text("q"), {"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/x.png"}}]}],
                [],
                0,
                400,
            )
        ],
    }


def expected_after(steps: list[Step], index: int, vision: bool, images_only: bool) -> tuple[int, set[str], int]:
    """(status, files in the folder, sync batches) after step *index*, by the rule."""
    seen: set[str] = set()
    batches = 0
    status = 200
    for step in steps[: index + 1]:
        status = step.status
        if images_only and not vision:
            status = 400
        if status != 200:
            continue
        fresh = {i.digest: i.name for i in step.ingested if i.digest not in {n.split("/")[1].split(".")[0] for n in seen}}
        if fresh:
            seen |= set(fresh.values())
            batches += 1
    return status, seen, batches


async def run_case(
    client: Any,
    rows: Rows,
    monkeypatch: Any,
    tmp_path: Path,
    path: str,
    cid: str,
    steps: list[Step],
    vision: bool,
    stream: bool,
    on: bool,
) -> None:
    documents = tmp_path / f"d{rows.requests}"
    documents.mkdir()
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "documents_dir", documents)
    lib = Library(documents)
    monkeypatch.setattr("lilbee.data.ingest.sync", lib.fake_sync)
    present = set_setting(monkeypatch, on)
    images_only = cid.endswith("images-only-request")
    tag = f"{'on' if on else 'off'}/{'vision' if vision else 'text'}/{'sse' if stream else 'json'}"
    mtimes: list[dict[str, int]] = []
    for index, step in enumerate(steps):
        engine = FakeEngine(vision)
        install(engine)
        key = "messages" if path == MESSAGES else "messages"
        body: dict[str, Any] = {"model": REF, "messages": step.messages, "stream": stream}
        if path == MESSAGES:
            body["max_tokens"] = 64
        resp = await post(client, path, body)
        rows.requests += 1
        status, files_rule, batches_rule = expected_after(steps, index, vision, images_only)
        if not on:
            files_rule, batches_rule = set(), 0
        want_status = 400 if (images_only and not vision) else step.status
        got = await settle(lib, files_rule)
        mtimes.append(lib.mtimes())
        wire = image_parts_in(engine.received[0]) if engine.received else 0
        want_wire = len(step.ingested) if (vision and want_status == 200) else 0
        want_drop = (step.dropped if vision else step.dropped + len(step.ingested)) if want_status == 200 else 0
        by_bytes = {i.name: i.raw for s in steps[: index + 1] for i in s.ingested}
        bytes_ok = all(got.get(n) == by_bytes[n] for n in files_rule if n in got)
        ok = (
            resp.status_code == want_status
            and set(got) == files_rule
            and lib.sync_calls == batches_rule
            and bytes_ok
            and wire == want_wire
            and (want_status != 200 or drop_count(resp) == want_drop)
        )
        kind = "FIX" if (on and files_rule) else "HOLD"
        rows.add(
            f"INGEST {path.split('/')[-1]} {cid} step{index + 1}/{tag}",
            kind,
            ok,
            f"{want_status} files={sorted(n[-12:] for n in files_rule)} batches={batches_rule} wire={want_wire} dropped={want_drop}",
            f"{resp.status_code} files={sorted(n[-12:] for n in got)} batches={lib.sync_calls} wire={wire} dropped={drop_count(resp)}"
            + ("" if present or not on else " SETTING-ABSENT"),
        )
    if on and len(steps) > 1 and steps[0].ingested:
        first = steps[0].ingested[0].name
        stable = first in mtimes[0] and all(m.get(first) == mtimes[0][first] for m in mtimes[1:])
        rows.add(
            f"INGEST-ONCE {cid}/{tag}",
            "FIX" if not (steps[0].status != 200) else "HOLD",
            stable,
            "the first file is written once and not touched by a resend",
            f"mtimes={[m.get(first) for m in mtimes]}",
        )


# ---------------------------------------------------------------- single rows


async def single_rows(client: Any, rows: Rows, monkeypatch: Any, tmp_path: Path) -> None:
    from lilbee.core.config import cfg
    from lilbee.server import handlers

    a = img(21)

    def fresh(name: str) -> Library:
        documents = tmp_path / name
        documents.mkdir()
        monkeypatch.setattr(cfg, "documents_dir", documents)
        lib = Library(documents)
        monkeypatch.setattr("lilbee.data.ingest.sync", lib.fake_sync)
        return lib

    # CONTROL: the existing upload path ingests each image type the rule names.
    for media, ext in EXT.items():
        lib = fresh(f"control-{ext}")
        item = img(30 + len(ext), media)
        try:
            names = handlers.validate_upload_names([f"{FOLDER}/{item.digest}.{ext}"])
            stream = handlers.add_uploads_stream([(names[0], item.raw)])
            async for _event in stream:
                pass
            got = lib.files()
            ok = got == {item.name: item.raw} and lib.sync_calls == 1
            actual = f"files={sorted(got)} sync={lib.sync_calls}"
        except Exception as exc:  # report, do not hide: a refused extension is a finding
            ok, actual = False, f"{type(exc).__name__}: {exc}"[:160]
        rows.add(f"CONTROL upload path takes .{ext}", "HOLD", ok, "the file is written and one sync runs", actual)

    # Setting rows.
    from lilbee.core.config.model import Config

    field = Config.model_fields.get(SETTING)
    rows.add(
        "SETTING exists, bool, default off",
        "FIX",
        field is not None and field.default is False,
        f"Config.{SETTING} defaults to False",
        f"{None if field is None else field.default!r}",
    )
    from lilbee.app.settings_map import SETTINGS_MAP

    rows.add(
        "SETTING on the settings surface",
        "FIX",
        SETTING in SETTINGS_MAP,
        f"{SETTING} is a key of the settings map (CLI, TUI, REST, env follow from it)",
        f"in map={SETTING in SETTINGS_MAP}",
    )

    # count_tokens never ingests.
    lib = fresh("count")
    set_setting(monkeypatch, True)
    engine = FakeEngine(True)
    install(engine)
    resp = await post(
        client, "/v1/messages/count_tokens", {"model": REF, "messages": [user_turn(a)]}
    )
    rows.requests += 1
    got = await settle(lib, set())
    rows.add(
        "INGEST count_tokens with an image, on",
        "HOLD",
        resp.status_code == 200 and not got and lib.sync_calls == 0,
        "200, nothing ingested (an estimate is not a turn)",
        f"{resp.status_code} files={sorted(got)} sync={lib.sync_calls}",
    )

    # A body over the request cap is refused by the server; nothing is ingested.
    lib = fresh("big")
    set_setting(monkeypatch, True)
    big = base64.b64encode(os.urandom(11 * 1024 * 1024)).decode()
    engine = FakeEngine(True)
    install(engine)
    # The test app has no handler for the cap's exception, so it can surface as an exception.
    try:
        resp = await post(
            client,
            MESSAGES,
            {"model": REF, "max_tokens": 8, "messages": [user_turn(Img("image/png", big))]},
        )
        big_status = resp.status_code
    except Exception as exc:
        big_status = 413 if "RequestEntityTooLarge" in repr(exc) or "413" in repr(exc) else -1
    rows.requests += 1
    got = await settle(lib, set())
    rows.add(
        "INGEST body over the request cap, on",
        "HOLD",
        big_status == 413 and not got,
        "413, nothing ingested (the cap is the size limit)",
        f"{big_status} files={sorted(got)}",
    )

    # A failing ingest never changes the answer.
    for fail_kind in ("sync-raises", "off-request-path"):
        lib = fresh(fail_kind)
        set_setting(monkeypatch, True)
        if fail_kind == "sync-raises":
            lib.fail = True
        else:
            lib.gate = asyncio.Event()
        engine = FakeEngine(True)
        install(engine)
        try:
            resp = await asyncio.wait_for(
                post(client, MESSAGES, {"model": REF, "max_tokens": 8, "messages": [user_turn(a)]}),
                timeout=10,
            )
            status = resp.status_code
        except TimeoutError:
            status = -1
        rows.requests += 1
        if lib.gate is not None:
            lib.gate.set()
        got = await settle(lib, {a.name})
        rows.add(
            f"INGEST {fail_kind}: the answer does not wait for ingest nor fail with it",
            "FIX",
            status == 200 and set(got) == {a.name},
            "200 returned while the sync is blocked or failing; the file is still written",
            f"status={status} files={sorted(got)}",
        )


# ---------------------------------------------------------------- the test


async def test_accept_1734i(_auth, monkeypatch, tmp_path):
    from lilbee.core.config import cfg

    monkeypatch.setattr(cfg, "chat_model", REF)
    monkeypatch.setattr(cfg, "data_root", tmp_path / "root")
    (tmp_path / "root").mkdir()
    print("LILBEE_FILE", os.path.dirname(__import__("lilbee").__file__))
    rows = Rows()
    app = Litestar(
        route_handlers=[anthropic_router, completions_router],
        logging_config=None,
        request_max_body_size=10 * 1024 * 1024,
    )
    async with AsyncTestClient(app) as client:
        for path, cases in ((MESSAGES, anthropic_cases()), (CHAT, chat_cases())):
            for cid, steps in cases.items():
                for vision in (True, False):
                    for stream in (False, True):
                        for on in (True, False):
                            await run_case(client, rows, monkeypatch, tmp_path, path, cid, steps, vision, stream, on)
        try:
            await single_rows(client, rows, monkeypatch, tmp_path)
        except Exception as exc:
            rows.add("HARNESS single_rows aborted", "HOLD", False, "no exception", repr(exc))
    red, total = rows.show()
    fix = [r for r in rows.items if r[1] == "FIX"]
    hold = [r for r in rows.items if r[1] != "FIX"]
    print(
        f"SUMMARY requests={rows.requests} rows={total} "
        f"fix_red={sum(1 for r in fix if not r[2])}/{len(fix)} "
        f"hold_red={sum(1 for r in hold if not r[2])}/{len(hold)}"
    )
    assert red == 0, f"{red} rows red"
