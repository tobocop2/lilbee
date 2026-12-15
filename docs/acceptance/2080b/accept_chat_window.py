"""Acceptance rows for the chat window of #2080: refusal order, history eviction, per engine class.

Run inside the lilbee venv of the tree under test, from the tree's root (tests/ is imported):
    python accept_chat_window.py [--record] [--arm NAME] [--list-arms]

The rule (rulings/2080b.md):
  R1  refusal order. A floor (system messages, tools, newest turn) whose character estimate
      (ceil(chars / 3) per message plus the message overhead) exceeds the prompt budget is
      refused with context_overflow before any request, on every engine class and with no
      engine running. On an engine with a count route, a floor the count puts over the budget
      is refused before any chat request, and a floor the count fits is sent.
  R2  count engines (the chat profile has a tokenize route). The history sent is the turns the
      character estimate keeps, cut further only as far as the engine's count requires: kept
      turns equal min(character-estimate fit, most turns the count fits), and the sent prompt
      fits by the count. The history share of a conversation (half the window) follows the same
      rule by the count, from the base's share estimate. The share is driven the way the
      product calls it: the server's history step (S-share rows) and the chat screen's stream
      body with its own prune (S-tui rows), which must leave exactly the turns it sends.
      Token-dense Latin (hex, code) is under R2 on a count engine: the count cuts it too, also
      when the share's estimate keeps the whole history (the -whole rows).
  R3  engines with no count route. The sent prompt holds the budget by the real count, and
      keeps at least the turns a pure UTF-8 bytes bound fits.
  R4  unchanged contexts. ASCII rows (en) equal the base: kept turns, sources, refusal
      kind and request counts, on every site and engine class. Dense Latin on an engine
      with no count equals the base too.
  R5  compaction on. The trigger has no engine to ask (the server reads it on the event
      loop), so it is an estimate: non-Latin text fires no later than its real count reaches
      the trigger, and Latin text fires where the base fires.

Oracles that are not the code under test: tiktoken o200k_base and cl100k_base (the larger is
the real count; the stub engine counts with it), the render below (role markers plus content),
literal UTF-8 byte counts, and pins of the base's own output (KEEP rows).
A row is RULE (must hold), KEEP (equal to the base) or OPEN (owner cell: prints, stays green).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
PINS_PATH = Path(os.environ.get("ACC_PINS", HERE / "pins-chat-window.json"))
RECORD = "--record" in sys.argv
ARM = sys.argv[sys.argv.index("--arm") + 1] if "--arm" in sys.argv else ""
os.environ.setdefault("LILBEE_DATA", tempfile.mkdtemp(prefix="acc2080b-"))
sys.path.insert(0, os.getcwd())

import httpx  # noqa: E402
import tiktoken  # noqa: E402

_O200K = tiktoken.get_encoding("o200k_base")
_CL100K = tiktoken.get_encoding("cl100k_base")
CTX = 4096
ROWS: list[dict[str, Any]] = []
PINS: dict[str, Any] = {} if RECORD or not PINS_PATH.exists() else json.loads(PINS_PATH.read_text(encoding="utf-8"))
NEW_PINS: dict[str, Any] = {}
SCRIPTS = ("en", "de", "ja", "zh", "ru")
LATIN = ("en",)
DENSE = ("hex", "code")
HEX_DIGITS = "0123456789abcdef"
CODE_PIECES = ["if(x[i]!=y){", "}else{", "a+=b*c;", "fn(&mut v);", "x->y.z()", "0x1f,0x2e,"]
QUESTION = "What did we decide?"
JOINER = {"ja": "", "zh": ""}
DOMAINS: dict[str, dict[str, list[str]]] = {
    "kitchen": {
        "en": ["Whisk the eggs with a pinch of salt before the butter melts in the pan.",
               "Let the dough rest for an hour so the bread rises evenly in the oven.",
               "Simmer the tomato sauce slowly and stir it every few minutes."],
        "de": ["Verquirle die Eier mit einer Prise Salz, bevor die Butter in der Pfanne schmilzt.",
               "Lass den Teig eine Stunde ruhen, damit das Brot im Ofen gleichmäßig aufgeht.",
               "Lass die Tomatensoße langsam köcheln und rühre sie alle paar Minuten um."],
        "ja": ["バターがフライパンで溶ける前に、卵に塩をひとつまみ加えて泡立てます。",
               "パンがオーブンで均一に膨らむように、生地を一時間休ませます。",
               "トマトソースを弱火でゆっくり煮込み、数分ごとにかき混ぜます。"],
        "zh": ["在黄油在锅里融化之前，把鸡蛋和一小撮盐一起打散。",
               "让面团静置一个小时，这样面包在烤箱里会均匀膨胀。",
               "用小火慢慢炖番茄酱，每隔几分钟搅拌一次。"],
        "ru": ["Взбейте яйца со щепоткой соли, пока масло не растопилось на сковороде.",
               "Дайте тесту отдохнуть час, чтобы хлеб равномерно поднялся в духовке.",
               "Тушите томатный соус на медленном огне и помешивайте каждые несколько минут."],
    },
    "orbit": {
        "en": ["The comet crosses the orbit of Mars twice before it returns to the outer system.",
               "A telescope with a wider mirror gathers more light from faint galaxies.",
               "The phase of the moon changes as its angle to the sun shifts each night."],
        "de": ["Der Komet kreuzt die Umlaufbahn des Mars zweimal, bevor er in das äußere System zurückkehrt.",
               "Ein Teleskop mit größerem Spiegel sammelt mehr Licht von schwachen Galaxien.",
               "Die Mondphase ändert sich, weil sich ihr Winkel zur Sonne jede Nacht verschiebt."],
        "ja": ["彗星は外側の領域に戻る前に、火星の軌道を二度横切ります。",
               "鏡の大きい望遠鏡は、暗い銀河からより多くの光を集めます。",
               "月の満ち欠けは、太陽との角度が毎晩変わるにつれて変化します。"],
        "zh": ["彗星在返回外太阳系之前，两次穿过火星的轨道。",
               "镜面更大的望远镜能从暗淡的星系收集更多的光。",
               "月相随着它与太阳的角度每晚变化而改变。"],
        "ru": ["Комета дважды пересекает орбиту Марса, прежде чем вернуться во внешнюю систему.",
               "Телескоп с большим зеркалом собирает больше света от тусклых галактик.",
               "Фаза Луны меняется по мере того, как каждую ночь смещается её угол к Солнцу."],
    },
}
SYSTEM = "Answer the question from the conversation."
TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "Look a term up.",
          "parameters": {"type": "object", "properties": {"term": {"type": "string"}}, "required": ["term"]}}}]
STREAM_BODY = 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'


def real(text: str) -> int:
    """The real count: the larger of the o200k and cl100k counts."""
    return max(len(_O200K.encode(text, disallowed_special=())), len(_CL100K.encode(text, disallowed_special=())))


def render(messages: list[dict[str, Any]], tools: Any = None) -> str:
    """The stub engine's chat template: role markers around each content, then the tools."""
    body = "".join(f"<|{m['role']}|>{m.get('content') or ''}<|end|>" for m in messages)
    return body + (json.dumps(tools, ensure_ascii=False) if tools else "")


def real_render(messages: list[dict[str, Any]], tools: Any = None) -> int:
    return real(render(messages, tools))


def utf8_bound(messages: list[dict[str, Any]], tools: Any, overhead: int) -> int:
    """The pure bytes bound: every UTF-8 byte one token, plus the per-message overhead."""
    text = "".join(m.get("content") or "" for m in messages) + (json.dumps(tools, ensure_ascii=False) if tools else "")
    return len(text.encode("utf-8")) + overhead * len(messages)


def row(row_id: str, kind: str, rule: str, domain: str, ok: bool, detail: str) -> None:
    ROWS.append({"id": row_id, "kind": kind, "rule": rule, "ok": ok})
    print(f"ROW {row_id} | {kind} | {rule} | {domain} | {detail} [{'green' if ok else 'RED'}]", flush=True)


def pin(key: str, value: Any) -> Any:
    """The base's value for *key*: recorded in --record mode, else read from the pins."""
    if RECORD:
        NEW_PINS[key] = value
        return value
    return PINS.get(key, value)


def message_text(domain: str, script: str, rng: random.Random) -> str:
    if script == "hex":
        return "".join(rng.choice(HEX_DIGITS) for _ in range(rng.randint(40, 400)))
    if script == "code":
        return " ".join(rng.choice(CODE_PIECES) for _ in range(rng.randint(8, 60)))
    pool = DOMAINS[domain][script]
    return JOINER.get(script, " ").join(rng.choice(pool) for _ in range(rng.randint(2, 4)))


def conversation(domain: str, script: str, turns: int, seed: str) -> list[dict[str, Any]]:
    rng = random.Random(f"{domain}:{script}:{seed}")
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": message_text(domain, script, rng)}
            for i in range(turns)]


def long_text(domain: str, script: str, accept: Callable[[str], bool], stop: Callable[[str], bool]) -> str | None:
    """Sentences of *domain* joined until *accept* holds; None when *stop* holds first."""
    rng = random.Random(f"long:{domain}:{script}")
    text = ""
    while not stop(text):
        text += JOINER.get(script, " ") + rng.choice(DOMAINS[domain][script])
        if accept(text):
            return text
    return None


class Engine:
    """A stub engine behind a real client: counts with the render above, records each request."""

    def __init__(self, adapter: Any) -> None:
        from lilbee.providers.fleet.client import LlamaServerClient
        from lilbee.providers.roles import WorkerRole

        self.paths: list[str] = []
        self.chat_bodies: list[dict[str, Any]] = []
        transport = httpx.MockTransport(self.handle)
        self.client = LlamaServerClient(
            "http://swap", "chat-0", http=httpx.Client(transport=transport, base_url="http://swap"),
            async_transport=transport, chat_ctx=CTX, profile=adapter.request_profile(WorkerRole.CHAT))
        self.client._needs_alternation = False
        # The device check of an engine with a device route is not part of the window.
        self.client.ensure_device = lambda cancel=None: None

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.paths.append(path)
        body = json.loads(request.content) if request.content else {}
        if path.endswith("/apply-template"):
            return httpx.Response(200, json={"prompt": render(body.get("messages", []), body.get("tools"))})
        if path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [0] * real(body.get("content", ""))})
        if path.endswith("chat/completions"):
            self.chat_bodies.append(body)
            if body.get("stream"):
                return httpx.Response(200, text=STREAM_BODY)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
        return httpx.Response(404)

    def counts(self) -> tuple[int, int]:
        chat = sum(1 for p in self.paths if p.endswith("chat/completions"))
        return len(self.paths) - chat, chat


def engines() -> list[tuple[str, Any, str]]:
    from lilbee.providers.fleet.engines import ik_llama, lemonade, llama, mistral, mlx, openvino, ovms
    from lilbee.providers.roles import WorkerRole

    adapters = [("llama", llama.LLAMA), ("ik_llama", ik_llama.IK_LLAMA), ("openvino", openvino.OPENVINO),
                ("mlx", mlx.MLX), ("lemonade", lemonade.LEMONADE), ("mistral", mistral.MISTRAL), ("ovms", ovms.OVMS)]
    return [(name, a, "count" if a.request_profile(WorkerRole.CHAT).tokenize_path else "nocount") for name, a in adapters]


def provider_for(engine: Engine | None) -> Any:
    from lilbee.core.config import cfg
    from lilbee.providers.roles import WorkerRole
    from tests.test_fleet_provider import _provider_with_clients

    cfg.chat_model = "org/repo"
    provider = _provider_with_clients({WorkerRole.CHAT: [engine.client]} if engine else {})
    provider._chat_ctx = CTX
    if ARM:
        install_arm(provider)
    return provider


def budget() -> int:
    from lilbee.providers.base import prompt_token_budget

    return prompt_token_budget(CTX)


def overhead() -> int:
    from lilbee.providers.base import CHAT_MESSAGE_OVERHEAD_TOKENS

    return CHAT_MESSAGE_OVERHEAD_TOKENS


def char_estimate(messages: list[dict[str, Any]], tools: Any) -> int:
    """The base's character estimate: ceil(chars / 3) per message plus overhead, tools as JSON."""
    total = sum(math.ceil(len(m.get("content") or "") / 3) + overhead() for m in messages)
    return total + (math.ceil(len(json.dumps(tools)) / 3) if tools else 0)


def sent_history(engine: Engine, system_count: int) -> tuple[int, list[dict[str, Any]]]:
    body = engine.chat_bodies[-1]
    messages = body["messages"]
    return len(messages) - system_count - 1, messages


def max_fit_by_count(system: list[dict[str, Any]], convo: list[dict[str, Any]], tools: Any) -> int:
    """Most conversation messages (a suffix, the newest always kept) whose rendered count fits."""
    for start in range(len(convo)):
        if real_render([*system, *convo[start:]], tools) <= budget():
            return len(convo) - start
    return 1


def bytes_fit(system: list[dict[str, Any]], convo: list[dict[str, Any]], tools: Any) -> int:
    for start in range(len(convo)):
        if utf8_bound([*system, *convo[start:]], tools, overhead()) <= budget():
            return len(convo) - start
    return 1


def chat_site(site: str, provider: Any, messages: list[dict[str, Any]]) -> None:
    if site == "tools":
        provider.chat_with_tools(messages, tools=TOOLS)
    elif site == "stream":
        for _ in provider.chat(messages, stream=True):
            pass
    else:
        provider.chat(messages)


def history_rows() -> None:
    """Plain, streamed and tool chat: 40 history messages and a question, per class and script."""
    for site in ("plain", "stream", "tools"):
        tools = TOOLS if site == "tools" else None
        for name, adapter, cls in engines():
            for domain in DOMAINS:
                for script in (*SCRIPTS, *DENSE):
                    rid = f"H-{site}-{name}-{domain}-{script}"
                    convo = conversation(domain, script, 61 if script in DENSE else 41, "chat")
                    system = [{"role": "system", "content": SYSTEM}]
                    engine = Engine(adapter)
                    try:
                        chat_site(site, provider_for(engine), [*system, *convo])
                    except Exception as exc:
                        row(rid, "RULE", "R2" if cls == "count" else "R3", domain, False,
                            f"class={cls} raised {type(exc).__name__}: {str(exc)[:100]}")
                        continue
                    kept, sent = sent_history(engine, 1)
                    kept += 1  # the question is the newest conversation message
                    used = real_render(sent, tools)
                    base_kept = pin(rid, kept)
                    detail = f"class={cls} kept={kept}/{len(convo)} base={base_kept} real={used} budget={budget()}"
                    if accented_open(script, cls):
                        row(rid, "OPEN", "OPEN-Q3", domain, True, f"{detail} within={used <= budget()}")
                    elif script in DENSE and cls == "nocount":
                        row(rid, "KEEP", "R4", domain, kept == base_kept, f"{detail} within={used <= budget()}")
                    elif script in LATIN:
                        row(rid, "KEEP", "R4", domain, kept == base_kept and used <= budget(), detail)
                    elif cls == "count":
                        char_fit = len(convo) - newest_fit(system, convo, tools, char_estimate)
                        want = min(char_fit, max_fit_by_count(system, convo, tools))
                        row(rid, "RULE", "R2", domain, kept == want and used <= budget(), f"{detail} want={want}")
                    else:
                        floor = bytes_fit(system, convo, tools)
                        row(rid, "RULE", "R3", domain, used <= budget() and kept >= floor, f"{detail} bytes_fit={floor}")


def accented_open(script: str, cls: str) -> bool:
    """Accented Latin on an engine with no count: base chars or the bound (owner Q3)."""
    return script == "de" and cls == "nocount"


def share_bound(message: dict[str, Any]) -> int:
    """The share's bound: ASCII at the base's 4 characters per token, other characters per UTF-8 byte."""
    text = message["content"]
    other = [c for c in text if ord(c) > 0x7F]
    return max(1, (len(text) - len(other)) // 4 + len("".join(other).encode("utf-8")))


def refusal_cases(domain: str, script: str) -> list[tuple[str, str | None]]:
    """Floors: ASCII far over; over by characters; over by count only; fits by count only."""
    b = budget()
    cases: list[tuple[str, str | None]] = []
    if script == "en":
        cases.append(("ascii", "w " * 60000))
        cases.append(("prose", long_text(domain, script, lambda t: math.ceil(len(t) / 3) > b * 1.05 and real(t) < b * 0.9,
                                         lambda t: real(t) >= b * 0.9)))
        return cases
    cases.append(("chars", long_text(domain, script, lambda t: math.ceil(len(t) / 3) > b + 50, lambda t: False)))
    cases.append(("count", long_text(domain, script, lambda t: real(t) > b * 1.1, lambda t: math.ceil(len(t) / 3) > b * 0.9)))
    cases.append(("fits", long_text(domain, script,
                                     lambda t: len(t.encode("utf-8")) > b * 1.2 and real(t) < b * 0.8,
                                     lambda t: real(t) >= b * 0.8)))
    return cases


def refusal_expected(case: str, cls: str, site: str) -> tuple[str, str]:
    """(outcome, rule): outcome is 'refused-no-request', 'refused-no-chat', 'sent' or 'open'.

    A tool prompt on a count engine is always counted (the template's tool preamble is not in
    the estimate), so its refusal comes after the count and before any chat request.
    """
    if case == "prose":
        return ("open", "OPEN-Q2") if cls == "count" and site == "plain" else ("keep", "R4")
    if case in ("ascii", "chars"):
        return ("refused-no-chat" if cls == "count" and site == "tools" else "refused-no-request"), "R1"
    if case == "count":
        return ("refused-no-chat", "R1") if cls == "count" else ("refused-no-request", "R3")
    return ("sent", "R1") if cls == "count" else ("open", "OPEN-Q1")


def refusal_outcome(engine: Engine | None, provider: Any, text: str, site: str) -> str:
    from lilbee.providers.base import ProviderError

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    try:
        if engine is None:
            provider._fit_chat_context(messages, None, None, "org/repo")
            return "sent"
        chat_site(site, provider, messages)
    except ProviderError as exc:
        if str(exc.kind) != "context_overflow":
            return f"error-{exc.kind}"
        if engine is None:
            return "refused-no-request"
        other, chat = engine.counts()
        return "refused-no-request" if other + chat == 0 else ("refused-no-chat" if chat == 0 else "refused-after-chat")
    except Exception as exc:  # a TypeError or a missing route is an outcome, not a crash
        return f"raised-{type(exc).__name__}"
    return "sent"


def refusal_rows() -> None:
    targets = [(n, a, c) for n, a, c in engines()] + [("missing", None, "count")]
    for site in ("plain", "tools"):
        for name, adapter, cls in targets:
            if adapter is None and site == "tools":
                continue
            for domain in DOMAINS:
                for script in ("en", "ja", "zh", "ru"):
                    for case, text in refusal_cases(domain, script):
                        rid = f"F-{site}-{name}-{domain}-{script}-{case}"
                        if text is None:
                            row(rid, "ERR", "driver", domain, False, "no text meets the case's preconditions")
                            continue
                        if adapter is None and case in ("count", "fits", "prose"):
                            continue
                        engine = Engine(adapter) if adapter is not None else None
                        got = refusal_outcome(engine, provider_for(engine), text, site)
                        want, rule = refusal_expected(case, cls, site)
                        base = pin(rid, got)
                        detail = (f"class={cls} got={got} want={want} base={base} chars/3={math.ceil(len(text) / 3)} "
                                  f"bytes={len(text.encode('utf-8'))} real={real(text)} budget={budget()}")
                        if want == "open":
                            row(rid, "OPEN", rule, domain, True, detail)
                        elif want == "keep":
                            row(rid, "KEEP", rule, domain, got == base, detail)
                        else:
                            row(rid, "RULE", rule, domain, got == want, detail)


def server_share(history: list[dict[str, Any]], provider: Any) -> tuple[list[dict[str, Any]], int]:
    """The history the server carries into a prompt: its own history step, compaction off."""
    from lilbee.server.handlers import rag

    services = SimpleNamespace(provider=provider, searcher=MagicMock())
    with patch.object(rag, "get_services", return_value=services):
        kept, _ = rag._manage_history(list(history), "")
    return list(kept), len(kept)


def screen_share(history: list[dict[str, Any]], provider: Any) -> tuple[list[dict[str, Any]], int]:
    """The history the chat screen sends, and the turns its prune leaves: the real stream body."""
    from lilbee.cli.tui.screens import chat
    from tests.test_chat_embedder_adopt import TestStreamResponseDispatch

    screen = TestStreamResponseDispatch()._screen()
    screen._conversation_generation = 0
    screen._on_history_trimmed = MagicMock()
    screen._history = [*history, {"role": "user", "content": QUESTION}]
    searcher = MagicMock()
    searcher.ask_stream.side_effect = RuntimeError("the row ends at the ask")
    services = SimpleNamespace(provider=provider, searcher=searcher)
    with (
        patch.object(chat, "get_services", return_value=services),
        patch.object(chat, "call_from_thread", side_effect=lambda _node, fn, *a, **k: fn(*a, **k)),
    ):
        screen._do_stream_response(chat._Turn(QUESTION, MagicMock(), 0, None, "both"), None)
    if not searcher.ask_stream.called:
        raise RuntimeError("the chat screen never reached the ask")
    return list(searcher.ask_stream.call_args.kwargs["history"]), len(screen._history) - 1


SHARE_SITES: dict[str, Callable[[list[dict[str, Any]], Any], tuple[list[dict[str, Any]], int]]] = {
    "share": server_share,
    "tui": screen_share,
}


def share_rows() -> None:
    """The history share (half the window) as the server and the chat screen carry it."""
    from lilbee.core.config import cfg
    from lilbee.retrieval.query.compaction import history_budget

    before = (cfg.chat_n_ctx_target, cfg.chat_compaction)
    cfg.chat_n_ctx_target = CTX
    cfg.chat_compaction = False
    try:
        _share_rows(history_budget(CTX))
    finally:
        cfg.chat_n_ctx_target, cfg.chat_compaction = before


def whole_history(domain: str, script: str, share: int) -> list[dict[str, Any]]:
    """The most pairs whose estimate (ceil(chars / 4) each, the base's share estimate) fits *share*."""
    history = conversation(domain, script, 40, "whole")
    end = 2
    while end + 2 <= len(history) and sum(math.ceil(len(m["content"]) / 4) for m in history[:end + 2]) <= share:
        end += 2
    return history[:end]


def share_histories(domain: str, share: int) -> list[tuple[str, str, list[dict[str, Any]]]]:
    """(script, row suffix, history): 40 turns per script, plus a dense history the estimate keeps whole."""
    cases = [(script, "", conversation(domain, script, 40, "share")) for script in (*SCRIPTS, *DENSE)]
    return cases + [(script, "-whole", whole_history(domain, script, share)) for script in DENSE]


def _share_rows(share: int) -> None:
    for site, drive in SHARE_SITES.items():
        for name, adapter, cls in engines():
            if name not in ("llama", "mlx"):
                continue
            for domain in DOMAINS:
                for script, variant, history in share_histories(domain, share):
                    rid = f"S-{site}-{name}-{domain}-{script}{variant}"
                    engine = Engine(adapter)
                    provider = provider_for(engine)
                    try:
                        if ARM:
                            kept_messages = ARM_SHARE(history, share, provider)
                            left = len(kept_messages)
                        else:
                            kept_messages, left = drive(history, provider)
                    except Exception as exc:
                        row(rid, "RULE", "R2" if cls == "count" else "R3", domain, False,
                            f"class={cls} raised {type(exc).__name__}: {str(exc)[:100]}")
                        continue
                    kept = len(kept_messages)
                    used = min(measure(kept_messages) for measure in SHARE_MEASURES) if kept_messages else 0
                    base_kept = pin(rid, kept)
                    requests, _ = engine.counts()
                    detail = (f"class={cls} kept={kept}/{len(history)} left={left} base={base_kept} real={used} "
                              f"share={share} count_requests={requests}")
                    pruned_to_sent = left == kept
                    if accented_open(script, cls):
                        row(rid, "OPEN", "OPEN-Q3", domain, True, f"{detail} within={used <= share}")
                    elif script in LATIN or (script in DENSE and cls == "nocount"):
                        row(rid, "KEEP", "R4", domain, kept == base_kept and pruned_to_sent, detail)
                    elif cls == "count":
                        low, high = pairs_fit_band(history, share)
                        low, high = min(base_kept, low), min(base_kept, high)
                        over = min(measure(history) for measure in SHARE_MEASURES) > share
                        row(rid, "RULE", "R2", domain,
                            low <= kept <= high and used <= share and pruned_to_sent and (over or not variant),
                            f"{detail} want={low}..{high} whole_over_share={over}")
                    else:
                        row(rid, "RULE", "R3", domain, used <= share and pruned_to_sent, detail)


def _summed(messages: list[dict[str, Any]]) -> int:
    return sum(real(m["content"]) for m in messages)


def _joined_by_line(messages: list[dict[str, Any]]) -> int:
    return real("\n".join(m["content"] for m in messages))


def _joined(messages: list[dict[str, Any]]) -> int:
    return real("".join(m["content"] for m in messages))


SHARE_MEASURES: tuple[Callable[[list[dict[str, Any]]], int], ...] = (_summed, _joined_by_line, _joined)
"""The real count of a kept history, however its turns are put together for the count."""


def pairs_fit(history: list[dict[str, Any]], share: int, measure: Callable[[list[dict[str, Any]]], int] = _summed,
              tail: list[dict[str, Any]] | None = None) -> int:
    """Messages kept when oldest pairs drop until the real count fits (the newest pair stays)."""
    start = 0
    while start < len(history) - 2 and measure([*history[start:], *(tail or [])]) > share:
        start += 2
    return len(history) - start


def pairs_fit_band(history: list[dict[str, Any]], share: int) -> tuple[int, int]:
    """The fewest and the most messages a real count keeps: each joining, with and without the question."""
    question = [{"role": "user", "content": QUESTION}]
    fits = [pairs_fit(history, share, measure, tail) for measure in SHARE_MEASURES for tail in (None, question)]
    return min(fits), max(fits)


def due_rows() -> None:
    """Compaction on: the history length at which the trigger first fires, per script."""
    from lilbee.retrieval.query.compaction import COMPACT_TRIGGER_FRACTION, compaction_due, history_budget

    share = history_budget(CTX)
    trigger = share * COMPACT_TRIGGER_FRACTION
    for domain in DOMAINS:
        for script in (*SCRIPTS, *DENSE):
            rid = f"C-due-{domain}-{script}"
            history = conversation(domain, script, 400, "due")
            lengths = range(2, len(history) + 1, 2)
            fired = next((n for n in lengths if compaction_due(history[:n], "", max_tokens=share)), 0)
            real_over = next((n for n in lengths if _summed(history[:n]) > trigger), 0)
            base_fired = pin(rid, fired)
            fill = _summed(history[:fired]) / trigger if fired else 0.0
            detail = (f"fired_at={fired} base={base_fired} real_over_at={real_over} "
                      f"real_fill_at_fire={fill:.2f} trigger={trigger:.0f}")
            if not fired or not real_over:
                row(rid, "ERR", "driver", domain, False, f"{detail}: the history never reached the trigger")
            elif script in ("en", "de", *DENSE):
                row(rid, "KEEP", "R5", domain, fired == base_fired, detail)
            else:
                row(rid, "RULE", "R5", domain, fired <= real_over, detail)


def rag_rows() -> None:
    """A RAG turn with six history messages: the searcher fits, the provider window sends."""
    from lilbee.core.config import Config
    from lilbee.data.store.types import SearchChunk
    from lilbee.retrieval.query.searcher import Searcher

    for name, adapter, cls in engines():
        if name not in ("llama", "openvino", "mlx", "ovms"):
            continue
        for domain in DOMAINS:
            for script in SCRIPTS:
                rid = f"R-rag-{name}-{domain}-{script}"
                engine = Engine(adapter)
                provider = provider_for(engine)
                config = Config().model_copy(update={"num_ctx": CTX, "neighbor_expansion": 0, "expansion_guardrails": False})
                embedder = MagicMock()
                embedder.embed_query_batch.side_effect = lambda texts: [[0.0] for _ in texts]
                searcher = Searcher(config, provider, MagicMock(), embedder, MagicMock(), MagicMock())
                rng = random.Random(f"rag:{domain}:{script}")
                chunks = [SearchChunk(source=f"{domain}.md", content_type="text", page_start=1, page_end=1,
                                      line_start=1, line_end=1, chunk=" ".join(message_text(domain, script, rng) for _ in range(6)),
                                      chunk_index=i, vector=[0.0], score=0.9) for i in range(24)]
                history = conversation(domain, script, 6, "rag")
                try:
                    assembly = searcher._fit_measured(chunks, SYSTEM, "What was described?", history, 1.0)
                    provider.chat(assembly.messages)
                except Exception as exc:
                    row(rid, "RULE", "R2" if cls == "count" else "R3", domain, False, f"raised {type(exc).__name__}: {str(exc)[:100]}")
                    continue
                kept, sent = sent_history(engine, 1)
                used = real_render(sent)
                sources = len(assembly.fitted)
                base_kept, base_sources = pin(rid, [kept, sources])
                detail = (f"class={cls} history={kept}/6 sources={sources} base={base_kept}/{base_sources} "
                          f"real={used} budget={budget()}")
                if accented_open(script, cls):
                    row(rid, "OPEN", "OPEN-Q3", domain, True, f"{detail} within={used <= budget()}")
                elif script in LATIN:
                    row(rid, "KEEP", "R4", domain, [kept, sources] == [base_kept, base_sources], detail)
                elif cls == "count":
                    fitted = assembly.messages
                    want = min(6, max_fit_by_count(fitted[:1], fitted[1:], None) - 1)
                    row(rid, "RULE", "R2", domain, kept == want and used <= budget(), f"{detail} want={want}")
                else:
                    row(rid, "RULE", "R3", domain, used <= budget(), detail)


def install_arm(provider: Any) -> None:
    """Replace the provider's window with the rule's reference, or with one broken variant of it."""
    provider._fit_chat_context = lambda messages, tools, options, model, tool_choice=None: ref_fit(
        provider, messages, tools, options, tool_choice)


def bound_estimate(messages: list[dict[str, Any]], tools: Any) -> int:
    """UTF-8 bytes of non-ASCII characters plus ceil(ASCII / 3), per message plus overhead."""
    def one(text: str) -> int:
        other = [c for c in text if ord(c) > 0x7F]
        return len("".join(other).encode("utf-8")) + math.ceil((len(text) - len(other)) / 3)
    total = sum(one(m.get("content") or "") + overhead() for m in messages)
    return total + (one(json.dumps(tools, ensure_ascii=False)) if tools else 0)


def newest_fit(system: list[dict[str, Any]], convo: list[dict[str, Any]], tools: Any,
               cost: Callable[[list[dict[str, Any]], Any], int]) -> int:
    start = len(convo) - 1
    while start > 0 and cost([*system, *convo[start - 1:]], tools) <= budget():
        start -= 1
    return start


def ref_fit(provider: Any, messages: list[dict[str, Any]], tools: Any, options: Any, tool_choice: Any) -> list[dict[str, Any]]:
    from lilbee.providers.base import ProviderError, ProviderErrorKind
    from lilbee.providers.roles import WorkerRole

    def overflow() -> ProviderError:
        return ProviderError("over the window", kind=ProviderErrorKind.CONTEXT_OVERFLOW)

    system = [m for m in messages if m["role"] == "system"]
    convo = [m for m in messages if m["role"] != "system"]
    clients = provider._clients.get(WorkerRole.CHAT) or []
    has_count = not clients or clients[0]._profile.tokenize_path is not None
    floor = [*system, convo[-1]]
    counted_always = bool(tools) and has_count
    if ARM != "count-first" and not counted_always and char_estimate(floor, tools) > budget():
        raise overflow()
    if ARM == "refuse-by-bound" and bound_estimate(floor, tools) > budget():
        raise overflow()
    if not has_count or ARM == "no-count-chars":
        cost = char_estimate if ARM == "no-count-chars" else bound_estimate
        if cost(floor, tools) > budget():
            raise overflow()
        return [*system, *convo[newest_fit(system, convo, tools, cost):]]
    if bound_estimate(messages, tools) <= budget() and ARM != "count-first" and not counted_always:
        return messages
    first = bound_estimate if ARM == "bound-evicts" else char_estimate
    start = 0 if ARM == "latin-grows" else newest_fit(system, convo, tools, first)
    while True:
        kept = [*system, *convo[start:]]
        if provider._render_count(kept, tools, tool_choice, options) <= budget():
            return kept
        if start == len(convo) - 1:
            raise overflow()
        start += 1


def ref_share(history: list[dict[str, Any]], share: int, provider: Any) -> list[dict[str, Any]]:
    from lilbee.providers.roles import WorkerRole
    from lilbee.retrieval.query.history_window import windowed_history

    clients = provider._clients.get(WorkerRole.CHAT) or []
    has_count = bool(clients) and clients[0]._profile.tokenize_path is not None
    if not has_count:
        return windowed_history(history, max_tokens=share, estimator=share_bound)
    first = 0 if ARM == "latin-grows" else None
    kept = history if first == 0 else windowed_history(history, max_tokens=share, estimator=lambda m: max(1, len(m["content"]) // 4))
    if ARM == "bound-evicts":
        kept = windowed_history(history, max_tokens=share, estimator=share_bound)
    return windowed_history(kept, max_tokens=share, estimator=lambda m: provider.count_chat_text_tokens(m["content"]) or 1)


ARM_SHARE = ref_share
ARMS: dict[str, tuple[str, list[str]]] = {
    "ref": ("all", []),
    "count-first": ("R1", ["F-plain-llama-kitchen-en-ascii", "F-plain-missing-kitchen-en-ascii"]),
    "refuse-by-bound": ("R1", ["F-plain-llama-kitchen-ja-fits", "F-tools-openvino-orbit-zh-fits"]),
    "bound-evicts": ("R2", ["H-plain-llama-kitchen-ja", "H-tools-llama-orbit-zh", "S-share-llama-kitchen-ja",
                            "S-tui-llama-kitchen-ja"]),
    "no-count-chars": ("R3", ["H-plain-mlx-kitchen-ja", "H-stream-ovms-orbit-zh"]),
    "latin-grows": ("R4", ["H-plain-llama-kitchen-en", "S-share-llama-orbit-en"]),
}


def main() -> int:
    if "--list-arms" in sys.argv:
        print("\n".join(ARMS))
        return 0
    import lilbee

    print(f"LILBEE {lilbee.__file__} arm={ARM or 'none'} budget={budget()}", flush=True)
    print("CLASSES " + " ".join(f"{n}={c}" for n, _, c in engines()), flush=True)
    for step in (refusal_rows, history_rows, share_rows, due_rows, rag_rows):
        try:
            step()
        except Exception as exc:  # a failing step is a row, never a silent skip
            row(f"ERR-{step.__name__}", "ERR", "driver", "driver", False, f"{type(exc).__name__}: {exc}")
    if RECORD:
        PINS_PATH.write_text(json.dumps(NEW_PINS, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"PINS wrote {len(NEW_PINS)} to {PINS_PATH}")
    red = [r for r in ROWS if not r["ok"]]
    domains = {r for r in DOMAINS}
    print(f"SUMMARY arm={ARM or 'none'} rows={len(ROWS)} red={len(red)} err={sum(1 for r in red if r['kind'] == 'ERR')} "
          f"red_keep={sum(1 for r in red if r['kind'] == 'KEEP')} open={sum(1 for r in ROWS if r['kind'] == 'OPEN')} "
          f"domains={','.join(sorted(domains))}")
    for rule in ("R1", "R2", "R3", "R4", "R5", "driver"):
        ids = [r["id"] for r in red if r["rule"] == rule]
        print(f"RED-{rule} {len(ids)} {' '.join(ids)[:900]}")
    if ARM in ARMS:
        rule, expect = ARMS[ARM]
        got = {r["id"] for r in red}
        if ARM == "ref":
            print(f"ARM-VERDICT ref {'ALL-GREEN' if not red else 'RED ' + str(len(red))}")
        else:
            missing = [e for e in expect if e not in got]
            print(f"ARM-VERDICT {ARM} rule={rule} expected_red={expect} {'RED-AS-EXPECTED' if not missing else 'SURVIVES missing=' + str(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
