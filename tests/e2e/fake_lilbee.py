"""A stand-in for the lilbee executable: the commands and screens that the engine-cell steps use.

The sidecar file named by FAKE_LILBEE_SIDECAR holds the cards, models, keywords and picker rows.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

FIELDS = {
    "chat": "chat_model",
    "embed": "embedding_model",
    "rerank": "reranker_model",
    "vision": "vision_model",
}
DEFAULT_ENGINE = "llama.cpp"
TOKEN = "fake-token"
ANSWER = "The keeper logged 4182 ships."
DOWN = "\x1b[B"
F6 = "\x1b[17~"
READY = "Ask…   /  commands   ?  keys   F2  all commands"
INTERRUPT = "\x03"


def sidecar() -> dict[str, Any]:
    """The facts the fake needs about the scenario it stands in for."""
    return json.loads(Path(os.environ["FAKE_LILBEE_SIDECAR"]).read_text(encoding="utf-8"))


def data_root() -> Path:
    """The data folder named by LILBEE_DATA."""
    return Path(os.environ["LILBEE_DATA"])


def read_state() -> dict[str, Any]:
    """What the screens of this fake saved in the data folder."""
    path = data_root() / "fake-state.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_state(state: dict[str, Any]) -> None:
    """Save the picks of the screens, as the product saves them in its config."""
    (data_root() / "fake-state.json").write_text(json.dumps(state), encoding="utf-8")


def roles() -> dict[str, dict[str, str]]:
    """The model and engine of each role, from state, then environment, then config.toml."""
    config_file = data_root() / "config.toml"
    config = tomllib.loads(config_file.read_text(encoding="utf-8")) if config_file.is_file() else {}
    state = read_state()
    choices = {**config.get("engine_choices", {}), **state.get("engines", {})}
    found: dict[str, dict[str, str]] = {}
    for role, field in FIELDS.items():
        model = state.get(field) or os.environ.get(f"LILBEE_{field.upper()}") or config.get(field)
        if not model:
            continue
        engine = DEFAULT_ENGINE if sidecar().get("ignore_choices") else choices.get(model)
        found[role] = {"model": model, "engine": engine or DEFAULT_ENGINE}
    return found


def synced_sources(query: str) -> list[dict[str, str]]:
    """The synced corpus files whose keywords the query names."""
    words = query.lower()
    keywords: dict[str, list[str]] = sidecar()["keywords"]
    synced = read_state().get("synced", [])
    return [
        {"source": name}
        for name, hits in keywords.items()
        if name in synced and any(word in words for word in hits)
    ]


def print_json(document: dict[str, Any]) -> None:
    """Print one JSON document, as `lilbee --json` does."""
    print(json.dumps(document))


def install_engine(name: str) -> int:
    """Install an engine, or refuse it the way the product refuses one with no pack."""
    if name in sidecar().get("no_pack", []):
        text = f"No pack of {name} is published yet. llama.cpp stays in use."
        print_json({"command": "engine install", "error": text, "code": "engine_install_refused"})
        return 1
    print_json({"command": "engine install", "installed": name})
    return 0


def cmd_engine_roles(words: list[str]) -> int:
    """Print the model and engine of each role."""
    rows = [{"role": r, **v, "format": "gguf", "notice": ""} for r, v in roles().items()]
    print_json({"command": "engine roles", "roles": rows})
    return 0


def cmd_engine_use(words: list[str]) -> int:
    """Save the engine of a model, as the product saves it in its config."""
    role, model, engine = words[2:5]
    state = read_state()
    write_state({**state, "engines": {**state.get("engines", {}), model: engine}})
    print_json({"command": "engine use", "role": role, "model": model, "engine": engine})
    return 0


def cmd_placement_show(words: list[str]) -> int:
    """Print the cards of the host."""
    print_json({"gpus": sidecar()["gpus"], "roles": []})
    return 0


def cmd_model_pull(words: list[str]) -> int:
    """Record a pulled model."""
    write_state({**read_state(), "pulled": [*read_state().get("pulled", []), words[2]]})
    print_json({"event": "done", "ref": words[2]})
    return 0


def cmd_sync(words: list[str]) -> int:
    """Record the files of the documents folder as synced."""
    documents = data_root() / "documents"
    names = sorted(p.name for p in documents.glob("*")) if documents.is_dir() else []
    write_state({**read_state(), "synced": names})
    print_json({"command": "sync", "added": names})
    return 0


def cmd_search(words: list[str]) -> int:
    """Print the synced files whose keywords the query names."""
    print_json({"command": "search", "query": words[1], "results": synced_sources(words[1])})
    return 0


def cmd_ask(words: list[str]) -> int:
    """Print the fixed answer and the sources of the question."""
    found = synced_sources(words[1])
    print_json({"command": "ask", "answer": ANSWER, "sources": found, "cited_sources": []})
    return 0


def cmd_version(words: list[str]) -> int:
    """Print the version."""
    print_json({"command": "version", "version": "0.0.0"})
    return 0


COMMANDS = {
    ("engine", "roles"): cmd_engine_roles,
    ("engine", "install"): lambda words: install_engine(words[2]),
    ("engine", "use"): cmd_engine_use,
    ("placement", "show"): cmd_placement_show,
    ("model", "pull"): cmd_model_pull,
    ("sync",): cmd_sync,
    ("search",): cmd_search,
    ("ask",): cmd_ask,
    ("serve",): lambda words: serve(int(words[words.index("--port") + 1])),
    ("version",): cmd_version,
}


def run_command(argv: list[str]) -> int:
    """Answer one CLI command: the longest command name that starts the words."""
    words = [a for a in argv if a != "--json"]
    for size in (2, 1):
        handler = COMMANDS.get(tuple(words[:size]))
        if handler:
            return handler(words)
    print(f"unknown command {words[0]}", file=sys.stderr)
    return 2


class Handler(BaseHTTPRequestHandler):
    """Answers POST /api/ask for a caller that holds the token."""

    def do_POST(self) -> None:
        """Answer the ask route; every other route is a 404."""
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            self.send_response(401)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        question = json.loads(self.rfile.read(length))["question"]
        ok = self.path == "/api/ask"
        found = synced_sources(question)
        body = json.dumps({"answer": ANSWER, "sources": found, "cited_sources": []} if ok else {})
        self.send_response(200 if ok else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the request log off the evidence."""


def serve(port: int) -> int:
    """Write the token file and serve until the process is stopped."""
    folder = data_root() / "data"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "server.json").write_text(json.dumps({"token": TOKEN}), encoding="utf-8")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    return 0


class Screen:
    """A terminal screen with a chat box, a model picker and an engine picker."""

    def __init__(self) -> None:
        self.mode = "chat"
        self.typed = ""
        self.search = ""
        self.downs = 0

    def say(self, text: str) -> None:
        """Print one line on the screen."""
        sys.stdout.write(text + "\r\n")
        sys.stdout.flush()

    def submit(self) -> None:
        """Handle the line typed so far, by the mode the screen is in."""
        line, self.typed = self.typed, ""
        self.say("")
        if self.mode == "bar":
            self.mode = "search"
            self.say("Pick a chat model")
        elif self.mode == "search":
            self.search, self.downs = line.removeprefix("/"), 0
            if len(sidecar()["picker_order"]) < 2:
                self.pick_model()
            else:
                self.mode = "engine"
                self.say("Engine for this model")
        elif self.mode == "engine":
            self.pick_engine()
        else:
            self.say(line)

    def pick_engine(self) -> None:
        """Save the engine row that the Down presses reached, and the model that was searched."""
        engine = sidecar()["picker_order"][self.downs - 1]
        model = self.pick_model()
        state = read_state()
        engines = {**state.get("engines", {}), model: engine}
        write_state({**state, "engines": engines})
        self.say(f"Model {model} uses engine {engine}.")

    def pick_model(self) -> str:
        """Save the model that the search text names as the chat model, and go back to chat."""
        model = next(m for m in sidecar()["models"] if self.search in m)
        write_state({**read_state(), "chat_model": model})
        self.mode = "chat"
        return model

    def feed(self, text: str) -> bool:
        """Handle typed characters; False once the screen should quit."""
        keys = f"({re.escape(DOWN)}|{re.escape(F6)}|[\r\n]|{INTERRUPT})"
        for token in re.split(keys, text):
            if token == INTERRUPT:
                return False
            if token == F6:
                self.mode = "bar"
            elif token == DOWN:
                self.downs += 1
            elif token in {"\r", "\n"}:
                self.submit()
            elif token:
                self.typed += token
                sys.stdout.write(token)
                sys.stdout.flush()
        return True


def run_screen() -> int:
    """Run the screen until ctrl+c; it needs a POSIX terminal."""
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    tty.setraw(fd)
    try:
        screen = Screen()
        screen.say(READY)
        while screen.feed(os.read(fd, 64).decode("utf-8")):
            pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    return 0


def main(argv: list[str]) -> int:
    """Run a command, or the screen when there is none."""
    return run_command(argv) if argv else run_screen()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
