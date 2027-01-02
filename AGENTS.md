# lilbee — Development Guide

## Before You Write Code (read this every time)

This file is long and the operational rules sit far down. These are the misses
that have cost the most review cycles. Apply them BEFORE writing, not after:

1. **Type external objects precisely.** Never `getattr(obj, "field", default)`
   on a field the object's type guarantees. Annotate the parameter with the
   real type and read the attribute directly. `getattr`-with-default is only
   for attributes that genuinely may not exist (dynamic reflection).
2. **Don't inherit the surrounding code's pattern without checking it against
   these rules.** Nearby code may predate a rule. Copying an adjacent
   `getattr` / `isinstance(self.app, ...)` / `: str` shape just propagates the
   smell into your diff.
3. **One-line docstrings by default.** Describe what the code IS, not how it
   got there. No "previously", "now also", "some versions", "kept for".
4. **The smell gate runs in `make lint`.** `scripts/check_style_rules.py` fails
   on any NEW Code-Smell Trigger (see that section) on lines your diff adds vs
   `main`. Run `make lint` before committing; a genuinely dynamic case opts out
   inline with `# style-check: allow-smell` plus a written reason.

The full rules follow; this block is the part that gets skipped under time
pressure, so it leads.

## Project
The whole local AI stack in one executable: a model manager plus a search engine you can talk to. Python 3.11+, pluggable LLM providers (a managed local `llama-server` fleet by default, Ollama/OpenAI through the provider SDK), LanceDB for vectors. Managed with `uv`. Task tracking with `beads` (`bd`).

**Framing:** Lead with "the whole local AI stack in one executable". Two pillars, always both: it runs and manages the models (its own model manager, no Ollama or LM Studio needed, works with both), and it is a search engine you can talk to (cited answers). "RAG" and "local-first" are properties, not the identity. lilbee is both a standalone multipurpose tool AND an AI agent backend.

## Task Tracking (beads)
```bash
bd ready                      # See what's ready to work on
bd update <id> -s in_progress # Claim a task
bd close <id>                 # Mark done
bd list                       # All issues
```
Every code change MUST be tracked as a beads task. Create tasks before starting work, close them when done.

## Commands
```bash
uv sync --extra providers     # Install dependencies; make check needs the providers extra
make check                    # Run all checks: lint, license-check, format, typecheck, test, test-presets (same as CI)
make test                     # Tests with coverage
make test-presets             # Preset fixture replay
make test-e2e-recorded        # End-to-end scenarios against recorded Hub answers (needs tmux)
make lint                     # Ruff linting
make license-check            # Fail on a GPL or AGPL package in uv.lock (needs the network and Python 3.12)
make typecheck                # Mypy
make format                   # Auto-format code
uv run lilbee init            # Create .lilbee/ in current dir (per-project DB)
uv run lilbee sync            # Sync documents to vector DB
uv run lilbee ask "question"
uv run lilbee chat
uv run lilbee status
uv run lilbee rebuild
```

## Architecture
- `src/lilbee/` — All source code
- Per-project DB: `lilbee init` creates `.lilbee/` in cwd (like `.git/`)
- Data location precedence: `--data-dir`/`LILBEE_DATA` > `.lilbee/` (walk up from cwd) > global platform default
  - macOS: `~/Library/Application Support/lilbee/`
  - Linux: `~/.local/share/lilbee/`
  - Windows: `%LOCALAPPDATA%/lilbee/`
- All settings except `linked_roots` configurable via `LILBEE_*` env vars or CLI flags
- Auto-sync: documents/ is source of truth, data/ is rebuilt from it

## Configuration
All settings except `linked_roots` override via environment variables:
- `LILBEE_DATA` — data directory path
- `LILBEE_CHAT_MODEL` — LLM used for chat generation (default: none; onboarding or `lilbee model pull` sets one)
- `LILBEE_EMBEDDING_MODEL` — model used to embed document chunks (default: none; set the same way)
- `LILBEE_EMBEDDING_DIM` — embedding dimensions (default: `768`)
- `LILBEE_CHUNK_SIZE` — tokens per chunk (default: `512`)
- `LILBEE_CHUNK_OVERLAP` — overlap tokens (default: `100`)
- `LILBEE_TOP_K` — retrieval result count (default: `12`)
- `LILBEE_ANN_INDEX_THRESHOLD` — chunk count at/above which sync builds an approximate (ANN) vector index for fast search at scale (default: `50000`, `0` = always exact flat search)
- `LILBEE_MAX_DISTANCE` — cosine distance threshold, 0-1 (default: `0.75`). Higher = more results, lower = stricter filtering
- `LILBEE_ADAPTIVE_THRESHOLD` — enable adaptive threshold widening (default: `false`). When true, widens distance threshold if too few results found
- `LILBEE_AUTO_SYNC` — run a sync before `lilbee ask` (default: `true`); set to `false` on large static corpora to skip the pre-answer re-hash
- `LILBEE_VISION_MODEL` — vision OCR model, used instead of Tesseract when set (default: none).
- `LILBEE_OCR`: which scanned pages OCR reads. `auto` reads each page without usable text and keeps the text of every other page (default), `all` reads every page of every file, `off` skips them.
- `LILBEE_RERANKER_MODEL`: cross-encoder model for result reranking (default: none, reranking off).
- For `LILBEE_VISION_MODEL` and `LILBEE_RERANKER_MODEL`, an empty value (in the env var or in `config.toml`) clears the model, and an unset variable leaves `config.toml` in place.
- `LILBEE_RERANKER_TYPE` — reranker serving mode: `auto` (default), `cross_encoder`, or `llm`.
- `LILBEE_RERANKER_PROMPT` — relevance prompt for LLM rerankers (blank uses the built-in template).
- `LILBEE_OCR_TIMEOUT` — per-page vision OCR timeout in seconds (default: `300`, `0` = no limit)
- `LILBEE_SSE_HEARTBEAT_INTERVAL` — seconds between SSE heartbeat events when the producer queue is idle (default: `30`). Set to `0` to disable.
- `LILBEE_LLM_PROVIDER` — provider: `auto` (default; runs models locally on the managed `llama-server` fleet) or `remote` (external OpenAI-compatible endpoint; requires `pip install lilbee[providers]`).
- `LILBEE_LLAMA_SERVER_PATH`: path to a `llama-server` binary; when set it always wins, even over the bundled wheel (default: the bundled wheel's binary, else the llama.cpp pack, installed on first use, else PATH when the pack cannot install)
- `LILBEE_RELEASE_CHECK_URL`: URL that lilbee reads once a day to name a newer release and its upgrade command (default: the latest GitHub release of lilbee; empty turns the check off)
- `LILBEE_OLLAMA_BASE_URL` — Ollama server URL (blank uses `http://localhost:11434`)
- `LILBEE_LM_STUDIO_BASE_URL` — LM Studio server URL (blank uses `http://localhost:1234/v1`)
- `LILBEE_DIVERSITY_MAX_PER_SOURCE` — max chunks per source in results (default: `5`)
- `LILBEE_MMR_LAMBDA` — MMR relevance/diversity tradeoff, 0-1 (default: `0.5`)
- `LILBEE_CANDIDATE_MULTIPLIER` — extra candidates for MMR reranking (default: `3`)
- `LILBEE_QUERY_EXPANSION_COUNT` — LLM-generated query variants, 0=disabled (default: `3`)
- `LILBEE_ADAPTIVE_THRESHOLD_STEP` — distance threshold widening step (default: `0.2`). Only used when adaptive_threshold is true.
- `LILBEE_LOG_LEVEL` — logging level: DEBUG, INFO, WARNING, ERROR (default: `WARNING`)
- `LILBEE_NO_SPLASH` — set to any non-empty value to suppress the startup bee animation

CLI also accepts `--model` / `-m` for chat model, `--data-dir` / `-d`, `--ocr` (`auto`, `all` or `off`, on add/sync/rebuild), `--ocr-timeout`, and `--log-level`.

## Code Quality Rules

### Test-Driven Development
- **100% test coverage required** — enforced by `pytest-cov` with `fail_under = 100`
- Write tests BEFORE or alongside implementation, not after
- Every public function MUST have at least one test
- **Every test must assert something meaningful** — no zero-assertion coverage padding
- Mock all external dependencies (LLM providers, filesystem I/O where needed) — tests must run without a live server
- Use `pytest.mark.skipif` only for integration tests that genuinely require live services
- Use `tmp_path` fixtures for filesystem tests — never write to real paths
- Test edge cases and error paths, not just the happy path
- Tests are documentation — name them descriptively (`test_add_nonexistent_fails`, not `test_add_3`)
- **Never run tests in background** — user must see output
- **Kill tests that hang past 2-3 minutes** — investigate the hang, don't wait
- **Integration tests must test real multi-system flows**, not mocked unit test duplicates
- Target only affected test files during development; full suite once at the end

### DRY & Modularity
- **Don't Repeat Yourself** — extract shared logic into helpers when duplicated
- Single Responsibility — each function does one thing well
- Small functions — max ~20 lines, max 2 levels of nesting
- Low cyclomatic complexity — extract helpers when branches exceed 3
- **Use maps for classification/dispatch** — if-chains that map values to categories belong in a dict, not repeated `if`/`elif` blocks
- Compose small functions rather than writing monolithic ones
- If you need to copy-paste code, refactor into a shared function instead

### Code Style
- No LangChain — provider abstraction (no raw SDK calls)
- Type hints on all public functions
- Dataclasses for structured return types (not raw dicts)
- **Named constants for magic numbers AND magic strings** — never use raw string literals when a constant exists. Grep globally for the raw value of any new constant to ensure no duplicates remain.
- **Closed value sets use `StrEnum` / `IntEnum`, not parallel module constants.** Two or more named values for the same field (status, mode, role, kind, event tag) is a sign of an enum. Define `class FooStatus(StrEnum)` so the field type can be `FooStatus` (Pydantic validates, mypy narrows, IDEs autocomplete) and the variants live in one namespace. Examples already in repo: `EventType`, `SseEvent`, `BatchStatus`, `WikiEntityMode`, `ChatMode`, `WireKind`, `ModelTask`, `BackendName`, `WorkerRole`. A bare module-level constant is only correct when the value stands alone (sentinel like `CRAWL_TOTAL_UNKNOWN = -1`) — not when it's one of a small fixed set.
- **String-typed parameters for closed sets are a smell.** A `task: str`, `kind: str`, `role: str`, `event_type: str` parameter signals the type system isn't carrying the constraint. Convert to the corresponding StrEnum at the boundary and let mypy enforce exhaustiveness on every dispatch site. HTTP / IPC boundaries decode the string into the enum (`ModelTask(value)` raises `ValueError` on bad input), production code never sees the bare string.
- **Sealed unions dispatch on a `kind` discriminator, not isinstance.** When you have a small, closed set of dataclasses sharing a common shape, give them a `kind: Literal["foo"]` field and dispatch on `row.kind == "foo"` (or `match row.kind`). The Literal makes mypy enforce exhaustiveness; isinstance chains scattered across many call sites do not.
- **Polymorphic getattr-with-default is a contract leak.** `getattr(row, "field", default)` only makes sense when the field genuinely doesn't exist on some union members. If every member should expose the field, declare it. If not, the dispatch dict is mistyped: tighten the type so the helper only sees members that carry the field, and split per-variant helpers when needed. The `getattr` fallback hides what the type should already say.
- **No positional array indexes** — use named constants or membership checks, not `array[0]`
- Descriptive variable names — `pending_segments` not `current`, `chunk_size` not `n`
- Logging with `logging.getLogger(__name__)` — no bare `except: pass`
- No hardcoded values — all configurable through `config.py` with env var overrides
- Imports: stdlib first, then third-party, then local — no star imports. See **Import Discipline** below for the rules on function-local imports.
- Linting: `ruff check` + `ruff format` (line length 100)
- Type checking: `mypy` with strict settings
- **No em dashes (—)** — use periods or commas instead
- **No divider comments** (`# ------`) for grouping — use modules or classes instead
- **Don't scatter functions between constants.** Within a module (or a topical block in one), keep the module-level constants contiguous and the functions/classes contiguous. A `def` wedged into the middle of a run of `FOO = ...` / `BAR = ...` lines breaks the eye's scan. A helper that formats or validates a small group of constants may follow that group directly (the constants, then their one helper), but don't interleave: `A = ...`, `def f(): ...`, `B = ...`, `def g(): ...`, `C = ...` is wrong; group it as `A = ...`, `B = ...`, `C = ...`, `def f(): ...`, `def g(): ...`. Order by concern (all the "skip" constants, then the skip helpers; all the "doc table" constants, then the doc-table dataclass), not by when each was added.
- **Annotate `isinstance` guards** with a comment explaining why the check is needed (e.g. untyped frontmatter, untyped SDK response). NEVER use `isinstance(self.app, LilbeeApp)` style host-narrowing in production: if a screen / widget needs LilbeeApp-specific access, declare `app: LilbeeApp  # type: ignore[assignment]` at the class scope (mypy narrows; runtime is unchanged). Tests host via `tests/_lilbee_app_test_host.LilbeeAppHost` (a LilbeeApp subclass with `_test_skip_auto_init = True`), never `App[None]` / `class _PlainApp(App)`.
- Use literal unicode chars (`★`) not escapes (`\u2605`); extract to named constants
- **No filterwarnings** without explicit user approval; fix warnings at the source
- **Docstrings describe what the code IS, not how it got there.** Drop iteration-tracking phrasing like "Accepts X so callers don't have to import Y", "Used by Z as the on_complete callback", "Moved here because…", "Replaces the previous getattr fallback". That information is the *change description*, not the function's contract. Default to one-line docstrings; add detail only for non-obvious invariants (Big-O bounds, ordering guarantees, error semantics). The `grep -rnE "so callers don'?t|used by .* as the|replaces the|moved here because|previously" src/` sweep should return zero new hits in a diff.
- **Inline comments state what, not a story. This applies to every language here, including YAML, shell, and Dockerfiles, not just Python.** A comment names a non-obvious invariant or constraint in one line. Cut the narration and justification: not "Best-effort convenience: a rejected swap must never be fatal, log it and keep the ref so the app boots", just "A rejected swap must not be fatal at startup". Not "the task is reclassified so the pick agrees with the validator that runs on the subsequent swap; a wrong-task model would be rejected downstream"; just "tasks are reclassified so the pick matches the role validator". Multi-sentence comment blocks that walk through the reasoning behind the code are the smell. Default to no comment; let names carry the meaning.

### Type-System Hygiene
- **Don't fight the type system with `# type: ignore` for owned attributes.** A `# type: ignore[attr-defined]` on `self.app.task_bar` means mypy can't see `task_bar`. Fix the source: declare `app: LilbeeApp` on the host class, declare `task_bar: TaskBarController` on LilbeeApp's `__init__`, and the ignore goes away. The ignore was the symptom; the missing declaration was the bug.
- **Adapter classes for SDK shape isolation.** When you find yourself reading the same external library response with `getattr(chunk, "field", default)` in three places, wrap the SDK shape once in a small `_LibFooView` adapter at the import boundary. All callers consume the typed adapter, the SDK shape lives in one file, and SDK drift breaks the adapter (a sharp signal) instead of silently degrading every caller.
- **`@overload` for stream / mode-narrowed returns.** A method that returns `str | Iterator[str]` based on a `stream: bool` flag is unhelpful: every caller `cast()`s away the union. Add `@overload` signatures for `Literal[True]` and `Literal[False]`; the body still accepts `bool`. Callers consuming `stream=True` get `Iterator[str]`, `stream=False` get `str`, and the `cast()` calls disappear from the call sites.
- **Module-level registries over `fn._marker = True`.** When a decorator marks functions for later lookup (e.g. read-only route handlers), keep the marker as a module-level `set[Callable]` and provide an `is_marked(fn)` predicate. The `fn._marker = True` pattern requires `# type: ignore[attr-defined]` everywhere it's read and is invisible to grep.
- **Bound-method dispatch dicts beat `getattr(self, name)` reflection.** When mapping command names / event types to handler methods, build a `dict[str, Callable]` in `__init__` from real bound methods (or a class-level registry decorator). `getattr(self, handler_name)(args)` reflection means mypy can't tell which methods exist, and a typo in `handler_name` becomes an `AttributeError` at runtime instead of a type error.
- **Encapsulate module globals on a class.** Three or more module-level mutable variables sharing a concept (`_callback`, `_installed`, `_pending`, `_pending_level`, `_lock`) form an implicit object. Promote to `class _ThingDispatcher: ...` with named methods and a single module-level instance. Tests get a clean snapshot/restore seam; production code stops needing `global` declarations.
- **No test-aware branches in production.** A production code path gated on `if isinstance(self.app, LilbeeApp)`, `if hasattr(self.app, "task_bar")`, or `if not _is_test_env()` is debt: it pollutes the production path with a fallback that exists only because tests mount differently. Fix tests to mount the production type (subclass with the heavy work skipped), and the production branch goes away entirely.

### Layering & Inversion

The package layers go bottom-up. A module may import from its own layer and any layer below; never above. New code must respect this.

| Layer | Packages | What lives here |
|---|---|---|
| 0 (foundation) | `core/` | Config singleton, settings I/O, security helpers. No upward imports. |
| 1 | `catalog/` | Featured catalog, HF ref helpers, downloads, **shared domain types** (`ModelTask`, `ModelSource`). |
| 2 | `modelhub/`, `providers/`, `runtime/`, `data/` | Model registry, lifecycle, providers, ingest pipeline. May import catalog + core. |
| 3 | `retrieval/`, `wiki/`, `crawler/` | Search, RAG, wiki generation, web crawl. May import any lower layer. |
| 4 (surfaces) | `app/`, `cli/`, `server/`, `mcp_server.py` | Use-case orchestration and surfaces. May import anything below. |

Concrete rules:

- **Domain types live in the lowest layer that uses them.** If `ModelTask` is referenced by `catalog/` and `modelhub/`, it belongs in `catalog/`, not `modelhub/`. Moving a type *up* (to a layer that imports it) is wrong; moving *down* (to the layer that owns it) restores one-way flow.
- **Side effects that cross layers go through callbacks, not upward imports.** When a Layer-N module needs to trigger a Layer-N+1 effect (catalog/download wants modelhub to write a manifest; data/ingest wants wiki to re-cluster after a sync), expose a `Callable` parameter (`on_complete=`, `on_indexed=`) and let the higher layer pass the function in. Layer-N stays unaware of Layer-N+1.
- **No re-export shims when moving symbols.** When `ModelTask` moves from `modelhub/models.py` to `catalog/types.py`, every importer updates in the same commit. Do **not** add `from lilbee.catalog.types import ModelTask` back into `modelhub/models.py` to keep old paths working — that defers the cleanup forever and hides the layering fix.
- **`TYPE_CHECKING` is for circular *annotations* only, not runtime workarounds.** A `TYPE_CHECKING` import that exists because runtime would cause a cycle is a sign the layering is wrong: fix the layer assignment instead of papering over with a string-typed annotation.
- **Mock targets follow the symbol.** When a symbol moves between modules, `grep -rn '@patch("lilbee\.<old.path>"' tests/` must return zero in the same commit. Stale `@patch` targets silently no-op and let tests pass without exercising the real code.

### Configuration & State
- **No mutable module-level globals** — all config lives in the `Config` dataclass singleton (`from lilbee.core.config import cfg`)
- Never duplicate state across modules (e.g. no `store_mod.LANCEDB_DIR` mirroring `cfg.lancedb_dir`)
- Prefer dependency injection (pass values as parameters) over reading globals inside functions
- Access config via `cfg.attribute` (late-bound), never `from lilbee.core.config import SOME_CONSTANT` (early-bound copy)
- Code under `lilbee/providers` reads config through `active_config()`, so a library instance's own Config reaches the fleet planner and the routing provider. A write still goes through `cfg`.
- **No `getattr(self, "name", default)` for own attributes.** If `_foo` is part of the class's state, declare it in `__init__` with an explicit type (`self._foo: Foo | None = None`) and access it as `self._foo`. The `getattr`-with-string-default pattern hides the contract, breaks type checking, and turns every typo into a silent fallback. Same rule for `getattr(self, "_flag", False)` style flag checks: declare the flag in `__init__`. The pattern is allowed only when reflecting over genuinely dynamic attributes the class doesn't own (e.g. iterating dataclass fields).

### Import Discipline

Default: **every import lives at module top**, ordered stdlib, third-party, local. Function-local imports are the exception and must be justified by one of the three cases below. "Feels like it might be heavy" is not a justification.

**Permitted reasons for a function-local import:**

1. **Circular import.** Module A's top-level already imports module B, and module B needs a symbol from A. Put A's import of B inside the one function in B that needs it, with a comment `# circular: B -> A via <symbol>`.
2. **Heavy third-party lib.** Module-top import takes **>50 ms measured by `python -X importtime`** or loads native libraries. Known-heavy libs in this project: the provider SDK (native extension), `lancedb` (arrow + datafusion), `xberg` (OCR stack), `gguf` (numpy), `sentence_transformers`, `spacy`, `crawlberg` (native library), `textual` when imported outside the TUI screen modules. (The local inference engine is the out-of-process `llama-server`, reached over HTTP, so it adds no heavy Python import.) Use importtime before declaring a lib heavy.
3. **CLI startup path.** The import lives inside a Typer command body so `lilbee --help` stays fast. Treat this as a sub-case of (2): the CLI loader stays lean so unused subcommands don't pay for their dependencies.

**Never lazy-import the following:**

- Stdlib modules (`os`, `struct`, `enum`, `io`, `fnmatch`, …) — zero cost.
- Local lilbee modules that don't pull in heavy third-party deps at their own module top (`lilbee.core.config`, `lilbee.app.services`, `lilbee.catalog`, `lilbee.modelhub.models`, `lilbee.modelhub.registry`, …).
- Third-party libs already dragged in transitively by the module's top-level imports — re-importing them later is pure noise.
- Project dependencies added explicitly to `pyproject.toml` that measure under 50 ms (`pydantic`, `tiktoken`, `numpy`, `pillow`, …). `gguf` is not one of them: `import gguf.constants` measures 58 ms because it pulls numpy, so it belongs in the known-heavy list above.
- Libraries the CLI already loads during startup, whatever they measure on their own (`httpx`, at 62 ms). The process pays for them before any command runs, so deferring one saves nothing.

**How to measure before arguing "it's heavy":**

```bash
uv run python -X importtime -c "import <lib>" 2>&1 | tail -1
# the cumulative column in microseconds is the module-top cost; the self
# column beside it counts only the lib's own body, not what it pulls in
```

If the result is under 50 000 µs, it belongs at the module top.

**Optional imports (libs that may not be installed in every deployment):**

The codebase has a small set of `try: import X except ImportError:` patterns for libraries that ship as opt-in extras. The `is_X_available()` style helper is the documented way to gate downstream code on whether the lib loaded.

| Library | Helper | Extra | Used by |
|---|---|---|---|
| provider SDK | `lilbee.providers.availability.provider_sdk_available()` | `lilbee[providers]` | SDK provider, settings TUI |
| `crawlberg`, `ada_url` | `lilbee.crawler.crawler_available()` | `lilbee[crawler]` | Web crawler, saved page names |
| `graspologic_native` | `lilbee.retrieval.concepts.nlp.concepts_available()` | `lilbee[graph]` | Concept-graph clustering |
| `lilbee_engine_llama_cpp` | resolved in `lilbee.providers.fleet.binary.resolve_engine_tool()` | bundled wheel | The local inference engine binaries (llama-server + llama-swap + gguf-parser) |

Any other `try: import X` should be either added to this table or refactored. CLI command bodies that branch on extras dispatch through these `*_available()` helpers, not via `importlib.import_module(name)`.

Other rules:

- **Never use `importlib.reload`** — it's a sign of bad design. If you need different config in tests, mutate the `cfg` singleton.
- **`TYPE_CHECKING` guards** are the right way to avoid circular imports *only* for type annotations. For runtime use, apply the circular-import rule above.

### Test Fixtures
- **Snapshot/restore pattern** for config isolation:
  ```python
  from dataclasses import fields, replace
  from lilbee.core.config import cfg

  @pytest.fixture(autouse=True)
  def isolated_env(tmp_path):
      snapshot = replace(cfg)
      cfg.documents_dir = tmp_path / "documents"
      # ... set test values ...
      yield
      for f in fields(cfg):
          setattr(cfg, f.name, getattr(snapshot, f.name))
  ```
- Never save/restore individual fields manually — snapshot the whole object
- Never touch internal module state (e.g. `store_mod.LANCEDB_DIR`) — only mutate `cfg`

### TUI Rules (Textual)
- **No inline CSS** — screens and modals use `.tcss` files via `CSS_PATH`, not `DEFAULT_CSS` strings. Widgets that don't support `CSS_PATH` may use `DEFAULT_CSS` or load from a file.
- **CSS class/ID sync** — every CSS class or ID in a `.tcss` file must have a matching widget in the `.py` file and vice versa
- **TUI tests use `pilot.press()`** — not `action_*()` method calls. `Button.press()` is acceptable since it's a public widget API, not an action bypass.
- **All user-facing text in `messages.py`** — inline strings in screens and widgets are forbidden
- **Confirmation modals reuse `ConfirmDialog`; never roll a new yes/no screen with `textual.widgets.Button`.** The TUI's two-way pickers (`ConfirmDialog`, `ChatModeToggle`, the catalog grid/list toggle) are all built from focusable `Static` pills with `Binding("enter"/"space", "select")`. They share the project's pill aesthetic and stay readable inside narrow modal panes. The Textual `Button` widget brings chunky framework chrome that fights the rest of the surface and collapses cards / modal headers. If you need a yes/no modal, compose `ConfirmDialog(title, message)`. If you need a custom pill picker, follow the `Static, can_focus=True` + bindings pattern in `widgets/confirm_dialog.py` / `widgets/model_bar.py::ChatModePill`. A new `from textual.widgets import Button` in a screen module is a code-review red flag.

### Tests Before Deletion
- When removing code, first make existing tests pass with the new implementation, then delete redundant tests
- Never delete tests and implementation in the same step

### YAGNI & Simplicity
- Don't add features, abstractions, or config that isn't needed yet
- Three similar lines are better than a premature abstraction
- Only validate at system boundaries (user input, external APIs) — trust internal code
- No backwards-compatibility shims — if something is unused, delete it

### No Back-Compat Scaffolding

Refactors update consumers, not the other way around. lilbee is a beta with no
external pinned consumers; old import paths and old method names disappear the
moment a refactor lands. Anything below is a code smell and must not appear in
review:

- **Private symbols re-exported at `__init__.py`.** If a private helper (`_foo`)
  lives in `pkg/sub.py`, callers (including tests) import it as
  `from lilbee.pkg.sub import _foo`, not through the package facade. The
  `__init__.py` exposes only the genuine public API — everything else stays
  inside its host submodule.
- **Module re-imports inside `__init__.py` purely so test patches still fire.**
  `import time` or `from somewhere import settings` at the top of a package
  `__init__.py` because a test patches `pkg.time` or `pkg.settings` is back-
  compat for stale tests. Update the test to patch where the symbol actually
  lives.
- **Docstrings and comments framed as preservation.** Phrases like
  "preserves the historical X API", "kept for backwards compatibility",
  "legacy mock target", "so existing imports keep working" are warning lights.
  If a comment is justifying the existence of code, the code is probably
  scaffolding and should be deleted, not annotated.
- **Shim modules at old paths after a move.** A `gen.py` file that just re-
  exports from `generation.py` exists only so stale `from lilbee.x.gen import`
  callers keep compiling. Update the callers and delete the shim.
- **`# noqa: F401` blocks on `__init__.py` re-exports.** A correct package
  facade lists its surface in `__all__` and ruff respects that natively. If
  noqa is fighting ruff, the imports are probably scaffolding.
- **Methods or attributes labeled "(for backward compat)" / "Prefer X
  instead".** Delete the legacy alias and update the few internal callers, or
  delete the method entirely if it has no callers. Do not leave a tombstone.

When you refactor: grep every consumer (including tests, MCP tools, CLI
commands, server routes, docs) and update them in the same commit. The old
paths fully disappear; there is no migration window to soften.

### Git & Workflow
- Every change tracked as a beads task (`bd create` → `bd close`)
- Run `make check` before closing any task — it mirrors CI exactly
- Tests, lint, and type checks must pass before closing a task
- CI runs on every push and PR
- **Repair a red main before the next merge.** A pull request runs fewer OS and Python
  versions than main, so main can fail after a green pull request.
- **Never git push without explicit user approval** — ask before pushing
- No Co-Authored-By lines in commits
- No "Phase N" numbering in commit messages
- Don't commit specs to repo; `docs/superpowers/` is gitignored
- **Pre-commit checklist**: `make format && make lint && make format-check` before every commit
- **Pre-push checklist**: run full review workflow, verify code compiles, run affected tests. Never push optimistically.
- PR descriptions: short, human-readable, no implementation details or internal names, no test plan sections
- Don't rename branches with open PRs; use `gh pr edit` instead
- Use worktrees for parallel work, separate branches for distinct features
- Never stop to ask "should I keep going?" during multi-phase work. Just finish.
- Fix root causes individually, not downstream choke-point bandaids

### QA Protocol
- **QA must run in a dedicated worktree** — branch drift corrupts runs
- QA sessions: **file bugs as beads issues, don't fix inline**
- Use tmux send-keys for automated QA of TUI features
- Always ask before creating issues, PRs, or anything externally visible

### Cross-Cutting Changes
Changes that add an enum variant, a new role/task slot, or anything else whose
correctness depends on updating multiple parallel dispatch / validation sites.

- **Write-boundary canonicalization beats read-path fallbacks.** When the same
  ref, identifier, or config field can be set through multiple entry points
  (HTTP, CLI, TUI, env vars, TOML, direct `cfg.X = ...`), canonicalize it
  ONCE at the write boundary (pydantic `field_validator(mode="after")`, a
  setter, whatever is the single narrow gate) and return the canonical form.
  Alias fallbacks in resolvers are a code smell: they mean canonicalization
  landed in some places but not others. A non-canonical value works until it
  shows up in a log, UI, or diff and confuses the next reader.
- **Front-load the match-arm and entry-point audit.** Before writing the
  first line, grep every dispatch site for the existing variants (`grep -rn
  "ModelTask\.\|ModelRole\.\|SomeEnum\." src/ tests/`). List every
  switch/if-chain/dict. Decide per-site whether it needs the new variant.
  Update every site in the SAME commit that introduces the variant. Leaving
  dispatch sites for reviewers to catch in round N means round N+1 is
  cleaning up regressions from round N's partial fix.
- **Capability / supports_X functions must be role-aware from commit 1.** A
  `get_capabilities(model)` that returns the same default for every input
  (`["completion"]`, `True`) leaks cross-role models into the wrong surfaces.
  Start with role-specific output derived from the catalog entry's task.
  Don't ship the non-role-aware version and wait for a reviewer to flag it.
- **Defaults must round-trip through the tightened validator.** When a
  validator rejects previously-accepted inputs, update the config defaults
  to values that pass under the new rules in the same commit. Otherwise the
  first `Config()` construction raises. Test: `assert Config().X == expected`
  under the new validator.

### Code Review Standards
- **Low complexity** — max ~3 branches per function, extract helpers when exceeded
- **DRY** — reusable shared logic, no copy-paste
- **No private API leaks** — underscore-prefixed functions/attrs stay internal to their module
- **Pythonic idioms** — comprehensions, context managers, dataclasses, protocols over inheritance
- **Named types over inline dicts** — any repeated dict shape should be a dataclass or TypedDict
- **Minimal changes** — make smallest possible edit, don't rewrite large blocks for small fixes
- **Exhaustive review** — multiple review passes until no new findings emerge
- **Compile before test** — verify code compiles before running tests
- **Separate architecture changes from hygiene sweeps.** Mixing a docstring /
  comment cleanup with a semantic refactor makes review hard: reviewers can't
  tell "trimmed docstring" from "removed important rationale." Keep hygiene
  sweeps to their own commit at the end of a series, after architecture is
  frozen.

### Code-Smell Triggers (PR review must flag)
Each of these is a fast-grep that surfaces the patterns we've burned cycles
on in past reviews. A reviewer (and the author, before requesting review)
runs them. A non-empty result is either fixed or has a written justification
in the PR body.

A subset is enforced automatically: `scripts/check_style_rules.py` (run by
`make lint`) fails when a line ADDED in `src/` vs `main` introduces a
getattr-by-name, getattr-with-default, owned-attribute `type: ignore`,
`isinstance(self.app, LilbeeApp)`, string-typed closed set, or module-level
`global`. It scopes to added lines so pre-existing hits don't block unrelated
work; the greps below remain the full set a reviewer still runs by eye.

- `grep -rnE "isinstance\(self\.app, LilbeeApp\)" src/` — production host-narrowing for tests. Fix via `app: LilbeeApp` declaration + LilbeeAppHost in tests.
- `grep -rn "getattr(self, \"" src/` — getattr-by-name for owned attributes. Declare in `__init__`.
- `grep -rn "getattr(.*, \".*\", " src/ | grep -v "__"` — getattr-with-default on dataclass / object fields. If union member doesn't have the field, tighten the type instead of papering with the default.
- `grep -rn "# type: ignore\[attr-defined\]" src/` — owned-attribute ignore. Declare the attribute on the class.
- `grep -rn "# type: ignore\[arg-type\]\|cast(.*self\.app" src/` — host-cast paper trail; same fix as the isinstance rule above.
- `grep -rnE "\b(task|kind|role|event_type|status|mode): str\b" src/` — string-typed closed sets. Convert to StrEnum.
- `grep -rn "\.fn\._\|fn\._lilbee\|fn\._marker" src/` — `fn._attr = True` decorator marking. Use a module-level registry set + `is_marked(fn)` predicate.
- `grep -rn "isinstance(.*, FrontierCatalogRow)\|isinstance(.*, LocalCatalogRow)" src/` — dispatch on a sealed-union variant. Use the `.kind` Literal discriminator.
- `grep -rn "App\[None\]\|class _PlainApp\b\|class _BareApp\b" tests/` — test host that bypasses LilbeeApp. Migrate to LilbeeAppHost.
- `grep -cE "isinstance\(.*widget, (Input|Checkbox|Select|TextArea)\)" src/` followed by "if more than one site" — type-keyed widget routing. Replace with a `dict[type, Callable]`.
- `grep -rnE "^\s*global \w+" src/` — module-level mutable globals. Encapsulate on a class.
- `grep -rnE "def \w+\(.*\) -> .*:\s*$" src/ | xargs -I{} awk 'def_lines>20'` (proxy: scan modules >700 LOC) — functions over ~20 lines need a split into named sub-helpers.
- `grep -rn "from lilbee\.\(modelhub\|providers\|data\|retrieval\|wiki\|crawler\)" src/lilbee/catalog src/lilbee/core` — upward imports from foundation layers. catalog and core never import from anything above them.
- `grep -rn "from lilbee\.\(retrieval\|wiki\|crawler\|cli\|server\)" src/lilbee/data src/lilbee/modelhub src/lilbee/providers` — Layer-2 modules importing Layer-3+. Invert via callback or move the helper down.
- `grep -rn "include-package-data=lilbee_engine_llama_cpp" tools/wheel-build/` — Nuitka `--include-package-data` for a native-lib or opaque-data closure. Its heuristics silently drop `.dylib`/`.bin`; use `--include-data-dir` (verbatim). See Build & Release Artifacts.
- `grep -rn "continue-on-error" .github/workflows/ | grep -iE "smoke|verify|self-check|artifact"` — a swallowed correctness gate. A smoke/verify step must fail the job; `continue-on-error` on one is how a broken artifact ships.

### Self-Review Checklist (before every push)
Run this mentally or explicitly before claiming work is done:
1. **Trace consumers** — for every changed file, grep for who imports it. Go 2-3 levels deep for shared modules (types, constants, config).
2. **Constants vs raw strings** — grep globally for the raw value of any new constant. Every occurrence must use the constant.
3. **CSS sync** — every class/ID in `.tcss` has a matching widget in `.py` and vice versa.
4. **Mock signatures** — after any refactor, verify test patches target the correct module path (patch where imported, not where defined). When hoisting an import between module-top and function-local, grep `@patch("...{Symbol}")` decorators for that symbol and update them in the same commit. Stale patch targets mean the mock never fires and tests pass without exercising the path — the single worst review-cycle-burner in a refactor.
5. **Dead code** — removed/renamed functions have no remaining references. No orphaned imports.
6. **Test coverage** — every new code path has a test with meaningful assertions. No untested branches.
7. **Type changes** — field added/removed? All constructors, factories, serializers updated?
8. **Export changes** — new export actually needed? Removed export has no dangling imports?
9. **No back-compat scaffolding** — `grep -rni "historical\|backwards compat\|legacy mock\|preserves the.*api\|so existing imports keep working\|for backward compat" src/ tests/`. Every hit is either real legacy data-migration code (allowed) or refactor scaffolding (delete). If a comment justifies the existence of code, the code is probably the scaffolding.
10. **No new test-aware production branches** — `grep -rnE "isinstance\(self\.app, LilbeeApp\)\|test apps aren't" src/` must return zero new sites in your diff. The escape hatch was rip-and-replaced; new occurrences are regressions.
11. **No new owned-attribute reflection** — `git diff` for added `getattr(self, "X"` and `# type: ignore[attr-defined]` lines. Each must have a written justification in the PR body or be removed.
12. **Run the Code-Smell Triggers section grep set** — every entry above. Compare counts vs `main`. The number must not increase.

### Build & Release Artifacts
The release ships standalone executables (Nuitka onefile) and pip wheels, each
carrying the out-of-process `llama-server` engine and its native library
closure. These rules exist because each one shipped a broken artifact once.

- **Bundle native libs and opaque data with per-file `--include-data-files`.**
  Both `--include-package-data=PKG` AND `--include-data-dir=SRC=DEST` route any
  `.dylib`/`.so`/`.dll` through Nuitka's DLL dependency tracker (which drops the
  engine's shared-library closure because nothing Nuitka scans references the
  bundled `llama-server`), and both silently drop `.bin` data. Neither is verbatim. Enumerate the files and pass each as
  `--include-data-files=SRC=DEST` — that copies verbatim, exec bit and baked
  `@loader_path`/`$ORIGIN` rpath intact. `build_lilbee_binary.sh` does this for
  the engine `bin/`. Symptom of getting it wrong:
  a binary that passes `--version` but errors `Library not loaded` /
  missing-data-file the moment it spawns the engine or crawls.
- **Name a module that only compiled code imports.** Nuitka follows the imports of
  Python source, not those inside an extension module. pyarrow imports
  `pyarrow.acero` that way when it joins or groups a table, so
  `build_lilbee_binary.sh` names it. `tests/test_executable_build_config.py` reads
  the Cython sources in the pyarrow wheel and fails when a new name appears there.
- **Copy the whole shared-library closure; dereference SONAME symlinks.**
  `tools/wheel-build/build_llama_server.sh` copies every linked lib from the
  entire `server-build` tree, not just the binary's directory — CMake scatters
  outputs and leaves a lib-less second copy of the binary, so find-first is
  nondeterministic. SONAME symlinks (`libllama.0.dylib`) are copied as real
  files under the names the binary loads. The script execs the bundled binary
  at build time so a missing lib fails on the builder, not the user.
- **A CUDA build bundles its CUDA runtime too.** `cudart`, `cublas` and `cublasLt`
  live in the toolkit, not the build tree, and only `libcuda` / `nvcuda` comes from
  the driver, so `build_llama_server.sh` copies them beside the binary on Linux and
  Windows and fails the build when one is missing. The exec gate above proves nothing
  here — a driverless runner never loads the CUDA backend — so read the artifact
  instead: `tools/qa/assert_engine_bundle.py` checks the wheel in the build cells and
  again in `verify-release`, which also asserts every CUDA asset reached the release.
  Every executable cell runs the same check on the Nuitka tree's `lilbee_engine_llama_cpp/bin`
  (`--platform`) before the step that deletes the tree.
- **A ROCm build bundles its ROCm runtime too, discovered not listed.**
  `bundle_rocm_runtime.sh` walks `DT_NEEDED` and keeps what resolves inside the ROCm
  tree, because SONAMEs move between releases. It also carries `rocblas/library`,
  which rocBLAS loads as data: omit it and the engine dies on the first matmul.
  Separate script because it is the one part of the build testable without a GPU
  (`tests/test_bundle_rocm_runtime.py`).
- **The ROCm bundle is proved in a container, not beside the build.** Any machine
  that can build ROCm has ROCm, so a loader check on the runner passes a bundle that
  would fail for a user. `assert_rocm_bundle_loads.sh` runs it through a real `ld.so`
  in `ubuntu:22.04` with no ROCm. Its `host_packages` is the wheel's host contract.
  It binds every symbol at once (`ldd -r`, then `dlopen` with `RTLD_NOW` of each
  library), because ggml loads its backends that way and plain `ldd` binds lazily.
- **The ROCm pack carries a hipBLAS built without rocSOLVER.** The SDK's `libhipblas`
  calls `rocsolver_*` functions, and the pack ships no `librocsolver`. Do not remove
  the `DT_NEEDED` entry: the calls stay and the HIP backend fails to load.
  `build_hipblas_without_solver.sh` builds hipBLAS from the `rocm-libraries` tag
  with `BUILD_WITH_SOLVER=OFF`, and `bundle_rocm_runtime.sh` fails if any bundled
  `libhipblas` has an undefined `rocsolver_` symbol.
- **A wheel carries the backend its flavor claims.** `assert_engine_bundle.py` checks
  every cell, not just CUDA: cmake caches an unknown `-D` instead of failing, which is
  how the published rocm wheel shipped as a CPU build. A new flavor needs its library
  name added there or the gate asserts nothing for it.
- **A Metal library loads CoreGraphics.** macOS 14 gives no GPU to a process without it.
  `cmake_args.sh` links it as a needed framework, and `assert_engine_bundle.py` refuses a
  wheel, an executable or an engine pack whose Metal library does not load it.
- **The engine wheel and the executable carry llama-swap and gguf-parser.**
  `assert_engine_bundle.py` fails a bundle that lacks one or holds an empty one, and an
  executable folder without llama-server, because lilbee downloads a missing one on first
  use and no smoke test sees it. An engine pack carries neither helper.
- **A release holds every engine wheel.** `scripts/assert_engine_wheels.sh` in
  `verify-release` requires one wheel for each cell of the `build-multigpu.yml` matrix at
  the tag. A new cell needs nothing added.
- **A new publish workflow needs three ends wired.** A `publish-*.yml` is invoked by a
  dispatch job in `release-candidate.yml`, its assets belong in
  `verify-release.yml`, and it belongs in the `LEGS` table in
  `scripts/release_watch.sh` so a flake in it gets retried. Adding the gate without
  the dispatcher makes every release unpromotable: the wait loop burns its full
  timeout, then promotion refuses. It also needs a `run-name` carrying
  `${{ inputs.tag }}`, which is how the watcher tells this tag's run from an older one.
- **A release holds only files of the commit its tag names.** A step that uploads to a
  release, pushes the Flatpak repository or promotes a tag calls
  `scripts/require_tag_commit.sh` first, in the same step or the step before. It fails when
  the tag names another commit than the run's, or the release records another commit. A
  publisher takes its commit from the check at the time it reads the release.
  `make release-promote` has no run, so it checks the record only.
  `tests/shell/require_tag_commit.bats` runs every such step against a moved tag. The tag
  can still move in the seconds between the check and the upload.
- **A change of workflow files alone runs no shard.** `ci.yml` then runs lint, the shell job
  and the test files that read `.github`, which `make test-workflows` finds by a search. A
  change of `ci.yml` starts the jobs of the code and flake groups, not the engine build. A
  change of an action that a test job uses starts the jobs of the code group, not the flake
  check or the engine build.
- **A pull request runs a smaller matrix.** All test shards and the integration tests run on
  Linux and Windows with Python 3.12. A test that only macOS or another Python version runs
  does not run there. Every OS and Python version runs on each push to main and on a pull
  request that changes a path of the `platform` filter group in `ci.yml`: platform branches,
  process handling, dependencies and build inputs. When a path is in doubt, add it to the
  group. A release does not count a pull request run as its green CI run.
- **The release waits for CI of its commit.** `scripts/release_ci_passed.sh` waits for a
  queued or running `ci.yml` run of the commit, at most 240 minutes, and skips the release's
  own lint and test when it succeeds, linted and ran the test shards. A run that fails or is cancelled, or the
  end of the wait, makes the release run them. A rerun of a failed cell keeps the gate's
  answer: `gh run rerun --failed` does not run the gate job again.
- **A failed build cell is retried once, not forever.** `release-selfheal.yml`
  watches every Release candidate run and reruns the failed cells with
  `gh run rerun --failed`, which re-executes the cells that concluded failure or
  cancelled plus whatever was skipped behind them. It gives up at `run_attempt`
  2, so a real defect surfaces instead of looping.
  The retry is deliberately blind: matching GitHub's error text to tell a flake
  from a defect is a list that goes stale, and a defect costs one rebuild.
- **A cell past `timeout-minutes` concludes `cancelled`, and so does the run.**
  A failure-only filter reads that cell as healthy, and the run's own conclusion
  cannot tell a time limit from a person cancelling, because one timed-out cell
  concludes the whole run `cancelled`. The reason lives on the job: the runner
  writes a check-run annotation naming the limit it exceeded.
  `scripts/release_dropped_cells.sh` reads it and is the one definition of a
  dropped cell, called by both `release_selfheal.sh` and `release_watch.sh` so
  they cannot disagree. A cancelled cell with no such annotation triggers no
  heal, which is what a person cancelling a release expects. The rerun itself is
  per run, so one timed-out cell reruns every cancelled cell beside it. For that
  reason a run with any cell that carries the runner's "The run was canceled
  by @user" or "canceled forcefully by @user" annotation heals nothing, as does
  a run with a cancelled cell that has no steps and no annotation that drops it
  (it never started, so only a cancel of the run took it out). A cell past its
  limit is dropped with or without steps, and so is a cell that carries the
  runner's "The job was not acquired by Runner" annotation: no hosted runner
  picked it up.
  `release_selfheal.sh` also skips a run whose tag now points at another commit. An
  annotation list that cannot be read is unknown, not clean. The script names
  the job id and exits non-zero, so `release_selfheal.sh` stops instead of
  reporting a clean run: a clean report there is the failure this gate removes.
  `release_watch.sh` falls back to watching the legs. It adds an unknown
  candidate row and exits 1, so an unreadable list never reads as every channel
  published.
  These annotations are the one place a GitHub string is matched. The blind-retry rule above
  still holds: there the text would only refine a decision whose wrong answer
  costs one rebuild. Here it is the only signal that separates a cell past its
  limit from a release a person cancelled.
- **A dropped soft cell must not gate the cascade.** `continue-on-error` only
  converts a failure into a success for a dependent's `needs` check, so a
  cancelled soft cell skips `attach-prerelease` and every dispatch job behind
  it. `attach-prerelease` therefore carries `!cancelled()`, keeps its build
  `needs` for ordering, and calls `scripts/assert_required_binaries.sh`, which
  derives the required assets from the cells in `.github/release-cells.yml`
  that carry no `soft: true`. A new required cell needs nothing added: drop `soft` and the
  gate picks it up. A step limit ends a step as a failure, which soft covers, so the long
  steps of the Intel cell carry limits that add up to less than the job limit.
  `release.yml` reads the same file for its build matrix, and
  `executable-check.yml` narrows it to one cell with `only_asset` so a pull request that
  changes dependencies builds an executable.
- **A failed publish leg is retried once too.** `release-watch.yml` runs
  `scripts/release_watch.sh` after every Release candidate, waits for every
  dispatched leg plus `verify-release` (which fires on the candidate's
  completion, so it is watched but never re-dispatched), reruns a failed one,
  and re-issues a dispatch that never landed.
  It defers while the candidate still has failed cells: `release-selfheal` reruns a
  dropped build cell, and retrying `verify-release` before the healed asset is
  attached would spend both its attempts on the same missing file. It does not defer
  to a candidate whose tag now points at another commit: `release-selfheal` refuses
  that run, so the watch names it as stale and watches the legs instead.
- **Release shell lives in `scripts/*.sh`, not inline in a workflow.** Inline
  `run:` blocks cannot be run, linted or tested off a runner. `make lint-shell`
  shellchecks the scripts and runs actionlint over every workflow; `make test-shell`
  runs the bats suite in `tests/shell/` against a stubbed `gh`.
- **The release attempt bound is two, in one place per script.** A cell or a
  publish leg gets one retry; a second failure on the same thing is a defect
  until proven otherwise, and the bound is all that separates a real defect from
  an unbounded rerun loop. `scripts/release_selfheal.sh` applies it to candidate
  cells and `scripts/release_watch.sh` to publish legs.
- **`gh api --paginate` runs the `-q` filter once per page.** That is correct
  when the filter emits one line per item and wrong when it emits a count: two
  pages return `0\n0`, and a numeric test on it errors instead of comparing.
- **A skipped job on a tag build means stranded, never "skipped by design".**
  Every dispatch job in `release-candidate.yml` shares one `if` (push +
  `refs/tags/v`), which is what makes `--failed` safe to point at the run. A new
  job with a narrower `if` breaks that, and self-heal would fire it. The one
  exception comes from `scripts/release_channels.sh`, and a rerun skips it
  again. A release candidate goes to the GitHub pre-release and the
  `lilbee-rc` Scoop package only, so `dispatch-publish` skips it. The PyPI, Docker, Flatpak and npm publishers
  refuse a candidate that a person names. The package workflows take it and
  run their snap job only, except `publish-packages.yml`, which also writes
  `lilbee-rc.json`.
  `attach-prerelease` adds `!cancelled()`, a green `resolve` and a
  not-`failure` result for each build workflow to that shared condition, so on a
  tag build it skips when a person cancelled the run, which self-heal leaves
  alone, when `resolve` failed, or when a build workflow failed outright.
  `!cancelled()` alone is run-scoped: it says nothing about what any `needs`
  concluded, which is why each build workflow is named.
- **A dispatch job keeps the build workflow it ships assets from in its
  `needs`.** `attach-prerelease` tolerates a dropped cell so the release carries
  whatever did build, but a dispatch must not: the publisher it starts skips the
  asset that never landed and still concludes `success`, and `gh run rerun
  --failed` re-runs nothing that succeeded, so the channel stays one release
  behind with nothing red to show it. Skipping instead is what gets the dispatch
  re-issued on the attempt that heals the cell.
- **A new gate must be proven to fail.** Run it against the input it is supposed to
  reject before trusting it. A loader check that counted glob matches passed a bundle
  with no `llama-server` in it, and one that ignored `ldd`'s exit status read "not a
  dynamic executable" as success.
- **`echo x=y >> $GITHUB_OUTPUT` does not create a shell variable.** Reading `$x` back
  in the same step gets nothing, or fails under `set -u`. Assign the shell variable
  first, then emit it.
- **Renaming a workflow file breaks `workflow_dispatch` until the rename is on the
  default branch.** GitHub resolves the workflow by its default-branch path. Reach a
  renamed workflow through a caller that still exists there.
- **Every release channel has a real-inference gate.** `tools/qa/artifact_smoke.sh`
  runs `self-check` (real chat + embedding), ingest, search, an export in both
  dataset formats with a check of the rows, a RAG ask, an ask that finds the chat
  model by scanning the HuggingFace cache folders alone, an http crawl, and a
  model download from the built executable, sourcing models from the `ci-models`
  mirror. The download leg waits for the first progress
  event, so the download child process is proven to start; it is the only leg
  that contacts HuggingFace. It stops the pull if it still runs; on a fast link
  the whole model has arrived by then.
  If the runner cannot resolve the crawl host after a retried probe, the smoke skips
  both crawl legs with a `::warning::`. If it cannot resolve the HuggingFace host
  after a retried probe, the smoke skips the download leg with a `::warning::`.
  A leg that fails once its name resolves still fails the gate.
  Executable cells, the `smoke-wheels` PyPI-channel job, the `smoke-pip-install`
  job and `verify-release.yml` (against the downloadable assets) all run it.
  `smoke-pip-install` runs `tools/qa/pip_install_smoke.sh`: the lilbee wheel
  alone, so the first use downloads the engine pack. Every dispatch job needs it,
  and `release_watch.sh` dispatches no leg unless both smoke checks ran and passed
  on the candidate. A watch started by hand names no candidate and reads no
  check. `--version`/`--help` passing is
  the "test passes but covers nothing" smell applied to a binary — it does not
  count as verification, and nothing marks a tag latest without a green
  `verify-release` run. That workflow promotes the tag itself as its last job.
- **Every required cell runs a new user's first answer.** `scripts/release_new_user_run.sh`
  drives the built executable by keys, with the models that the app recommends first
  (`tests/e2e/scenarios/new_user.toml`). It reads the live Hub and runs before the asset
  attaches, so a failure stops the release. The navigation keys of the run are in that file.
- **Never `continue-on-error` a smoke or correctness gate.** A swallowed gate is
  how the broken macOS bundle shipped. Skip a gate that genuinely can't run in
  an environment (GPU-driver backends link `libcuda.so.1` / `libamdhip64.so`
  and can't exec on a driverless CI runner) with an explicit `if:` and a stated
  reason; do not blanket it in `continue-on-error`.
- **Engine build cache** is keyed on backend + build-env + toolkit + the hash of
  the build scripts, so editing a build script busts it. Tag-ref cache saves are
  not restorable by later runs, so the `engine` job of `ci.yml` builds the
  matrix when an engine path changes, and `warm-engine-cache.yml` rebuilds it
  weekly; release runs restore. The `engine` job sits under `ci-result`, so a
  backend that does not compile blocks the merge. A pull request run does not
  upload to the mirror, so an engine pull request compiles again on the main
  push after it merges. The bot bump pull request from `chore/engine-pin-sync`
  of this repository is the one exception and uploads directly. Bust manually by
  touching a build script.
- **The Nuitka object cache is keyed on the dependency set, not on `uv.lock` as
  it stands.** `scripts/release.sh` rewrites lilbee's own version inside the
  lock on every release commit, so hashing the file directly rotates the key
  every release and the Windows cells compile cold. The Windows cells run
  `scripts/strip_own_version.sh` first and hash its output; the script fails
  unless it drops exactly one line, so a lock whose shape changed breaks the
  build instead of silently keying on everything.

## Agent Integration

lilbee has a local knowledge base you can query. Use it for domain-specific questions about the user's documents.

### MCP Server (recommended)

An MCP server is configured in `.claude/settings.json` for this project. Tools available:

| Tool | Description |
|------|-------------|
| `search(query, top_k)` | Search for relevant chunks |
| `ask(question, top_k, scope, agent_id)` | Answer a question from the indexed documents, with cited sources |
| `status()` | Show indexed docs and config |
| `sync()` | Sync documents to vector store |
| `add(paths, force, vision_model)` | Add files/dirs and sync |
| `init(path)` | Initialize a local `.lilbee/` knowledge base |
| `reset(confirm)` | Delete all documents and data (factory reset, requires confirm=true) |

Prefer `search` -- it returns pre-embedded chunks without calling the LLM at query time. Use `ask` when the agent wants a finished answer: it runs the same retrieval and prompt as `lilbee ask` and `/api/ask`, and waits at most 100 seconds.

### JSON CLI (fallback)

All commands accept `--json` (before the subcommand) for structured output:

```bash
lilbee --json search "query" --top-k 5
lilbee --json status
lilbee --json sync
```

Every command returns a single JSON object on stdout. Errors return non-zero exit + `{"error": "message"}`.

### Agent integrations

opencode, hermes, pi, and Claude Code are the supported agent integrations. `lilbee launch opencode` / `lilbee launch hermes` / `lilbee launch pi` / `lilbee launch claude` are the fast paths. Pull chat models via the TUI catalog first (`lilbee` -> `/models`). Launching opencode or hermes registers lilbee as a provider (and the MCP search tool) directly in the agent's own config, sharing the user's existing setup rather than isolating it: only the `lilbee` keys and the active model are written, the token lives in the agent's secret store (not the config file), and `--no-mcp` (or `agent_mcp_enabled=false`) leaves lilbee as the model provider only. pi is wired per session instead: the launcher passes lilbee's pi extension (`-e`) and skill (`--skill`), and the extension registers the provider and the MCP server from the launch env, so nothing is written into pi's config. Claude Code is wired by env instead: the launcher points `ANTHROPIC_BASE_URL` at the Anthropic-compatible `/v1/messages` route, pins every model tier to the served model, and passes the MCP config per launch via `--mcp-config`, never editing Claude Code's own settings. `lilbee agent-config claude|opencode|hermes|litellm` prints the same block for pasting, and `GET /api/agent-config[/<client>]` serves it off the running daemon. Both carry the server's key for agents, which opens `/mcp`, `/v1` and `GET /api/health` only. `lilbee serve` exposes `/v1/models`, `/v1/chat/completions`, and `/v1/messages` directly for anything custom.

See the [`lilbee-mcp` skill](plugins/lilbee/skills/lilbee-mcp/SKILL.md) for the search and citation workflow over MCP or the JSON CLI.

## Key Files
- `app/` — Shared use-case orchestration (status, models, reset, ingest, version) consumed by cli/, server/, mcp.py and the TUI
- `core/config/` — All settings (env-var configurable, except `linked_roots`)
- `data/ingest/` — Document sync engine (hash-based change detection)
- `retrieval/query/` — RAG pipeline (embed → search → generate)
- `data/store/` — LanceDB operations
- `data/chunk.py` — Text chunking (token-based recursive)
- `data/code_chunker.py` — Code chunking (tree-sitter AST)
- `providers/` — LLM provider abstraction (base protocol, the `fleet` llama-server engine, remote SDK, routing/factory)
- `catalog/` — Model discovery from HuggingFace
- `modelhub/model_manager/` — Model lifecycle (install, remove, list)
- `retrieval/embedder.py` — Embedding wrapper (uses provider abstraction)
- `core/platform.py` — OS helpers, `find_local_root()` for `.lilbee/` discovery
- `cli/` — Typer CLI with --model, --data-dir, --version, and --json flags
- `mcp.py` — MCP server exposing search, ask, status, sync, init as tools
- `runtime/` — process lifecycle (launcher, splash, asyncio loop, cancellation, progress, lock, crawl_task, temporal)

## Wiki Conventions

lilbee's wiki layer is modelled after Karpathy's LLM Wiki: concept and
entity pages rather than one page per document, each written and cited
from the source that mentions it most, with coverage across sources
coming from synthesis pages and the `[[wiki link]]` graph. The layout
under `$data_root/$wiki_dir/` is:

```
concepts/    one page per LLM-curated concept from the source (e.g. braking-systems.md)
entities/    one page per proper-noun entity (e.g. henry-ford.md)
summaries/   accepted drafts with no published counterpart and no recorded
             origin type (plus any pre-existing legacy per-source pages)
synthesis/   cross-source pages produced by `wiki synthesize`
drafts/      low-faithfulness drafts, drift drafts, and PENDING markers
             (parse-failure or slug-collision) surfaced via `wiki drafts list`
archive/     pages retired by `wiki prune` (plus the one-time Phase D
             migration archive at `archive/concepts/` from the pre-Phase-D
             noun-chunk generator)
index.md     auto-generated table of contents, grouped by page type
log.md       append-only audit trail (## [YYYY-MM-DD HH:MM] op | details)
```

**Slugs** are lowercase, hyphen-separated filenames that also double as
the `[[link]]` target (`braking-systems`, not `Braking Systems`). The
slug generator lives at `core/text.py:make_slug`.

**Page lifecycle**. `lilbee wiki build` runs the Phase D migration once
(archives pre-Phase-D noun-chunk concept pages and unwraps stale
`[[concept-slug]]` links), extracts NER entities from the chunk store
via `cfg.wiki_entity_mode` (default `ner_entities`: spaCy NER only;
`llm_tagged` takes the subjects the concept call declared, in any language,
matched over every source (as whole words where the script puts spaces between
words); the source that names a subject most
writes its page, with one late call for a writer that already had its turn),
and then per source issues one batched LLM call that both identifies
3–5 concepts worth a wiki page AND writes a section for each identified
concept plus each extracted entity. Sections are split, citation-verified
per section against the shared chunk pool, embedding-faithfulness scored
(`wiki/quality.py:check_faithfulness`, cosine of body vs mean chunk vector,
threshold `cfg.wiki_embedding_faithfulness_threshold`), and written to
`concepts/` or `entities/`. Sections that fail to parse become PENDING
markers in `drafts/` that the user resolves via `wiki drafts accept/reject`.
`lilbee sync` runs `lilbee.wiki.ingest.incremental_update` afterward only when
`cfg.wiki_auto_update` is on, with `extract_concepts=False` so incremental
re-ingest never churns concept slugs; the cap is
`cfg.wiki_ingest_update_cap` (default 20 touched wiki pages).

**Retrieval inside wiki generation**. Nothing in the wiki path calls
search. Extracted entities are assigned to the source that mentions them
most (their `chunk_refs`), and the batched call for that source receives
the source's own chunks from `store.get_chunks_by_source`. When those
chunks fit the context window the call carries all of them. When they do
not, `wiki/section_select.py` ranks the loaded chunks for each section
(its `chunk_refs`, their neighbours, then the nearest chunks by cosine of
the label vector to the chunk vectors), groups sections whose chunks fit
one prompt, and each group goes through the same batch call with only its
chunks; the concept call keeps the leading chunks that fit. Synthesis
pages take the chunks of every source in the cluster, and
`wiki/page.py:truncate_chunks_to_budget` drops trailing chunks so the
prompt plus its output cap fits the context window. No hybrid search,
reranker, diversity cap or new index is involved.

**`[[wiki links]]`**. After each build, `wiki/links.py:rewrite_wiki_links`
rewrites plain-text slug surface forms to Obsidian `[[slug]]` links
in the page body, skipping YAML frontmatter, code fences, and the
auto-generated citation block. The graph view in Obsidian is the point;
orphan detection in `lilbee wiki lint` flags concept or entity pages
with zero inbound `[[links]]`.

**Adding a new entity-extraction strategy**. Implement
`EntityExtractor` from `wiki/entity_extractor/base.py`, add a new
`WikiEntityMode` enum value in `core/config/enums.py`, wire it into
`wiki/entity_extractor/factory.py:_EXTRACTOR_BY_MODE`, and extend the
`wiki_entity_mode` entry in `app/settings_map.py` (its `choices` field
reads from the enum, so no update needed there).

**Adding a new config knob**. All wiki settings live under the `Wiki`
group in `core/config/model.py` and `app/settings_map.py`. Prefix with `wiki_`
(for module-level behaviour) or `wiki_concept_` / `wiki_entity_`
(for strategy-scoped knobs). Use `ConfigField(writable=True)` so the
setting appears in `/settings`, `PATCH /api/config`, the MCP
`settings_set` tool, and `LILBEE_*` env vars. A setting that names a path,
a program or an address, or that is a system prompt, also takes `settable_from=SettingCaller.CLIENT` or
`HOST`, which keeps it out of MCP. Give it a `help_text` in
`settings_map.py`; `docs/settings.md` is generated from those fields and
`make lint` fails when a setting has no help text.

**Writing to log.md**. Use `append_wiki_log(action, details)` from
`wiki/index.py` with a `WikiLogAction` member from `wiki/shared.py`
(`GENERATED`, `BUILD`, `SYNTHESIZE`, `INGEST`, `LINT`, `PRUNE`).
Don't hand-roll timestamps; the helper writes
`## [YYYY-MM-DD HH:MM] action | details` so `grep '## \['` still
surfaces every entry.
