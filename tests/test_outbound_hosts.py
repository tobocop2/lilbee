"""Source-level allowlist for outbound HTTP hosts.

Scanners like CodeQL catch tainted input flowing to dangerous sinks but
cannot distinguish a legitimate API call from an exfiltration call to a
static attacker-controlled URL. This test locks down the set of hosts
that can appear anywhere in shipped source. Any new host surfaces here
and must be explicitly approved by extending ALLOWED_HOSTS in the same
commit.
"""

from __future__ import annotations

import re
from pathlib import Path

# Hosts permitted to appear in src/lilbee/ in any form (runtime call,
# docstring reference, help text, error message). Review additions with
# the same care as any outbound network dependency.
ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        # Runtime endpoints.
        "huggingface.co",  # model catalog + hub downloads
        "raw.githubusercontent.com",  # NPU model list, one GET at a release tag pinned in source
        "localhost",  # default Ollama / remote backend (user-configurable)
        "127.0.0.1",  # lilbee serve default bind address, used in agent-config output
        # API-key checks in providers/key_check.py: one authenticated GET per
        # configured key to the provider lilbee already chats with through the SDK.
        # The SDK has no key check that reports a rejection apart from other errors.
        "openrouter.ai",  # OpenRouter key record (its model list needs no key)
        "generativelanguage.googleapis.com",  # Gemini model list
        "api.anthropic.com",  # Anthropic model list
        "api.openai.com",  # OpenAI model list
        "api.mistral.ai",  # Mistral model list
        "api.deepseek.com",  # DeepSeek model list
        # The release notice: at most one GET a day of lilbee's latest release, with
        # default headers only. An empty release_check_url turns it off.
        "api.github.com",
        # Source references: docstrings, ported-from attributions, examples.
        # Present in source but not called at runtime.
        "arxiv.org",
        "docs.python.org",
        "en.wikipedia.org",
        "example.com",
        "github.com",
        # lilbee's own package index, named in the engine-missing error message so
        # the reader gets the install command for their hardware. A string in a
        # message; nothing fetches it.
        "lilbee.sh",
        # Lemonade install guide, named in the message that says the engine is missing.
        # A string in a message; nothing fetches it.
        "lemonade-server.ai",
        # OpenVINO Model Server install guide, named in the message that says the engine
        # is missing. A string in a message; nothing fetches it.
        "docs.openvino.ai",
        # Agent-client documentation links cited from agent_configs/ module docstrings.
        "docs.litellm.ai",
        "opencode.ai",
        # Claude Code install link in the launcher's binary-not-found hint. A
        # string in a message; nothing fetches it.
        "claude.com",
        # Citations for the dual-vendor Vulkan ICD workaround in
        # gpu_select.py, vulkan_icd_discovery.py, and log_dispatch.py.
        "alegruz.github.io",
        "community.khronos.org",
        "devicehunt.com",
        "docs.flatpak.org",
        "learn.microsoft.com",
        "nvidia.custhelp.com",
        "pcisig.com",
        "projects.blender.org",
        "specifications.freedesktop.org",
    }
)

_URL_HOST_RE = re.compile(r"https?://([a-zA-Z0-9.-]+)")
_SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "lilbee"


def test_source_contains_only_allowlisted_hosts() -> None:
    found: set[str] = set()
    for py in _SRC_ROOT.rglob("*.py"):
        for match in _URL_HOST_RE.finditer(py.read_text(encoding="utf-8")):
            found.add(match.group(1).lower())
    unexpected = found - ALLOWED_HOSTS
    assert not unexpected, (
        f"New hosts in src/lilbee/: {sorted(unexpected)}. "
        "Review whether lilbee should be able to reach these endpoints. "
        f"If legitimate, extend ALLOWED_HOSTS in {Path(__file__).name}."
    )
