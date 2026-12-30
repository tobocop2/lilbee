"""Install advice for a missing engine, in the form that fits how lilbee was installed."""

from __future__ import annotations

from lilbee._frozen import is_frozen
from lilbee.core.remedy import Step, remedy
from lilbee.providers.fleet.host_caps import HostArch, HostOS

_INSTALL_COMMAND = (
    "To download the engine, run "
    + remedy(Step.ENGINE, "'lilbee engine install'", command="install llama.cpp")
    + ". To use a pack on a computer with no network, copy it into the packs folder "
    "of the engines folder first."
)
_NO_PACK = "No engine pack is published for this computer yet, so there is nothing to download."
_BUNDLED_FORMS = (
    "Install a self-contained build again; it carries its own engine: "
    "'brew reinstall lilbee' (Homebrew), 'npm install -g lilbee' (npm launcher), "
    "or the standalone binary from https://github.com/tobocop2/lilbee/releases/latest."
)
_BRING_YOUR_OWN = (
    "To bring your own engine, set LILBEE_LLAMA_SERVER_PATH to a llama-server binary "
    "and put llama-swap / gguf-parser on PATH."
)
# No llama.cpp pack and no lilbee executable is built for these computers.
_NO_ENGINE_COMPUTERS = frozenset({(HostOS.WINDOWS, HostArch.ARM64), (HostOS.LINUX, HostArch.ARM64)})
_NO_ENGINE = (
    "lilbee has no engine for this computer. To use lilbee here, use a model server on "
    "another computer or a hosted provider: install lilbee[providers], then set "
    "LILBEE_OLLAMA_BASE_URL to your Ollama server and choose its models, or set the API key "
    "of your provider and choose its models. Or set LILBEE_LLAMA_SERVER_PATH to a "
    "llama-server that you built, with llama-swap and gguf-parser on PATH."
)


def no_engine_for_computer() -> str | None:
    """The message for a computer lilbee builds no engine for, else ``None``."""
    # circular: runnable -> providers -> binary -> engine_install
    from lilbee.catalog.runnable import session_host

    host = session_host()
    return _NO_ENGINE if (host.os, host.arch) in _NO_ENGINE_COMPUTERS else None


def engine_install_hint(bundled: bool | None = None) -> str:
    """The advice for installing the engine, for a self-contained build or a package install.

    *bundled* defaults to whether this lilbee is a frozen, self-contained build.
    """
    no_engine = no_engine_for_computer()
    if no_engine is not None:
        return no_engine
    bundled = is_frozen() if bundled is None else bundled
    if bundled:
        return f"{_BUNDLED_FORMS} {_BRING_YOUR_OWN}"
    return _download_advice() + f" {_BUNDLED_FORMS} {_BRING_YOUR_OWN}"


def _download_advice() -> str:
    """The install command, or the reason there is no pack to download for this computer."""
    from lilbee.providers.fleet.engines.choice import PinError
    from lilbee.providers.fleet.first_use import INSTALL_REFUSALS, PackNotPublishedError, pack_lock

    try:
        pack_lock()
    except PackNotPublishedError:
        return _NO_PACK
    except (*INSTALL_REFUSALS, PinError):
        pass  # the install names the exact refusal; the hint keeps the command
    return _INSTALL_COMMAND
