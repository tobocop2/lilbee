"""List the models of an added server through liter-llm."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from lilbee.providers.backends.liter_llm.client import _client, _require_sdk
from lilbee.providers.backends.liter_llm.config import _wire_base_url
from lilbee.runtime import asyncio_loop

log = logging.getLogger(__name__)

_LIST_TIMEOUT_S = 5.0
# An added server speaks the OpenAI wire; the client needs a model to pick that wire.
_LISTING_HINT = "openai/models"


async def _listed(client: Any) -> Any:
    return await asyncio.wait_for(client.list_models(), _LIST_TIMEOUT_S)


def list_server_models(base_url: str, api_key: str | None) -> list[str] | None:
    """The model ids the server at *base_url* lists; None when it gives no list.

    The client refuses a blocked address, as it does for a request to an added server.
    """
    _require_sdk()
    try:
        url = _wire_base_url(_LISTING_HINT, base_url)
        client = _client(_LISTING_HINT, url, api_key, True)
        response = asyncio_loop.run(_listed(client))
    except Exception:
        log.debug("Could not list the models of an added server", exc_info=True)
        return None
    return [model.id for model in response.data]
