"""LLM plugin (entry point group ``llm``) registering llama-server models.

LLM calls ``register_models`` on every model lookup, so this reads only
the in-memory state of the current ``LlamaServerManager`` and does no I/O.
Nothing is registered unless a Datasette instance in this process has
started llama-server.
"""

import llm
from llm.default_plugins.openai_models import AsyncChat, Chat

from .manager import get_manager


@llm.hookimpl
def register_models(register):
    manager = get_manager()
    if manager is None:
        return
    info = manager.llm_models()
    if info is None:
        return
    headers = {"Authorization": f"Bearer {info.api_key}"}
    for record in info.models:
        kwargs = dict(
            model_id=record.llm_model_id,
            model_name=record.router_model_id,
            api_base=info.api_base,
            headers=headers,
            supports_tools=True,
            vision=record.vision,
        )
        chat = Chat(**kwargs)
        async_chat = AsyncChat(**kwargs)
        for model in (chat, async_chat):
            # The key travels in the Authorization header, so LLM must not
            # look for (or demand) an OpenAI key for these models
            model.needs_key = None
            model.key_env_var = None
        register(chat, async_chat)
