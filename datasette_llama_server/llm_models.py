"""LLM plugin (entry point group ``llm``) registering llama-server models.

LLM calls ``register_models`` on every model lookup, so this reads only
the in-memory enabled-model list of the current ``LlamaServerManager`` and
does no I/O. Enabled models are registered whether or not llama-server is
running: the connection (``api_base`` and key) is resolved when a prompt
executes, and that is also what starts llama-server the first time.
"""

import asyncio
import time

import llm
from llm.default_plugins.openai_models import AsyncChat, Chat

from .manager import LlamaServerError, get_manager


def _apply(model, connection) -> None:
    model.api_base = connection.api_base
    model.headers = (
        {"Authorization": f"Bearer {connection.api_key}"} if connection.api_key else None
    )


def _is_failed_load(ex: Exception) -> bool:
    # The router only says "model name=<id> failed to load"; the reason is
    # in the log of the model instance it started
    return "failed to load" in str(ex)


def _failed_load_error(model_name: str, failure: dict) -> llm.ModelError:
    message = f"{model_name} failed to load: {failure['reason']}."
    if failure["hint"]:
        message += " " + failure["hint"]
    return llm.ModelError(message)


class LlamaServerAsyncChat(AsyncChat):
    manager = None

    async def execute(self, prompt, stream, response, conversation=None, key=None):
        # The finally also runs when a streaming response is abandoned
        # (the generator is closed) or the task is cancelled
        self.manager.prompt_started(self.model_name)
        try:
            try:
                connection = await self.manager.connection()
            except LlamaServerError as ex:
                raise llm.ModelError(ex.message) from ex
            _apply(self, connection)
            try:
                async for item in super().execute(prompt, stream, response, conversation, key):
                    yield item
            except Exception as ex:
                failure = None
                if _is_failed_load(ex):
                    failure = await self.manager.wait_for_load_failure(self.model_name)
                if failure is None:
                    raise
                raise _failed_load_error(self.model_name, failure) from ex
        finally:
            self.manager.prompt_finished(self.model_name)


class LlamaServerChat(Chat):
    """Sync model. Usable from a thread that is not running an event loop,
    while the event loop that owns the manager (Datasette's) is running."""

    manager = None

    def _connection(self):
        connection = self.manager.current_connection()
        if connection is not None:
            return connection
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise llm.ModelError(
                "llama-server is not running; use the async model from inside an event loop"
            )
        loop = self.manager.loop
        if loop is None or loop.is_closed() or not loop.is_running():
            raise llm.ModelError(
                "llama-server is not running and cannot be started from here"
            )
        future = asyncio.run_coroutine_threadsafe(self.manager.connection(), loop)
        try:
            return future.result(timeout=self.manager.startup_timeout + 30)
        except LlamaServerError as ex:
            raise llm.ModelError(ex.message) from ex
        except TimeoutError as ex:
            future.cancel()
            raise llm.ModelError("Timed out waiting for llama-server to start") from ex

    def _load_failure(self):
        # The manager's event loop reads the log; give it a moment to catch up
        deadline = time.monotonic() + 1.0
        while True:
            failure = self.manager.load_failure(self.model_name)
            if failure is not None or not self.manager.reads_log or time.monotonic() >= deadline:
                return failure
            time.sleep(0.02)

    def execute(self, prompt, stream, response, conversation=None, key=None):
        self.manager.prompt_started(self.model_name)
        try:
            _apply(self, self._connection())
            try:
                yield from super().execute(prompt, stream, response, conversation, key)
            except Exception as ex:
                failure = self._load_failure() if _is_failed_load(ex) else None
                if failure is None:
                    raise
                raise _failed_load_error(self.model_name, failure) from ex
        finally:
            self.manager.prompt_finished(self.model_name)


@llm.hookimpl
def register_models(register):
    manager = get_manager()
    if manager is None:
        return
    for record in manager.llm_models():
        kwargs = dict(
            model_id=record.llm_model_id,
            model_name=record.router_model_id,
            supports_tools=True,
            vision=record.vision,
        )
        chat = LlamaServerChat(**kwargs)
        async_chat = LlamaServerAsyncChat(**kwargs)
        for model in (chat, async_chat):
            model.manager = manager
            # The key travels in the Authorization header set at execution
            # time, so LLM must not look for (or demand) an OpenAI key
            model.needs_key = None
            model.key_env_var = None
        register(chat, async_chat)
