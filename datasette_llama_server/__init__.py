from datasette import hookimpl
from datasette.permissions import Action

from .manager import get_manager, manager_from_datasette, set_manager

MANAGE_ACTION = "manage-llama-server"


@hookimpl
def register_actions():
    return [
        Action(
            name=MANAGE_ACTION,
            description="Start and stop llama-server and install and enable its models",
        ),
    ]


def get_datasette_manager(datasette):
    """The ``LlamaServerManager`` for this Datasette instance, or None before startup."""
    return getattr(datasette, "_llama_server", None)


@hookimpl
def startup(datasette):
    async def inner():
        manager = manager_from_datasette(datasette)
        datasette._llama_server = manager
        set_manager(manager)
        await manager.load_enabled()
        if manager.autostart and manager.binary_path:

            async def run_llama_server(datasette):
                await manager.run()

            datasette.add_background_task(run_llama_server, name="llama-server")

    return inner


@hookimpl
def shutdown(datasette):
    async def inner():
        manager = get_datasette_manager(datasette)
        if manager is None:
            return
        await manager.stop()
        if get_manager() is manager:
            set_manager(None)

    return inner
