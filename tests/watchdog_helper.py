"""Stand-in for a Datasette process, for tests/test_watchdog.py.

Usage: python watchdog_helper.py <config json> <options json>

Starts a LlamaServerManager with the given plugin config (pointing at the
fake llama-server), prints its status as one JSON line, then, if options
has "stop": true, prints "stopping" and calls stop(). It then sleeps until
killed. Tests SIGKILL it to simulate Datasette dying without shutdown.
"""

import asyncio
import json
import sys

from datasette_llama_server.manager import LlamaServerManager


async def main():
    config = json.loads(sys.argv[1])
    options = json.loads(sys.argv[2])
    manager = LlamaServerManager(config, **options.get("manager", {}))
    status = await manager.start()
    print(
        json.dumps(
            {k: status[k] for k in ("state", "error", "pid", "watchdog_pid")}
        ),
        flush=True,
    )
    if options.get("stop"):
        print("stopping", flush=True)
        await manager.stop()
        print("stopped", flush=True)
    await asyncio.sleep(3600)


asyncio.run(main())
