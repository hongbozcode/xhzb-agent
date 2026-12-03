"""独立 Worker 入口，收到终止信号后停止领取和续租。"""

import asyncio
import signal

from bootstrap import bootstrap_worker, configure_logging, worker_resources
from core.errors import AppError


async def _run(settings) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def shutdown(*_args) -> None:
        loop.call_soon_threadsafe(stop.set)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, shutdown)
    async with worker_resources(settings) as worker:
        await worker.run(stop)


def main() -> None:
    configure_logging()
    try:
        settings = bootstrap_worker()
        if not settings.enabled:
            print("worker: disabled")
            return
        asyncio.run(_run(settings))
    except AppError as error:
        raise SystemExit(error.code.name) from None


if __name__ == "__main__":
    main()
