"""取消协程只丢弃返回值，运行中的线程归还槽位前仍占用并发预算。"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial


class BlockingPool:
    def __init__(self, workers: int, name: str) -> None:
        self._slots = asyncio.Semaphore(workers)
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)

    async def run(self, function, *args, **kwargs):
        await self._slots.acquire()
        try:
            work = asyncio.get_running_loop().run_in_executor(
                self._executor, partial(function, *args, **kwargs)
            )
        except BaseException:
            self._slots.release()
            raise

        def release(done) -> None:
            self._slots.release()
            if not done.cancelled():
                done.exception()

        work.add_done_callback(release)
        return await asyncio.shield(work)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
