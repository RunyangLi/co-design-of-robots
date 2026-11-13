"""Exercise the real pending-worker timeout path and whole-process exit."""
import multiprocessing as mp
import time
from audit_incremental.official_filter import bounded_pool_shutdown


def main():
    pool = mp.get_context('spawn').Pool(2)
    futures = [pool.apply_async(time.sleep, (30,)) for _ in range(4)]
    time.sleep(1)
    children = list(pool._pool)
    started = time.monotonic()
    bounded_pool_shutdown(pool)
    assert all(not process.is_alive() for process in children+list(pool._pool))
    assert not any(future.ready() for future in futures)
    print(dict(passed=True, pending_tasks=4, owned_children_reaped=True,
               elapsed_seconds=time.monotonic()-started), flush=True)


if __name__ == '__main__':
    main()
