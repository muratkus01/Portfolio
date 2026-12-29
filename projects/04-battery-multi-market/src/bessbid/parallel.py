"""Worker processes that start fresh on every system."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


def process_pool(workers: int) -> ProcessPoolExecutor:
    """A pool whose workers are spawned, not forked.

    HiGHS keeps threads after a mixed-integer solve. Linux forks by default before Python
    3.14; a forked worker inherits the state of those threads but not the threads, and its
    next solve waits forever.
    """
    return ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
