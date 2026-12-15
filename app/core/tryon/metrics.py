"""Request-local counters for the development dashboard."""
from contextvars import ContextVar, copy_context
from threading import Lock


class TryOnMetrics:
    def __init__(self):
        self.lock = Lock()
        self.counts: dict[str, int] = {}

    def increment(self, name: str, count: int = 1):
        with self.lock:
            self.counts[name] = self.counts.get(name, 0) + count

    def snapshot(self):
        with self.lock:
            return dict(self.counts)


tryon_metrics: ContextVar[TryOnMetrics | None] = ContextVar("tryon_metrics", default=None)


def count_tryon_event(name: str, count: int = 1):
    metrics = tryon_metrics.get()
    if metrics is not None:
        metrics.increment(name, count)


def submit_tryon_work(pool, fn, *args):
    return pool.submit(copy_context().run, fn, *args)
