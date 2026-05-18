import asyncio
from typing import List
from concurrent.futures import ThreadPoolExecutor

# Lazy-loaded sentence-transformers model for local embeddings
_model = None
_executor: ThreadPoolExecutor | None = None


def _load_model():
    global _model, _executor
    if _model is None:
        from app.core.config import settings
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:
            raise RuntimeError("sentence-transformers is required for local embeddings") from e
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
        # small default threadpool; tune as needed
        _executor = ThreadPoolExecutor(max_workers=2)
    return _model, _executor


async def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate embeddings locally using sentence-transformers.

    Runs the blocking `.encode()` call in a threadpool to avoid blocking
    the asyncio event loop.
    """
    model, executor = _load_model()
    loop = asyncio.get_running_loop()

    def _call():
        arr = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return arr.tolist()

    return await loop.run_in_executor(executor, _call)


# Recommendations:

# For sentence-transformers on CPU: use ProcessPoolExecutor(max_workers=2) or a single worker with larger batches.
# For GPU inference: threadpool is fine; set max_workers to avoid oversubscription.
# Add a semaphore or queue to throttle ingestion if you see resource starvation.
# loop.run_in_executor(executor, fn, *args) submits fn to a worker pool and returns an awaitable; the asyncio event loop is not blocked while fn runs.
# If you pass None, it uses the loop's default ThreadPoolExecutor; supply your own ThreadPoolExecutor/ProcessPoolExecutor to control concurrency and lifecycle.
# Concurrency is limited by max_workers; extra tasks queue until a worker is free.
# GIL note: threads help for I/O or libraries that release the GIL (e.g., GPU CUDA work). For CPU-bound PyTorch on CPU, prefer ProcessPoolExecutor (or a small threadpool + batching) to avoid GIL contention.
# Keep one model instance per worker (load lazily in each worker) to avoid reloading overhead and OOM.

# Worker pool: a fixed group of workers (threads or processes) that execute tasks you submit. Think of it as a small team handling jobs from a queue.
# Executor: a high-level manager (Python's concurrent.futures.Executor subclasses) that creates and manages that pool for you (ThreadPoolExecutor, ProcessPoolExecutor).
# Why use one: many libraries are blocking (CPU-bound or I/O). If you call them directly inside async code, they block the event loop and freeze other requests. Submitting to a worker pool runs the blocking work off the loop so FastAPI stays responsive.
# Threads vs Processes:
# ThreadPoolExecutor: uses threads. Good for I/O or libraries that release the GIL (e.g., GPU/CUDA ops). Lower memory cost.
# ProcessPoolExecutor: uses separate processes. Good for CPU-bound, pure-Python work (avoids GIL). Higher memory cost but truly parallel for CPU work.
# asyncio.get_running_loop().run_in_executor(executor, fn, *args) submits fn to the executor and returns an awaitable — your async function yields while the worker runs fn.
# max_workers limits concurrency; extra tasks wait in the queue.
# Practical notes for embeddings:
# Load the model once (module-level) and reuse it.
# For CPU encoding with PyTorch: prefer ProcessPoolExecutor or a single worker + batching to avoid GIL contention.
# For GPU: ThreadPoolExecutor usually fine because CUDA releases GIL.
# Tune max_workers and batch size to avoid OOM or CPU overload.
# Minimal example:
# Extra safety: use a asyncio.Semaphore or queue to throttle submissions and prevent overload.
# Want me to:

# switch embeddings.py to use ProcessPoolExecutor (better for CPU), or
# add a semaphore + batching to the current implementation?
# GPT-5 mini • 1x