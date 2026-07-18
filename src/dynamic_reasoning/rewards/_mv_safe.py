"""Process-isolated, timeout-guarded math-verify scoring with a flight recorder.

WHY THIS EXISTS (July 2026 post-mortem of 11 held CHTC jobs):
verl v0.7.0's RewardLoopWorker calls custom reward functions from worker
THREADS, where math-verify's signal.alarm()-based timeout cannot run. The
previous workaround (parsing_timeout=None in single.py, and a patched-out
timeout in chtc/train_*.sh for the verl wrapper quiz.py used) made scoring
WORK but removed math-verify's only guardrail: sympy evaluation of
model-generated expressions like \\boxed{123456789^{987654321}} or
\\boxed{2^{2^{2^{2^{2^{2^{2}}}}}}} then runs UNBOUNDED — either pinning a CPU
core forever (jobs frozen until the 24h GPUJobLength kill) or allocating tens
of GB per minute (jobs held: "Docker job has gone over memory limit").
math12k problems (e.g. "What is 1^{(2^{235423523})}?") routinely make the
temperature-1.0 policy emit such expressions, so every run is exposed.

CORE MECHANISM — same as verl v0.8.0's fix (commit 17d2c1ec "restore timeout
in math_verify via ProcessPoolExecutor"): run parse/verify inside a small
spawn-based process pool. Inside a pool worker the call runs on that
process's MAIN thread, so math-verify's own ~5s signal timeout works again;
future.result(timeout=...) is the outer kill-switch for the pipeline.

DESIGN POINTS ON TOP OF THE verl v0.8.0 CORE (numbers referenced in the
function comments below):
  #1 FLIGHT RECORDER — verl's version fails silently (timeout -> 0, no input
     shown). We log every SLOW / TIMEOUT / MEMBOMB call WITH the ground truth
     and the input's last 300 chars to stdout+stderr, so job.out shows
     exactly which model output triggered it:
         [mv-safe] TIMEOUT(outer) 30.0s ... gt='4' input[-300:]='...\\boxed{...'
  #2 WORKER MEMORY CAP — future.result(timeout) does NOT kill a running
     worker, and the inner 5s alarm only fires between Python ops: a single
     atomic C-level bigint op can blow past both while allocating inside the
     job's cgroup (the 200GB condor kill). RLIMIT_AS makes the sacrificial
     worker die at MV_SAFE_WORKER_MEM_GB with MemoryError instead.
  #3 BROKEN-POOL RECOVERY — a hard-killed worker leaves ProcessPoolExecutor
     permanently broken; without recovery every later call scores 0 for the
     rest of the run (silent garbage rewards). We rebuild the pool and log.
  #4 None-vs-0.0 CONTRACT — callers (single.py / quiz.py) use a multi-
     strategy design where None means "math-verify unavailable/rejected ->
     use numeric fallback". We keep that contract (verl's version only knows
     0), and _verify_in_subprocess mirrors the exact parse/verify call the
     existing runs used, so scores stay comparable with completed runs.
  #5 ENV TUNABLES AT CALL TIME — timeouts are read per call so the preflight
     test can use a short budget and knobs work without code edits.

Tunables (environment variables):
  MV_SAFE_SLOW_S         flight-record calls slower than this   (default 5)
  MV_SAFE_TIMEOUT_S      outer kill-switch per call, seconds    (default 30)
  MV_SAFE_WORKER_MEM_GB  RLIMIT_AS per pool worker, GiB         (default 8)
  MV_SAFE_WORKERS        pool size                              (default 4)
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool

_pool: ProcessPoolExecutor | None = None
_pool_lock = threading.Lock()
_mv_unavailable = False


def _log(msg: str) -> None:
    print(msg, flush=True)
    print(msg, file=sys.stderr, flush=True)


def _slow_s() -> float:
    """[#5 env tunables] Read per call (not at import) so tests/jobs can
    override MV_SAFE_SLOW_S without reloading the module."""
    return float(os.environ.get("MV_SAFE_SLOW_S", "5"))


def _timeout_s() -> float:
    """[#5 env tunables] Outer kill-switch budget; see _slow_s()."""
    return float(os.environ.get("MV_SAFE_TIMEOUT_S", "30"))


def _worker_init() -> None:
    """[#2 worker memory cap] Runs once in each pool worker: cap the address
    space so a memory-bomb expression dies with MemoryError HERE, in the
    sacrificial subprocess, instead of growing the job's cgroup to HTCondor's
    request_memory limit (the "Docker job has gone over memory limit" hold)."""
    try:
        import resource

        lim = int(float(os.environ.get("MV_SAFE_WORKER_MEM_GB", "8")) * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except Exception:
        pass  # non-POSIX or restricted env: guards #1/#3 + outer timeout remain


def _verify_in_subprocess(ground_truth: str, text: str) -> float:
    """[core, verl v0.8.0 mechanism] Runs on the pool worker's MAIN thread,
    so math-verify's own signal-based ~5s timeouts are live again (that is
    the whole point — do NOT pass parsing_timeout=None here).

    [#4 score comparability] Semantics deliberately mirror the previous
    inline scorer in rewards/single.py (and verl's wrapper): gold wrapped in
    \\boxed{}, Latex gold extraction, Expr+Latex pred extraction,
    verify() -> 1.0/0.0. Same calls => same scores as the completed runs."""
    import logging

    from math_verify import parse, verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    logging.getLogger("math_verify").setLevel(logging.ERROR)
    gold = parse("\\boxed{" + str(ground_truth) + "}",
                 extraction_config=[LatexExtractionConfig()])
    pred = parse(text, extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()])
    return 1.0 if verify(gold, pred) else 0.0


def _get_pool() -> ProcessPoolExecutor:
    """[core, verl v0.8.0 mechanism] Lazy singleton spawn-based pool.
    spawn (not fork) because callers run inside Ray worker threads."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ProcessPoolExecutor(
                max_workers=int(os.environ.get("MV_SAFE_WORKERS", "4")),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
            )
        return _pool


def _rebuild_pool() -> None:
    """[#3 broken-pool recovery] After a worker dies hard (RLIMIT_AS kill,
    SIGSEGV), the executor is permanently broken and every submit raises
    BrokenProcessPool — without this, the rest of a 24h run would silently
    score 0 on every response. Discard and let _get_pool() build a fresh one."""
    global _pool
    with _pool_lock:
        if _pool is not None:
            try:
                _pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            _pool = None


def _flight(kind: str, elapsed: float, ground_truth: str, text: str, note: str = "") -> None:
    """[#1 flight recorder] One line per pathological call, to stdout AND
    stderr (stdout streams live into chtc/logs/<run>/job.out). This is the
    proof-of-trigger the July 2026 post-mortem never had: the expression that
    would previously have OOM'd/frozen the job is printed here instead."""
    tail = (text or "")[-300:].replace("\n", "\\n")
    _log(
        f"[mv-safe] {kind} {elapsed:.1f}s{note}  "
        f"gt={str(ground_truth)[:120]!r}  input[-300:]={tail!r}"
    )


def score(text: str | None, ground_truth: str) -> float | None:
    """Guarded math-verify score of `text` against `ground_truth`.

    [#4 None-vs-0.0 contract] Returns:
      1.0 / 0.0  — verified result. 0.0 is also returned for calls killed by
                   a guardrail (each one flight-recorded with its input) —
                   matching what an unbroken math-verify timeout would return.
      None       — math-verify unavailable, or it rejected this input:
                   callers fall back to their numeric scorer, exactly as
                   they did before this module existed.
    """
    global _mv_unavailable
    if _mv_unavailable or not text:
        return None
    try:
        import math_verify  # noqa: F401  (availability probe, parent side)
    except Exception:
        _mv_unavailable = True
        _log("[mv-safe] math_verify not importable — numeric fallback only")
        return None

    t0 = time.monotonic()
    try:
        fut = _get_pool().submit(_verify_in_subprocess, str(ground_truth), text)
        val = float(fut.result(timeout=_timeout_s()))
        elapsed = time.monotonic() - t0
        if elapsed >= _slow_s():
            # [#1 flight recorder] completed, but slow enough to be worth seeing
            _flight("SLOW", elapsed, ground_truth, text, note=f" (scored {val})")
        return val
    except FuturesTimeoutError:
        # [#1] outer kill-switch fired: pipeline unblocked, worker may finish late
        _flight("TIMEOUT(outer)", time.monotonic() - t0, ground_truth, text,
                note=" -> scored 0.0")
        return 0.0
    except BrokenProcessPool:
        # [#3 broken-pool recovery]
        _flight("POOL-BROKEN", time.monotonic() - t0, ground_truth, text,
                note=" (worker died, likely OOM-killed; pool rebuilt) -> scored 0.0")
        _rebuild_pool()
        return 0.0
    except MemoryError:
        # [#2 worker memory cap] the sacrificial worker hit RLIMIT_AS
        _flight("MEMBOMB(MemoryError in worker)", time.monotonic() - t0,
                ground_truth, text, note=" -> scored 0.0")
        return 0.0
    except Exception as e:
        if type(e).__name__ == "TimeoutException":
            # [#1] math-verify's own ~5s alarm fired inside the worker —
            # the guardrail whose restoration is the point of this module
            _flight("TIMEOUT(math-verify inner)", time.monotonic() - t0,
                    ground_truth, text, note=" -> scored 0.0")
            return 0.0
        # [#4] parse rejection / malformed LaTeX etc. — same contract as
        # before: let the caller fall back to its numeric scorer.
        return None
