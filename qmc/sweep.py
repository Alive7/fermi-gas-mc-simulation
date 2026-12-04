"""Sweeps: run every (point, method) not yet cached, serially or on a
worker pool, and cache each record as it arrives.
"""

import json
import numpy as np
import os
import time

from qmc import power
from qmc.records import (_format_geometry, _resolve_methods, _same_value, print_attention_summary,
                         record_method)


# Every sweep builds a list of SweepTask, one per (point, method) not already
# cached, and hands it to run_sweep_tasks, which runs it serially or on a pool.
#   - Processes, not threads: the work is ~20 small numpy calls per walker
#     step, interpreter-bound, which the GIL serializes.
#   - One task per (point, method), dispatched dynamically: costs differ by
#     100x, so fixed batches leave cores idle.
#   - The parent is the only writer of the cache, and fixes every seed
#     (point_seed) before dispatch, so worker count and completion order
#     change no result.


_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


class SweepTask:
    """One independent unit of sweep work: a single (point, method) run.

    fn(**kwargs) is what a worker executes, so both must pickle: fn a
    module-level function (not a lambda or closure), kwargs plain data. `key`
    identifies the (point, method) so a list that names the same one twice runs
    it once, as the serial resume check always guaranteed. `cost_hint` is a
    relative expense estimate used ONLY to order the queue (see cost_hint()).
    on_result(record) and on_skip(exc) run in the PARENT only, after the record
    is saved, so they may be closures and may print.
    """
    __slots__ = ("fn", "kwargs", "key", "cost_hint", "on_result", "on_skip")

    def __init__(self, fn, kwargs, key, cost_hint=None, on_result=None, on_skip=None):
        self.fn = fn
        self.kwargs = kwargs
        self.key = key
        self.cost_hint = cost_hint
        self.on_result = on_result
        self.on_skip = on_skip


# Relative cost of a task, used only to order the queue (longest first). It is
# crude (rank correlation 0.25 with true times) yet lands within ~1% of perfect
# foreknowledge on a replayed sweep, because what matters is starting the
# expensive class first; random order is worse than none.
DMC_COST_WEIGHT = 10.0


def cost_hint(method, N):
    """Relative expense of one (method, N) task. N may be None (auto-selected
    later), which costs the same as the smallest closed shell."""
    weight = DMC_COST_WEIGHT if str(method).startswith("dmc") else 1.0
    return weight * float(N or 7) ** 0.9


def estimate_N(choose_fn, *args, **kwargs):
    """N that a sweep's auto-selection WOULD pick, for cost_hint only, or None
    if it cannot be had. choose_N* raises on an infeasible point (below a
    geometry floor, or past n_max_cap); that is the task's own business to
    report when it runs, so here it just means 'no estimate'."""
    try:
        N = choose_fn(*args, **kwargs)
    except Exception:
        return None
    return N[0] if isinstance(N, tuple) else N


def _call_sweep_task(fn, kwargs):
    """Worker-side entry point; module-level so it pickles under spawn."""
    return fn(**kwargs)


def resolve_n_workers(parallel):
    """Worker count: False -> 1 (serial); True -> $QMC_WORKERS if set, else
    the CPUs this process may use (os.process_cpu_count, a cluster job's
    allocation); int n -> n (n <= 1 serial)."""
    if parallel is False:
        return 1
    if parallel is True:
        env = os.environ.get("QMC_WORKERS")
        if env:
            return max(1, int(env))
        count = getattr(os, "process_cpu_count", os.cpu_count)()
        return max(1, count or 1)
    if isinstance(parallel, (int, np.integer)):
        return max(1, int(parallel))
    raise TypeError(f"parallel must be True, False, an int, or an executor; "
                    f"got {type(parallel).__name__}: {parallel!r}")


def run_sweep_tasks(tasks, results, save, parallel=True, threads_per_worker=1,
                    skip_on_error=True, verbose=True):
    """Run a sweep's task list serially or in parallel, caching each record.

    parallel: True (a local pool, resolve_n_workers), False or 1 (serial, in
    list order: the mode to debug in), an int, or any concurrent.futures
    executor (e.g. mpi4py's MPIPoolExecutor; untested, not shut down here).
    threads_per_worker sets OMP/OpenBLAS/MKL threads for local workers.

    Workers are spawned on every OS (a forked worker inherits numpy's started
    thread pool and ignores the thread settings), so the calling script needs
    an `if __name__ == "__main__":` guard. Seeds are fixed in the parent, so
    results do not depend on worker count or order; they are bit-identical at
    equal BLAS thread counts and equal to round-off otherwise. Local workers
    run under the Windows process policy (qmc.power: SWEEP_PRIORITY,
    SWEEP_UNTHROTTLE_ON_AC, read when the pool starts).

    A ValueError skips the task when skip_on_error (on_skip is called);
    anything else, or Ctrl-C, cancels the queue and re-raises. Finished points
    are already saved, so a rerun resumes.
    """
    unique, seen = [], set()
    for task in tasks:
        if task.key not in seen:
            seen.add(task.key)
            unique.append(task)
    tasks = unique
    if not tasks:
        return

    external = hasattr(parallel, "submit")
    n_workers = None if external else min(resolve_n_workers(parallel), len(tasks))

    # longest first (cost_hint); serial runs keep list order
    if (external or n_workers > 1) and any(t.cost_hint is not None for t in tasks):
        tasks = sorted(tasks, key=lambda t: -(t.cost_hint or 0.0))

    def finish(task, record):
        results.append(record)
        save()
        if task.on_result is not None:
            task.on_result(record)

    def skip(task, exc):
        if not skip_on_error:
            raise exc
        if task.on_skip is not None:
            task.on_skip(exc)

    power._priority_class(power.SWEEP_PRIORITY)   # a bad setting fails here, not in a worker
    if not external and n_workers <= 1:
        halt = power.start_power_policy()
        try:
            for task in tasks:
                try:
                    record = task.fn(**task.kwargs)
                except ValueError as e:
                    skip(task, e)
                    continue
                finish(task, record)
        finally:
            if halt is not None:
                halt()
        return

    from concurrent.futures import as_completed
    if verbose:
        where = type(parallel).__name__ if external else f"{n_workers} worker processes"
        print(f"[parallel] {len(tasks)} task(s) on {where}")

    saved_env = {}
    if external:
        pool = parallel
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        if threads_per_worker is not None:
            for var in _THREAD_ENV_VARS:
                saved_env[var] = os.environ.get(var)
                os.environ[var] = str(int(threads_per_worker))
        pool = ProcessPoolExecutor(max_workers=n_workers,
                                   mp_context=multiprocessing.get_context("spawn"),
                                   initializer=power._sweep_worker_init,
                                   initargs=(power.SWEEP_UNTHROTTLE_ON_AC,
                                             power.POWER_POLICY_INTERVAL, power.SWEEP_PRIORITY))

    futures = {}
    try:
        for task in tasks:
            futures[pool.submit(_call_sweep_task, task.fn, task.kwargs)] = task
        for fut in as_completed(futures):
            task = futures[fut]
            try:
                record = fut.result()
            except ValueError as e:
                skip(task, e)
                continue
            finish(task, record)
    except BaseException:
        for fut in futures:
            fut.cancel()
        if not external:
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        if not external:
            pool.shutdown(wait=True)
    finally:
        # Workers read these at start-up, all of which happened during submit;
        # restoring now keeps the parent's environment as the caller left it.
        for var, old in saved_env.items():
            if old is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old


def _load_json_cache(save_path):
    """Load a sweep's incremental JSON cache (a list of raw run_* records), or
    an empty list if save_path doesn't exist yet."""
    if os.path.exists(save_path):
        with open(save_path) as f:
            return json.load(f)
    return []


def _json_cache_saver(results, save_path):
    """Return a zero-argument save() closure that dumps the (mutable)
    `results` list to save_path as JSON -- called after every new point in a
    sweep so a long run can be interrupted and resumed. `results` is
    captured by reference: callers append to the same list."""
    def save():
        with open(save_path, "w") as f:
            json.dump(results, f, indent=2)
    return save


def point_seed(seed_base, *coords):
    """Deterministic seed for one sweep point: seed_base plus a 31-bit BLAKE2b
    digest of the coordinates' repr. Stable across processes (Python's str
    hash is salted per process, so workers would disagree) and free of the
    collisions of int(1000 * alpha). Under numpy 2 repr(np.float64(x)) differs
    from repr(x), so a numpy grid seeds differently from the same floats.
    """
    import hashlib
    key = "|".join(repr(c) for c in coords).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int(seed_base) + (int.from_bytes(digest, "big") % (2 ** 31 - 1))


def _sweep_points(points, runners, methods, save_path, *, n_arg, particles, describe,
                  quantity, label_fields, to_dataframe, common_kwargs=None, seed_base=0,
                  parallel=True, threads_per_worker=1, skip_on_error=True, verbose=True,
                  point_methods=None, record_args=None):
    """Run and cache every (point, method) not already in save_path: the body every
    module's sweep shares.

      points        dicts of the driver arguments that identify one physical point.
                    They match cached records (so a rerun resumes), form the task key,
                    and, in order, seed the point via point_seed.
      runners       {method: (driver, driver_kwargs, N)}
      n_arg         the driver's particle-number argument ("N" or "N_up")
      particles     particles(point, driver_kwargs, N) -> particle count used only to
                    order the queue (cost_hint), or None
      describe      describe(point) -> text naming the point in progress lines
      quantity      "delta" or "eps", the value progress lines print
      label_fields, to_dataframe   for print_attention_summary and the returned frame
      common_kwargs extra driver arguments shared by every task (e.g. Rs)
      point_methods optional, one methods selection per point in place of
                    `methods`, so different points can take different methods in
                    one sweep, on one worker pool.
      record_args   {driver argument: value assumed for records without it}: driver
                    arguments the records carry that tell records of one point and
                    method apart (the Jastrow form, say). A cached record matches a
                    task only with the runner's value, and the returned frame keeps
                    only records with their method's runner value.

    A skipped point is always printed: a dropped point is a warning, not progress.
    Returns to_dataframe of every cached record."""
    points = list(points)
    if point_methods is None:
        methods = _resolve_methods(methods, "sweep methods")
        per_point = [methods] * len(points)
    else:
        if len(point_methods) != len(points):
            raise ValueError(f"point_methods has {len(point_methods)} entries for "
                             f"{len(points)} points")
        per_point = [_resolve_methods(m, "sweep methods") for m in point_methods]
        methods = _resolve_methods([m for ms in per_point for m in ms], "sweep methods")
    missing = [m for m in methods if m not in runners]
    if missing:
        raise ValueError(f"this sweep has no runner for method(s) {missing}; "
                         f"it supports {sorted(runners)}.")
    if "dmc" in methods and (runners["dmc"][1] or {}).get("pair_propagator"):
        raise ValueError("dmc_kwargs asks for pair_propagator=True: use method 'dmc_pp' "
                         "for the pair-product step (its records are kept apart from 'dmc').")
    results = _load_json_cache(save_path)
    save = _json_cache_saver(results, save_path)
    t_start = time.time()

    def runner_value_matches(r):
        m = record_method(r)
        if m not in runners:
            return True
        kw = runners[m][1] or {}
        return all(r.get(k, d) == kw.get(k, d) for k, d in (record_args or {}).items())

    def reporters(method, point):
        def on_result(r):
            if not verbose:
                return
            if method == "vmc":
                value = f"{quantity}={r[quantity]:.5f} +/- {r['err']:.5f}"
            elif method == "dmc_pp":
                value = (f"{quantity}_DMC(pair)={r[quantity + '_dmc']:.5f} +/- {r['err_dmc']:.5f}  "
                         f"(VMC={r[quantity + '_vmc']:.5f}, {len(r['tau_list'])} tau points, "
                         f"chi2_red={r['tau_fit_chi2_reduced']})")
            else:
                value = (f"{quantity}_DMC={r[quantity + '_dmc']:.5f} +/- {r['err_dmc']:.5f}  "
                         f"(VMC={r[quantity + '_vmc']:.5f}, {len(r['tau_list'])} tau points, "
                         f"chi2_red={r['tau_fit_chi2_reduced']})")
            print(f"[{method}] {describe(point)}  {_format_geometry(r)}  N={r['N']}  {value}  "
                  f"[elapsed {time.time() - t_start:.0f}s]")

        def on_skip(e):
            print(f"[{method}] {describe(point)}  SKIPPED: {e}")
        return on_result, on_skip

    tasks = []
    for point, point_meths in zip(points, per_point):
        seed = point_seed(seed_base, *point.values())
        for method in point_meths:
            fn, kw, N = runners[method]
            if any(record_method(r) == method and runner_value_matches(r)
                   and all(_same_value(r.get(k), v) for k, v in point.items()) for r in results):
                continue
            on_result, on_skip = reporters(method, point)
            tasks.append(SweepTask(
                fn, {**point, n_arg: N, "seed": seed, **(common_kwargs or {}), **kw},
                key=(*point.values(), method),
                cost_hint=cost_hint(method, particles(point, kw, N)),
                on_result=on_result, on_skip=on_skip))

    run_sweep_tasks(tasks, results, save, parallel=parallel, threads_per_worker=threads_per_worker,
                    skip_on_error=skip_on_error, verbose=verbose)
    print_attention_summary(results, label_fields=label_fields)
    return to_dataframe([r for r in results if runner_value_matches(r)])
