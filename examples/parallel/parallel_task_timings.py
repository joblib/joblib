"""
Measure how long tasks wait for a worker
========================================

Six tasks are ready at the same time. Each takes about 50 milliseconds.
Why does the last one finish much later, even with two workers?

We'll measure the wait before each task starts separately from the time
it spends running. Then we'll change how much work :class:`joblib.Parallel`
dispatches up front, keeping the same two workers.
"""

from time import perf_counter, sleep

from joblib import Parallel, delayed

##############################################################################
# Time the work inside the task
# -----------------------------
#
# Use a sleep to stand in for an I/O operation that releases the GIL.
# Both threads use the same clock. Record the finish time in the worker.
# Timing the results as we iterate over them would include the time spent
# waiting for earlier results to be returned in order.


def task(ready):
    start = perf_counter()
    sleep(0.05)
    finish = perf_counter()
    return start - ready, finish - start


##############################################################################
# Start the clock before dispatch
# -------------------------------
#
# All six tasks are available before we call ``Parallel``. Use one timestamp
# for the whole group. Taking the timestamp inside the generator would miss
# the time a task waits before ``Parallel`` requests it from the generator.
# The wait measured here includes pool startup and scheduling overhead.
#
# Use ``batch_size=1`` so each batch contains exactly one task.


def measure(pre_dispatch):
    parallel = Parallel(
        n_jobs=2, backend="threading", batch_size=1, pre_dispatch=pre_dispatch
    )
    ready = perf_counter()
    timings = parallel(delayed(task)(ready) for _ in range(6))

    print(f"pre_dispatch={pre_dispatch}")
    print("Task   Wait (ms)   Run (ms)   Finish (ms)")
    for index, (wait, run) in enumerate(timings, start=1):
        finish = wait + run
        print(f"{index:4} {wait * 1000:11.1f} {run * 1000:10.1f} {finish * 1000:13.1f}")


##############################################################################
# Dispatch one task at a time
# ---------------------------
#
# With ``pre_dispatch=1``, only one task is sent initially. Another is
# dispatched when that task finishes. The second thread has no opportunity
# to overlap its work with the first.

measure(pre_dispatch=1)

##############################################################################
# Keep both workers busy
# ----------------------
#
# Now allow two tasks to be dispatched up front. Look for pairs of tasks
# with similar wait times. The last pair can usually start after about
# 100 ms, while the last task above waits about 250 ms. The time spent
# inside each task stays close to 50 ms in both runs.
#
# The exact timings vary. Before increasing ``n_jobs``, check whether the
# workers you already have are getting enough work. The default
# ``pre_dispatch="2*n_jobs"`` already allows both threads to run here.

measure(pre_dispatch=2)
