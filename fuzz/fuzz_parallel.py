"""Fuzz joblib.Parallel scheduling with in-process backends.

Runs fuzzer-sized batches of tasks through the sequential and threading
backends with fuzzer-chosen n_jobs, batch_size, pre_dispatch, return_as and
nesting, inside and outside parallel_config, and checks that results come
back complete (and in order where the API promises it) and that an exception
raised by one task is propagated. Process-based backends are left out so a
run stays inside one process.
"""

import sys

import atheris

with atheris.instrument_imports():
    import joblib
    from joblib import parallel

_BACKENDS = ("sequential", "threading")
_RETURN_AS = ("list", "generator", "generator_unordered")


class _TaskError(Exception):
    pass


def _task(i, fail_at):
    if i == fail_at:
        raise _TaskError(i)
    return i * i


def _nested(i):
    return sum(
        joblib.Parallel(n_jobs=1)(joblib.delayed(_task)(j, -1) for j in range(i % 3))
    )


def _run(fdp):
    n_tasks = fdp.ConsumeIntInRange(0, 40)
    fail_at = fdp.ConsumeIntInRange(-1, n_tasks) if fdp.ConsumeBool() else -1
    backend = _BACKENDS[fdp.ConsumeIntInRange(0, 1)]
    return_as = _RETURN_AS[fdp.ConsumeIntInRange(0, 2)]
    n_jobs = (1, 2, 3, -1, None)[fdp.ConsumeIntInRange(0, 4)]
    batch_size = "auto" if fdp.ConsumeBool() else fdp.ConsumeIntInRange(1, 8)
    pre_dispatch = ("2 * n_jobs", "all", "n_jobs", 3)[fdp.ConsumeIntInRange(0, 3)]
    nested = fdp.ConsumeBool()

    func = _nested if nested else _task
    calls = (
        joblib.delayed(func)(i) if nested else joblib.delayed(func)(i, fail_at)
        for i in range(n_tasks)
    )
    expected = [_nested(i) for i in range(n_tasks)] if nested else None
    if not nested:
        expected = [i * i for i in range(n_tasks)]

    def execute(p):
        try:
            out = p(calls)
            if return_as != "list":
                out = list(out)
        except _TaskError:
            assert not nested and 0 <= fail_at < n_tasks
            return
        assert nested or not (0 <= fail_at < n_tasks), "task error was swallowed"
        if return_as == "generator_unordered":
            assert sorted(out) == sorted(expected)
        else:
            assert out == expected, (out, expected)

    kwargs = dict(
        n_jobs=n_jobs,
        batch_size=batch_size,
        pre_dispatch=pre_dispatch,
        return_as=return_as,
        verbose=0,
    )
    if fdp.ConsumeBool():
        with joblib.parallel_config(backend=backend):
            execute(joblib.Parallel(**kwargs))
    elif fdp.ConsumeBool():
        with joblib.Parallel(backend=backend, **kwargs) as p:
            execute(p)
    else:
        execute(joblib.Parallel(backend=backend, **kwargs))


def _config(fdp):
    try:
        joblib.effective_n_jobs(fdp.ConsumeIntInRange(-4, 8))
    except ValueError:
        # n_jobs == 0 has no meaning.
        pass
    try:
        joblib.Parallel(
            n_jobs=fdp.ConsumeIntInRange(-3, 3),
            batch_size=fdp.ConsumeIntInRange(-2, 2),
            return_as=fdp.ConsumeUnicodeNoSurrogates(5),
        )
    except (ValueError, TypeError):
        pass
    parallel.cpu_count(only_physical_cores=fdp.ConsumeBool())


def TestOneInput(data):
    fdp = atheris.FuzzedDataProvider(data)
    if fdp.ConsumeIntInRange(0, 4):
        _run(fdp)
    else:
        _config(fdp)


def main():
    atheris.instrument_all()
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
