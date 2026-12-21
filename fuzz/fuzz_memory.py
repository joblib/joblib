"""Fuzz joblib.Memory and the function inspection helpers it relies on.

A cached function is called with fuzzer-built arguments under a fuzzer-chosen
store configuration (compression, mmap_mode, ignored arguments, cache
validation callback), and the second call must come from the cache with an
equal result. The target then exercises call_and_shelve, check_call_in_cache,
reduce_size and clear. It also drives func_inspect.filter_args,
format_signature and get_func_name with fuzzer-chosen arguments for functions
with positional-only, keyword-only, variadic and default parameters, and
disk.memstr_to_bytes on arbitrary strings.
"""

import functools
import shutil
import sys
import tempfile
import warnings

import atheris

with atheris.instrument_imports():
    from _fuzz_objects import assert_same, make_object, make_scalar

    import joblib
    from joblib import disk, func_inspect, memory

_TMP = tempfile.mkdtemp(prefix="joblib_fuzz_memory_")
_CALLS = []


def _cached_target(a, b=None, *args, c=0, **kwargs):
    _CALLS.append(1)
    return [a, b, list(args), c, kwargs]


def _positional_only(a, b, /, c=1):
    return a


def _keyword_only(*, x, y=2):
    return x


def _variadic(*args, **kwargs):
    return args


class _Holder:
    def method(self, a, b=3):
        return a

    @staticmethod
    def static(a):
        return a


_INSPECTED = (
    _cached_target,
    _positional_only,
    _keyword_only,
    _variadic,
    _Holder().method,
    _Holder.static,
    functools.partial(_cached_target, 1),
    lambda q, r=0: q,
    len,
)
_COMPRESS = (False, True, 1, ("zlib", 3), ("gzip", 1), ("bz2", 1), ("lzma", 1))
_MMAP = (None, "r", "c")


def _cache(fdp):
    location = tempfile.mkdtemp(dir=_TMP)
    try:
        mem = joblib.Memory(
            location=location,
            compress=_COMPRESS[fdp.ConsumeIntInRange(0, len(_COMPRESS) - 1)],
            mmap_mode=_MMAP[fdp.ConsumeIntInRange(0, len(_MMAP) - 1)],
            verbose=0,
        )
        ignore = [name for name in ("b", "c") if fdp.ConsumeBool()]
        validate = None
        lifetime = fdp.ConsumeIntInRange(0, 3600)
        if fdp.ConsumeBool():
            validate = joblib.expires_after(seconds=lifetime)
        cached = mem.cache(
            _cached_target, ignore=ignore, cache_validation_callback=validate
        )

        a = make_object(fdp)
        b = make_scalar(fdp)
        extra = [make_scalar(fdp) for _ in range(fdp.ConsumeIntInRange(0, 2))]
        kwargs = {
            "k%d" % i: make_scalar(fdp) for i in range(fdp.ConsumeIntInRange(0, 2))
        }

        del _CALLS[:]
        first = cached(a, b, *extra, c=1, **kwargs)
        second = cached(a, b, *extra, c=1, **kwargs)
        assert_same(first, second)
        if validate is None or lifetime > 0:
            # With a zero lifetime every cached entry is already expired.
            assert len(_CALLS) == 1, len(_CALLS)
            assert cached.check_call_in_cache(a, b, *extra, c=1, **kwargs)

        shelved = cached.call_and_shelve(a, b, *extra, c=1, **kwargs)
        assert_same(first, shelved.get())
        if fdp.ConsumeBool():
            shelved.clear()

        mem.reduce_size(
            bytes_limit=fdp.ConsumeIntInRange(0, 1 << 20),
            items_limit=fdp.ConsumeIntInRange(0, 4),
        )
        cached.clear(warn=False)
        mem.clear(warn=False)
    finally:
        shutil.rmtree(location, ignore_errors=True)


def _inspect(fdp):
    func = _INSPECTED[fdp.ConsumeIntInRange(0, len(_INSPECTED) - 1)]
    args = [make_scalar(fdp) for _ in range(fdp.ConsumeIntInRange(0, 4))]
    kwargs = {
        ("a", "b", "c", "x", "y", "z")[fdp.ConsumeIntInRange(0, 5)]: make_scalar(fdp)
        for _ in range(fdp.ConsumeIntInRange(0, 3))
    }
    ignore = [
        ("a", "b", "c", "x", "*", "**", "self", "q")[fdp.ConsumeIntInRange(0, 7)]
        for _ in range(fdp.ConsumeIntInRange(0, 2))
    ]
    try:
        func_inspect.filter_args(func, ignore, tuple(args), kwargs)
    except (ValueError, TypeError):
        pass
    func_inspect.get_func_name(func, resolv_alias=fdp.ConsumeBool())
    func_inspect.get_func_code(func)
    try:
        func_inspect.format_signature(func, *args, **kwargs)
    except TypeError:
        pass
    memory._build_func_identifier(func)


def _memstr(fdp):
    try:
        disk.memstr_to_bytes(fdp.ConsumeUnicodeNoSurrogates(8))
    except (ValueError, IndexError):
        pass


@atheris.instrument_func
def TestOneInput(data):
    fdp = atheris.FuzzedDataProvider(data)
    target = fdp.ConsumeIntInRange(0, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if target <= 1:
            _cache(fdp)
        elif target <= 3:
            _inspect(fdp)
        else:
            _memstr(fdp)


def main():
    # Not instrument_all(): it would add module objects to the constants of the
    # cached functions, and joblib hashes those when it cannot find the source,
    # as in the bundled executables that OSS-Fuzz runs.
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
