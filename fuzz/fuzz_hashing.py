"""Fuzz joblib.hash.

joblib.hash is the cache key of joblib.Memory, so it must be deterministic and
must give equal objects equal hashes. This target builds nested objects
(arrays of many dtypes, byte orders and layouts, containers, mixed-type sets
and dict keys, functions, classes and dtypes) and checks that the hash is a
well-formed hex digest, stable across calls, and equal for a deep copy and
for a memory-mapped copy when coerce_mmap is set.
"""

import copy
import functools
import os
import sys
import tempfile

import atheris
import numpy as np

with atheris.instrument_imports():
    from _fuzz_objects import make_array, make_object

    import joblib
    from joblib import hashing

_TMP = tempfile.mkdtemp(prefix="joblib_fuzz_hash_")


class _Point:
    def __init__(self, x):
        self.x = x

    def method(self):
        return self.x


def _module_function(a, b=1):
    return a + b


_EXTRAS = (
    len,
    _module_function,
    functools.partial(_module_function, b=2),
    _Point,
    _Point(1).method,
    np.float32,
    np.dtype("<i8"),
    np.dtype(">f4"),
    np.dtype([("a", "<i4"), ("b", "S2")]),
    Ellipsis,
    slice(1, 5, 2),
    range(3),
    type(None),
)


def _check(obj, fdp):
    name = ("md5", "sha1")[fdp.ConsumeIntInRange(0, 1)]
    first = joblib.hash(obj, hash_name=name)
    assert first == joblib.hash(obj, hash_name=name)
    assert len(first) == (32 if name == "md5" else 40)
    int(first, 16)
    if not _copy_keeps_layout(obj):
        return
    duplicate = copy.deepcopy(obj)
    assert joblib.hash(duplicate, hash_name=name) == first


def _copy_keeps_layout(obj):
    """Whether a deep copy has the same array strides as ``obj``.

    The hash of an array includes its strides, so views and empty arrays can
    legitimately hash differently from a copy of them.
    """
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:
            return all(_copy_keeps_layout(x) for x in obj.ravel())
        return obj.size > 0 and obj.strides == copy.deepcopy(obj).strides
    if isinstance(obj, (list, tuple, set, frozenset)):
        return all(_copy_keeps_layout(x) for x in obj)
    if isinstance(obj, dict):
        return all(_copy_keeps_layout(x) for x in obj.values())
    return True


def _mmap(fdp):
    array = make_array(fdp)
    if array.dtype.hasobject or array.size == 0:
        return
    # A fresh C-ordered copy has the same strides as the loaded memmap.
    array = np.array(array, order="C", copy=True)
    path = os.path.join(_TMP, "array.npy")
    np.save(path, array)
    mapped = np.load(path, mmap_mode="r")
    assert joblib.hash(array, coerce_mmap=True) == joblib.hash(mapped, coerce_mmap=True)
    joblib.hash(mapped)
    del mapped


def TestOneInput(data):
    fdp = atheris.FuzzedDataProvider(data)
    target = fdp.ConsumeIntInRange(0, 5)
    if target <= 2:
        _check(make_object(fdp), fdp)
    elif target == 3:
        extra = _EXTRAS[fdp.ConsumeIntInRange(0, len(_EXTRAS) - 1)]
        _check([extra, make_object(fdp)], fdp)
    elif target == 4:
        _mmap(fdp)
    else:
        try:
            hashing.hash(make_object(fdp), hash_name=fdp.ConsumeUnicodeNoSurrogates(6))
        except ValueError:
            pass


def main():
    atheris.instrument_all()
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
