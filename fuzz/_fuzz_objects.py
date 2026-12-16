"""Build Python and NumPy objects from fuzzer input.

Shared by the fuzz targets in this directory. Every object is built from
known types, so the harnesses never unpickle data that the fuzzer controls
directly.
"""

import datetime
import decimal
import fractions

import numpy as np

MAX_DEPTH = 3
MAX_ITEMS = 4
MAX_DIM = 4
MAX_RANK = 3

_SIMPLE_DTYPES = (
    np.float64,
    np.float32,
    np.float16,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.bool_,
    np.complex64,
    np.complex128,
)

_STRUCTURED = np.dtype([("a", "<i4"), ("b", ">f8"), ("c", "S3")])


def _shape(fdp):
    rank = fdp.ConsumeIntInRange(0, MAX_RANK)
    return tuple(fdp.ConsumeIntInRange(0, MAX_DIM) for _ in range(rank))


def make_array(fdp):
    """Return an array of a fuzzer-chosen dtype, shape, byte order and layout."""
    kind = fdp.ConsumeIntInRange(0, 6)
    shape = _shape(fdp)
    size = int(np.prod(shape, dtype=np.int64))
    if kind <= 2:
        dtype = np.dtype(
            _SIMPLE_DTYPES[fdp.ConsumeIntInRange(0, len(_SIMPLE_DTYPES) - 1)]
        )
        raw = fdp.ConsumeBytes(size * dtype.itemsize)
        raw = raw.ljust(size * dtype.itemsize, b"\0")
        array = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        if fdp.ConsumeBool() and dtype.itemsize > 1:
            # Non-native byte order exercises the byte-swapping paths.
            array = array.astype(dtype.newbyteorder())
    elif kind == 3:
        array = np.array(
            [fdp.ConsumeUnicodeNoSurrogates(4) for _ in range(size)], dtype="U4"
        ).reshape(shape)
    elif kind == 4:
        array = np.empty(size, dtype=object)
        for i in range(size):
            array[i] = make_scalar(fdp)
        array = array.reshape(shape)
    elif kind == 5:
        array = np.zeros(size, dtype=_STRUCTURED).reshape(shape)
        if size:
            array.flat[0] = (fdp.ConsumeInt(4), fdp.ConsumeRegularFloat(), b"ab")
    else:
        start = np.datetime64("2000-01-01")
        array = (
            start
            + np.arange(size).astype("timedelta64[D]") * fdp.ConsumeIntInRange(0, 50)
        ).reshape(shape)
    layout = fdp.ConsumeIntInRange(0, 2)
    if layout == 1 and array.ndim >= 2:
        array = np.asfortranarray(array)
    elif layout == 2 and array.ndim >= 1 and array.shape[0] > 1:
        array = array[::2]  # non-contiguous view
    return array


def make_scalar(fdp):
    choice = fdp.ConsumeIntInRange(0, 9)
    if choice == 0:
        return None
    if choice == 1:
        return fdp.ConsumeBool()
    if choice == 2:
        return fdp.ConsumeInt(fdp.ConsumeIntInRange(1, 16))
    if choice == 3:
        return fdp.ConsumeRegularFloat()
    if choice == 4:
        return fdp.ConsumeUnicodeNoSurrogates(8)
    if choice == 5:
        return fdp.ConsumeBytes(8)
    if choice == 6:
        return complex(fdp.ConsumeRegularFloat(), fdp.ConsumeRegularFloat())
    if choice == 7:
        return decimal.Decimal(fdp.ConsumeIntInRange(-1000, 1000)) / 7
    if choice == 8:
        return fractions.Fraction(
            fdp.ConsumeIntInRange(-50, 50), fdp.ConsumeIntInRange(1, 9)
        )
    return datetime.date(2000, 1, 1) + datetime.timedelta(
        days=fdp.ConsumeIntInRange(0, 9999)
    )


def make_object(fdp, depth=0):
    """Return a nested container mixing scalars and arrays."""
    if depth >= MAX_DEPTH:
        return make_scalar(fdp)
    choice = fdp.ConsumeIntInRange(0, 7)
    count = fdp.ConsumeIntInRange(0, MAX_ITEMS)
    if choice == 0:
        return make_array(fdp)
    if choice == 1:
        return [make_object(fdp, depth + 1) for _ in range(count)]
    if choice == 2:
        return tuple(make_object(fdp, depth + 1) for _ in range(count))
    if choice == 3:
        return {make_scalar_key(fdp): make_object(fdp, depth + 1) for _ in range(count)}
    if choice == 4:
        return {make_scalar_key(fdp) for _ in range(count)}
    if choice == 5:
        return frozenset(make_scalar_key(fdp) for _ in range(count))
    if choice == 6:
        array = make_array(fdp)
        # Several references to one array, so memoization is exercised.
        return [array, array, {"same": array}]
    return make_scalar(fdp)


def make_scalar_key(fdp):
    """Return a hashable scalar; mixed types make set ordering non-trivial."""
    choice = fdp.ConsumeIntInRange(0, 4)
    if choice == 0:
        return fdp.ConsumeIntInRange(-100, 100)
    if choice == 1:
        return fdp.ConsumeUnicodeNoSurrogates(4)
    if choice == 2:
        return fdp.ConsumeBytes(3)
    if choice == 3:
        return (fdp.ConsumeIntInRange(0, 3), fdp.ConsumeUnicodeNoSurrogates(2))
    return None


def assert_same(a, b):
    """Check that ``b`` is an equal copy of ``a``."""
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray), (type(a), type(b))
        assert a.shape == b.shape, (a.shape, b.shape)
        # joblib.load converts arrays to native byte order, so only the byte
        # order may differ.
        native = a.dtype.newbyteorder("=")
        assert native == b.dtype.newbyteorder("="), (a.dtype, b.dtype)
        if a.dtype.hasobject:
            for x, y in zip(a.ravel(), b.ravel()):
                assert_same(x, y)
        else:
            assert a.astype(native).tobytes() == b.astype(native).tobytes()
        return
    if isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
        return
    if isinstance(a, dict):
        assert type(b) is dict and a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
        return
    if isinstance(a, float) and a != a:
        assert isinstance(b, float) and b != b
        return
    if isinstance(a, complex) and (a != a):
        assert isinstance(b, complex)
        return
    assert a == b, (a, b)
