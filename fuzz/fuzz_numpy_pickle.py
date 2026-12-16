"""Fuzz joblib.dump and joblib.load round trips.

Objects are built from fuzzer input (see _fuzz_objects.py) and written with a
fuzzer-chosen compressor, compression level, pickle protocol and target (file
name or file object), then read back, optionally memory-mapped, and compared.
Only files written by joblib.dump in the same run are loaded.

The legacy zlib framing in numpy_pickle_compat is also exercised, through
write_zfile/read_zfile round trips and read_zfile on raw input, which only
decompresses and never unpickles.
"""

import io
import os
import pickle
import sys
import tempfile
import zlib

import atheris

with atheris.instrument_imports():
    from _fuzz_objects import assert_same, make_object

    import joblib
    from joblib import numpy_pickle_compat, numpy_pickle_utils

_COMPRESS = (
    0,
    1,
    3,
    9,
    True,
    "zlib",
    ("zlib", 1),
    ("gzip", 3),
    ("bz2", 1),
    ("lzma", 1),
    ("xz", 1),
    ("lz4", 1),
)
_MMAP = (None, "r", "r+", "c")
_TMP = tempfile.mkdtemp(prefix="joblib_fuzz_")


def _round_trip(fdp):
    obj = make_object(fdp)
    compress = _COMPRESS[fdp.ConsumeIntInRange(0, len(_COMPRESS) - 1)]
    protocol = fdp.ConsumeIntInRange(2, pickle.HIGHEST_PROTOCOL)
    use_file_object = fdp.ConsumeBool()
    mmap_mode = _MMAP[fdp.ConsumeIntInRange(0, len(_MMAP) - 1)]
    path = os.path.join(_TMP, "obj.pkl")

    try:
        if use_file_object:
            buf = io.BytesIO()
            joblib.dump(obj, buf, compress=compress, protocol=protocol)
            buf.seek(0)
            loaded = joblib.load(buf)
        else:
            joblib.dump(obj, path, compress=compress, protocol=protocol)
            loaded = joblib.load(path, mmap_mode=mmap_mode)
    except ValueError as exc:
        # lz4 is optional, and some compress/protocol combinations are rejected.
        if "lz4" in str(exc).lower() or "compress" in str(exc).lower():
            return
        raise
    assert_same(obj, loaded)
    # Anything loaded, memory-mapped or not, must be dumpable again.
    joblib.dump(loaded, io.BytesIO())


def _zfile(fdp):
    data = fdp.ConsumeBytes(fdp.ConsumeIntInRange(0, 4096))
    level = fdp.ConsumeIntInRange(0, 9)
    buf = io.BytesIO()
    numpy_pickle_compat.write_zfile(buf, data, compress=level)
    buf.seek(0)
    assert numpy_pickle_compat.read_zfile(buf) == data

    # A z-file with a bounded declared length (the length sizes zlib's output
    # buffer, so an unbounded one only measures allocation) and a body that is
    # either corrupted zlib data or arbitrary bytes.
    declared = fdp.ConsumeIntInRange(0, 1 << 16)
    body = zlib.compress(fdp.ConsumeBytes(fdp.ConsumeIntInRange(0, 1024)))
    if fdp.ConsumeBool() and body:
        pos = fdp.ConsumeIntInRange(0, len(body) - 1)
        body = body[:pos] + bytes([fdp.ConsumeInt(1) & 0xFF]) + body[pos + 1 :]
    elif fdp.ConsumeBool():
        body = fdp.ConsumeBytes(fdp.ConsumeIntInRange(0, 1024))
    header = numpy_pickle_compat._ZFILE_PREFIX + numpy_pickle_compat.asbytes(
        numpy_pickle_compat.hex_str(declared).ljust(numpy_pickle_compat._MAX_LEN)
    )
    if fdp.ConsumeBool():
        header += b" "  # the wider header written by old Python 2 versions
    try:
        numpy_pickle_compat.read_zfile(io.BytesIO(header + body))
    except (AssertionError, zlib.error):
        # A length mismatch is reported with an assert; corrupt data with
        # zlib.error.
        pass


def _detect(fdp):
    raw = fdp.ConsumeBytes(fdp.ConsumeIntInRange(0, 16))
    numpy_pickle_utils._detect_compressor(io.BytesIO(raw))


def TestOneInput(data):
    fdp = atheris.FuzzedDataProvider(data)
    target = fdp.ConsumeIntInRange(0, 5)
    if target <= 3:
        _round_trip(fdp)
    elif target == 4:
        _zfile(fdp)
    else:
        _detect(fdp)


def main():
    atheris.instrument_all()
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
