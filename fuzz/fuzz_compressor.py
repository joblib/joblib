"""Fuzz joblib's own zlib and gzip file objects.

BinaryZlibFile and BinaryGzipFile are implemented in joblib/compressor.py
rather than taken from the standard library. This target writes fuzzer data
through them in fuzzer-sized chunks, then reads it back with a fuzzer-chosen
sequence of read, readinto, seek and tell calls and checks the result against
an in-memory copy. It also reads arbitrary bytes as a compressed stream; no
unpickling is involved.
"""

import io
import sys
import zlib

import atheris

with atheris.instrument_imports():
    from joblib import compressor

_CLASSES = (compressor.BinaryZlibFile, compressor.BinaryGzipFile)


def _write_then_read(fdp):
    cls = _CLASSES[fdp.ConsumeIntInRange(0, 1)]
    level = fdp.ConsumeIntInRange(1, 9)
    payload = fdp.ConsumeBytes(fdp.ConsumeIntInRange(0, 1 << 14))

    buf = io.BytesIO()
    with cls(buf, mode="wb", compresslevel=level) as out:
        pos = 0
        while pos < len(payload):
            step = fdp.ConsumeIntInRange(1, 4096)
            written = out.write(payload[pos : pos + step])
            assert written == len(payload[pos : pos + step])
            pos += step
        assert out.tell() == len(payload)

    buf.seek(0)
    with cls(buf, mode="rb") as inp:
        assert inp.readable() and inp.seekable() and not inp.writable()
        offset = 0
        for _ in range(fdp.ConsumeIntInRange(0, 16)):
            op = fdp.ConsumeIntInRange(0, 4)
            if op == 0:
                size = fdp.ConsumeIntInRange(-1, 2048)
                chunk = inp.read(size)
                end = len(payload) if size < 0 else min(len(payload), offset + size)
                assert chunk == payload[offset:end]
                offset = end
            elif op == 1:
                target = bytearray(fdp.ConsumeIntInRange(0, 2048))
                n = inp.readinto(target)
                assert bytes(target[:n]) == payload[offset : offset + n]
                offset += n
            elif op in (2, 3):
                # Seeking is emulated: positions past the end stop at the end,
                # and positions before the start rewind to the start.
                whence = fdp.ConsumeIntInRange(0, 2)
                delta = fdp.ConsumeIntInRange(-64, len(payload) + 64)
                base = (0, offset, len(payload))[whence]
                expected = max(0, min(base + delta, len(payload)))
                offset = inp.seek(delta, whence)
                assert offset == expected, (offset, expected)
            else:
                assert inp.tell() == offset
        assert inp.read() == payload[offset:]
    assert inp.closed


def _read_raw(fdp):
    cls = _CLASSES[fdp.ConsumeIntInRange(0, 1)]
    raw = fdp.ConsumeBytes(fdp.ConsumeIntInRange(0, 1 << 14))
    try:
        with cls(io.BytesIO(raw), mode="rb") as inp:
            inp.read(fdp.ConsumeIntInRange(-1, 1 << 16))
            inp.seek(fdp.ConsumeIntInRange(0, 1 << 16))
    except (EOFError, OSError, zlib.error):
        pass


def _bad_arguments(fdp):
    choice = fdp.ConsumeIntInRange(0, 2)
    try:
        if choice == 0:
            compressor.BinaryZlibFile(
                io.BytesIO(), mode=fdp.ConsumeUnicodeNoSurrogates(3)
            )
        elif choice == 1:
            compressor.BinaryZlibFile(
                io.BytesIO(), mode="wb", compresslevel=fdp.ConsumeIntInRange(-5, 20)
            )
        else:
            compressor.register_compressor(
                fdp.ConsumeUnicodeNoSurrogates(4), object(), force=fdp.ConsumeBool()
            )
    except (ValueError, TypeError):
        pass


def TestOneInput(data):
    fdp = atheris.FuzzedDataProvider(data)
    target = fdp.ConsumeIntInRange(0, 5)
    if target <= 2:
        _write_then_read(fdp)
    elif target <= 4:
        _read_raw(fdp)
    else:
        _bad_arguments(fdp)


def main():
    atheris.instrument_all()
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
