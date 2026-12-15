import io

import pytest

from joblib.compressor import BinaryZlibFile
from joblib.numpy_pickle_utils import _read_bytes
from joblib.testing import parametrize


@parametrize("filename", ["test", "test"])  # testing str and unicode names
def test_binary_zlib_file(tmpdir, filename):
    """Testing creation of files depending on the type of the filenames."""
    binary_file = BinaryZlibFile(tmpdir.join(filename).strpath, mode="wb")
    binary_file.close()


class ShortReader(io.BytesIO):
    def read(self, size=-1):
        return super().read(size if size < 0 else min(size, 2))


def test_read_bytes_handles_short_reads():
    stream = ShortReader(b"abcdefgh")
    assert _read_bytes(stream, 5) == b"abcde"
    assert stream.read() == b"fgh"


def test_read_bytes_raises_on_truncated_stream():
    with pytest.raises(ValueError, match="expected 5 bytes got 3"):
        _read_bytes(ShortReader(b"abc"), 5)
