# Fuzz targets

These [Atheris](https://github.com/google/atheris) targets are run continuously
by [OSS-Fuzz](https://github.com/google/oss-fuzz/tree/master/projects/joblib),
whose build compiles every `fuzz_*.py` file found in the joblib checkout.

| Target | What it exercises |
| --- | --- |
| `fuzz_numpy_pickle.py` | `joblib.dump`/`joblib.load` round trips of generated arrays and containers with every compressor, pickle protocol, file names and file objects, and `mmap_mode`; the legacy z-file framing in `numpy_pickle_compat` |
| `fuzz_compressor.py` | `BinaryZlibFile` and `BinaryGzipFile`: chunked writes, then reads, `readinto`, emulated seeks and `tell` checked against an in-memory copy; reads of arbitrary compressed streams |
| `fuzz_hashing.py` | `joblib.hash`: determinism, equal hashes for deep copies, `coerce_mmap` |
| `fuzz_memory.py` | `Memory` caching with different store options, `call_and_shelve`, `reduce_size`, cache expiry; `func_inspect.filter_args` and `format_signature`; `disk.memstr_to_bytes` |
| `fuzz_parallel.py` | `Parallel` with the sequential and threading backends: batching, `pre_dispatch`, every `return_as`, nesting, `parallel_config`, error propagation |

`_fuzz_objects.py` builds the arrays and containers shared by these targets.
The targets only load data that joblib wrote in the same run: loading a
crafted pickle is out of scope (see `SECURITY.md`).

To run one locally:

```
pip install atheris
pip install -e .
cd fuzz
python fuzz_compressor.py -max_total_time=60
```
