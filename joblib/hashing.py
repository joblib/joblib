"""
Fast cryptographic hash of Python objects, with a special case for fast
hashing of numpy arrays.
"""

# Author: Gael Varoquaux <gael dot varoquaux at normalesup dot org>
# Copyright (c) 2009 Gael Varoquaux
# License: BSD Style, 3 clauses.

import decimal
import hashlib
import io
import pickle
import sys
import types

Pickler = pickle._Pickler


class _ConsistentSet(object):
    """Class used to ensure the hash of Sets is preserved
    whatever the order of its items.
    """

    def __init__(self, set_sequence):
        seq_type = type(set_sequence)
        if seq_type is not set:
            self.type = seq_type
        # Forces order of elements in set to ensure consistent hash.
        try:
            # Trying first to order the set assuming the type of elements is
            # consistent and orderable.
            # This fails on python 3 when elements are unorderable
            # but we keep it in a try as it's faster.
            self._sequence = sorted(set_sequence)
        except (TypeError, decimal.InvalidOperation):
            # If elements are unorderable, sorting them using their hash.
            # This is slower but works in any case.
            self._sequence = sorted((hash(e) for e in set_sequence))


class _MyHash(object):
    """Class used to hash objects that won't normally pickle"""

    def __init__(self, *args):
        self.args = args


class Hasher(Pickler):
    """A subclass of pickler, to do cryptographic hashing, rather than
    pickling. This is used to produce a unique hash of the given
    Python object that is not necessarily cryptographically secure.
    """

    def __init__(self, hash_name="md5"):
        self.stream = io.BytesIO()
        # By default we want a pickle protocol that only changes with
        # the major python version and not the minor one
        protocol = 3
        Pickler.__init__(self, self.stream, protocol=protocol)
        # Initialise the hash obj
        self._hash = hashlib.new(hash_name, usedforsecurity=False)

    def hash(self, obj, return_digest=True):
        try:
            self.dump(obj)
        except pickle.PicklingError as e:
            e.args += ("PicklingError while hashing %r: %r" % (obj, e),)
            raise
        dumps = self.stream.getvalue()
        self._hash.update(dumps)
        if return_digest:
            return self._hash.hexdigest()

    def save(self, obj):
        if isinstance(obj, (types.MethodType, types.BuiltinMethodType)):
            # the Pickler cannot pickle instance methods; here we decompose
            # them into components that make them uniquely identifiable
            if hasattr(obj, "__func__"):
                func_name = obj.__func__.__name__
            else:
                func_name = obj.__name__
            inst = obj.__self__
            if type(inst) is type(pickle):
                obj = _MyHash(func_name, inst.__name__)
            elif inst is None:
                # type(None) or type(module) do not pickle
                obj = _MyHash(func_name, inst)
            else:
                cls = obj.__self__.__class__
                obj = _MyHash(func_name, inst, cls)
        Pickler.save(self, obj)

    def memoize(self, obj):
        # We want hashing to be sensitive to value instead of reference.
        # For example we want ['aa', 'aa'] and ['aa', 'aaZ'[:2]]
        # to hash to the same value and that's why we disable memoization
        # for strings
        if isinstance(obj, (bytes, str)):
            return
        Pickler.memoize(self, obj)

    # The dispatch table of the pickler is not accessible in Python
    # 3, as these lines are only bugware for IPython, we skip them.
    def save_global(self, obj, name=None):
        # We have to override this method in order to deal with objects
        # defined interactively in IPython that are not injected in
        # __main__
        try:
            Pickler.save_global(self, obj, name=name)
        except pickle.PicklingError:
            Pickler.save_global(self, obj, name=name)
            module = getattr(obj, "__module__", None)
            if module == "__main__":
                my_name = name
                if my_name is None:
                    my_name = obj.__name__
                mod = sys.modules[module]
                if not hasattr(mod, my_name):
                    # IPython doesn't inject the variables define
                    # interactively in __main__
                    setattr(mod, my_name, obj)

    dispatch = Pickler.dispatch.copy()
    # builtin
    dispatch[type(len)] = save_global

    # We use *args in _batch_setitems signature because _batch_setitems has an
    # additional 'obj' argument in Python 3.14
    def _batch_setitems(self, items, *args):
        # forces order of keys in dict to ensure consistent hash.
        try:
            # Trying first to compare dict assuming the type of keys is
            # consistent and orderable.
            # This fails on python 3 when keys are unorderable
            # but we keep it in a try as it's faster.
            Pickler._batch_setitems(self, iter(sorted(items)), *args)
        except TypeError:
            # If keys are unorderable, sorting them using their hash. This is
            # slower but works in any case.
            Pickler._batch_setitems(
                self, iter(sorted((hash(k), v) for k, v in items)), *args
            )

    def save_set(self, set_items):
        # forces order of items in Set to ensure consistent hash
        Pickler.save(self, _ConsistentSet(set_items))

    dispatch[set] = save_set
    dispatch[frozenset] = save_set

    def save_code(self, code):
        """Digest the contents of a code object.
        The fields below mirror CPython's own ``code_hash()``:
        https://github.com/python/cpython/blob/5918085bb6f4a3a48193cacb9bb99b044d4e0452/Objects/codeobject.c#L2608-L2624
        co_localsplusnames is spelled out as varnames/cellvars/freevars. Only the
        position information, co_firstlineno and co_linetable, is deliberately left
        out: joblib compares source *text* and tracks the line number separately,
        so moving a function without editing it must not invalidate its cache. For
        the same reason co_filename is not included, which would key a notebook
        function to the cell number it last ran in.
        """
        obj = _MyHash(
            code.co_name,
            code.co_consts,
            code.co_names,
            code.co_varnames,
            code.co_cellvars,
            code.co_freevars,
            code.co_exceptiontable,
            code.co_argcount,
            code.co_posonlyargcount,
            code.co_kwonlyargcount,
            code.co_flags,
            # co_code de-specializes adaptive bytecode, like _Py_GetBaseCodeUnit
            code.co_code,
        )
        Pickler.save(self, obj)

    dispatch[type(save_code.__code__)] = save_code


class NumpyHasher(Hasher):
    """Special case the hasher for when numpy is loaded."""

    def __init__(self, hash_name="md5", coerce_mmap=False, coerce_mlayout=False):
        """
        Parameters
        ----------
        hash_name: string
            The hash algorithm to be used
        coerce_mmap: boolean
            Make no difference between np.memmap and np.ndarray
            objects.
        coerce_mlayout: boolean
            Make no difference between arrays with different memory layouts
            (same content, but different strides).
        """
        self.coerce_mmap = coerce_mmap
        self.coerce_mlayout = coerce_mlayout
        Hasher.__init__(self, hash_name=hash_name)
        # delayed import of numpy, to avoid tight coupling
        import numpy as np

        self.np = np

    def save(self, obj):
        """Subclass the save method, to hash ndarray subclass, rather
        than pickling them. Off course, this is a total abuse of
        the Pickler class.
        """
        if isinstance(obj, self.np.ndarray):
            if obj.dtype.hasobject:
                if self.coerce_mlayout:
                    # Make obj contiguous to obtain a hash independent from memory
                    # layout. np.ascontiguousarray creates an array with ndim > 0,
                    # so we have to be careful.
                    return Hasher.save(
                        self, self.np.ascontiguousarray(obj) if obj.ndim else obj
                    )
                # By default pickling ignore strides and just saves contiguous flags
                Hasher.save(self, _MyHash(obj.strides))
                return Hasher.save(self, obj)

            # We store the class, to be able to distinguish between
            # Objects with the same binary content, but different
            # classes.
            if self.coerce_mmap and isinstance(obj, self.np.memmap):
                # We don't make the difference between memmap and
                # normal ndarrays, to be able to reload previously
                # computed results with memmap.
                klass = self.np.ndarray
            else:
                klass = obj.__class__

            if obj.nbytes:
                # 0d arrays need to be flattened because viewing them as bytes
                # raises a ValueError exception.
                data = obj if obj.ndim else obj.flatten()

                # When coerce_mlayout is False we can reorder axes to try to make
                # data C contiguous
                if not self.coerce_mlayout:
                    # First makes strides positive
                    data = data[
                        tuple(
                            slice(None, None, -1 if s < 0 else 1) for s in data.strides
                        )
                    ]
                    # Then reorder axes by decreasing strides
                    order = sorted(
                        range(data.ndim), key=lambda i: data.strides[i], reverse=True
                    )
                    data = data.transpose(order)

                # memoryview is not supported for some dtypes, e.g. datetime64, see
                # https://github.com/numpy/numpy/issues/4983. The
                # workaround is to view the array as bytes before
                # taking the memoryview.
                if data.flags.c_contiguous:
                    self._hash.update(memoryview(data.view(self.np.uint8)))
                else:
                    # If data is not C contiguous we hash it chunk by chunk
                    for chunk in self.np.nditer(
                        data,
                        flags=["external_loop", "buffered", "zerosize_ok"],
                        op_flags=[["readonly", "contig"]],
                        order="C",
                        buffersize=max(1, (1 << 20) // data.itemsize),  # ~1MB chunks
                    ):
                        self._hash.update(memoryview(chunk.view(self.np.uint8)))

            # We also return the dtype and the shape, to distinguish
            # different views on the same data with different dtypes.
            # The object will be pickled by the pickler hashed at the end.
            if self.coerce_mlayout:
                obj = _MyHash(klass, obj.dtype, obj.shape)
            else:
                obj = _MyHash(klass, obj.dtype, obj.shape, obj.strides)
        elif isinstance(obj, self.np.dtype):
            # numpy.dtype consistent hashing is tricky to get right. This comes
            # from the fact that atomic np.dtype objects are interned:
            # ``np.dtype('f4') is np.dtype('f4')``. The situation is
            # complicated by the fact that this interning does not resist a
            # simple pickle.load/dump roundtrip:
            # ``pickle.loads(pickle.dumps(np.dtype('f4'))) is not
            # np.dtype('f4') Because pickle relies on memoization during
            # pickling, it is easy to
            # produce different hashes for seemingly identical objects, such as
            # ``[np.dtype('f4'), np.dtype('f4')]``
            # and ``[np.dtype('f4'), pickle.loads(pickle.dumps('f4'))]``.
            # To prevent memoization from interfering with hashing, we isolate
            # the serialization (and thus the pickle memoization) of each dtype
            # using each time a different ``pickle.dumps`` call unrelated to
            # the current Hasher instance.
            obj = _MyHash(obj.__class__, pickle.dumps(obj))
        Hasher.save(self, obj)


def hash(obj, hash_name="md5", coerce_mmap=False, coerce_mlayout=False):
    """Quick calculation of a hash to identify uniquely Python objects
    containing numpy arrays.

    Parameters
    ----------
    hash_name: 'md5' or 'sha1'
        Hashing algorithm used. sha1 is supposedly safer, but md5 is
        faster.
    coerce_mmap: boolean
        Make no difference between np.memmap and np.ndarray
    coerce_mlayout: boolean
        Make no difference between arrays with different memory layouts
        (same content, but different strides).
    """
    valid_hash_names = ("md5", "sha1")
    if hash_name not in valid_hash_names:
        raise ValueError(
            "Valid options for 'hash_name' are {}. Got hash_name={!r} instead.".format(
                valid_hash_names, hash_name
            )
        )
    if "numpy" in sys.modules:
        hasher = NumpyHasher(
            hash_name=hash_name,
            coerce_mmap=coerce_mmap,
            coerce_mlayout=coerce_mlayout,
        )
    else:
        hasher = Hasher(hash_name=hash_name)
    return hasher.hash(obj)
