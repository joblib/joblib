"""
Test the func_inspect module.
"""

# Author: Gael Varoquaux <gael dot varoquaux at normalesup dot org>
# Copyright (c) 2009 Gael Varoquaux
# License: BSD Style, 3 clauses.

import functools
import inspect
import random
import types

import joblib.func_inspect as func_inspect_module
from joblib.func_inspect import (
    _clean_win_chars,
    filter_args,
    format_signature,
    get_func_code,
    get_func_name,
)
from joblib.memory import Memory
from joblib.test.common import with_numpy
from joblib.testing import fixture, parametrize, raises, warns


###############################################################################
# Module-level functions and fixture, for tests
def f(x, y=0):
    pass


def g(x):
    pass


def h(x, y=0, *args, z=1, **kwargs):
    pass


def i(x=1):
    pass


def j(x, y, **kwargs):
    pass


def k(*args, **kwargs):
    pass


def m1(x, *, y):
    pass


def m2(x, *, y, z=3):
    pass


def n(x=0, /, **kwargs):
    pass


@fixture(scope="module")
def cached_func(tmpdir_factory):
    # Create a Memory object to test decorated functions.
    # We should be careful not to call the decorated functions, so that
    # cache directories are not created in the temp dir.
    cachedir = tmpdir_factory.mktemp("joblib_test_func_inspect")
    mem = Memory(cachedir.strpath)

    @mem.cache
    def cached_func_inner(x):
        return x

    return cached_func_inner


class Klass(object):
    def f(self, x):
        return x


###############################################################################
# Tests


@parametrize(
    "func,args,filtered_args",
    [
        (f, [[], (1,)], {"x": 1, "y": 0}),
        (f, [["x"], (1,)], {"y": 0}),
        (f, [["y"], (0,)], {"x": 0}),
        (f, [["y"], (0,), {"y": 1}], {"x": 0}),
        (f, [["x", "y"], (0,)], {}),
        (f, [[], (0,), {"y": 1}], {"x": 0, "y": 1}),
        (f, [["y"], (), {"x": 2, "y": 1}], {"x": 2}),
        (g, [[], (), {"x": 1}], {"x": 1}),
        (i, [[], (2,)], {"x": 2}),
    ],
)
def test_filter_args(func, args, filtered_args):
    assert filter_args(func, *args) == filtered_args


def test_filter_args_method():
    obj = Klass()
    assert filter_args(obj.f, [], (1,)) == {"x": 1, "self": obj}


def test_filter_args_set_positional_and_keyword():
    with raises(ValueError, match="x was given both as positional and"):
        filter_args(f, [], (1,), dict(x=2))


@parametrize(
    "func,args,filtered_args",
    [
        (h, [[], (1,)], {"x": 1, "y": 0, "z": 1, "*": [], "**": {}}),
        (h, [[], (1, 2, 3, 4)], {"x": 1, "y": 2, "z": 1, "*": [3, 4], "**": {}}),
        (h, [[], (1,), {"ee": 2}], {"x": 1, "y": 0, "z": 1, "*": [], "**": {"ee": 2}}),
        (h, [["*"], (1, 2, 25), {"ee": 2}], {"x": 1, "y": 2, "z": 1, "**": {"ee": 2}}),
    ],
)
def test_filter_varargs(func, args, filtered_args):
    assert filter_args(func, *args) == filtered_args


@parametrize(
    "func,args,filtered_args",
    [
        (k, [[], (1, 2), {"ee": 2}], {"*": [1, 2], "**": {"ee": 2}}),
        (k, [[], (3, 4)], {"*": [3, 4], "**": {}}),
        (k, [[], (), {"*": 0, "**": 1}], {"*": [], "**": {"*": 0, "**": 1}}),
        (m1, [[], (1,), {"y": 2}], {"x": 1, "y": 2}),
        (m2, [[], (1,), {"y": 2}], {"x": 1, "y": 2, "z": 3}),
        (n, [[], (), {"x": 1}], {"x": 0, "**": {"x": 1}}),
    ],
)
def test_filter_kwargs(func, args, filtered_args):
    assert filter_args(func, *args) == filtered_args


def test_filter_unknown_kwarg():
    with raises(ValueError, match="Too many keyword arguments"):
        filter_args(f, [], (1, 2), {"z": 3})


def test_filter_args_2():
    assert filter_args(j, [], (1, 2), {"ee": 2}) == {"x": 1, "y": 2, "**": {"ee": 2}}

    ff = functools.partial(f, 1)
    # filter_args has to special-case partial
    with warns(UserWarning, match="Cannot inspect object"):
        assert filter_args(ff, [], (1,)) == {"*": [1], "**": {}}
        assert filter_args(ff, ["y"], (1,)) == {"*": [1], "**": {}}


@parametrize("func,funcname", [(f, "f"), (g, "g"), (cached_func, "cached_func")])
def test_func_name(func, funcname):
    # Check that we are not confused by decoration
    # here testcase 'cached_func' is the function itself
    assert get_func_name(func)[1] == funcname


def test_func_name_on_inner_func(cached_func):
    # Check that we are not confused by decoration
    # here testcase 'cached_func' is the 'cached_func_inner' function
    # returned by 'cached_func' fixture
    assert get_func_name(cached_func)[1] == "cached_func_inner"


def test_func_name_collision_on_inner_func():
    # Check that two functions defining and caching an inner function
    # with the same do not cause (module, name) collision
    def f():
        def inner_func():
            return  # pragma: no cover

        return get_func_name(inner_func)

    def g():
        def inner_func():
            return  # pragma: no cover

        return get_func_name(inner_func)

    module, name = f()
    other_module, other_name = g()

    assert name == other_name
    assert module != other_module


def test_func_inspect_errors():
    # Check that func_inspect is robust and will work on weird objects
    assert get_func_name("a".lower)[-1] == "lower"
    assert get_func_code("a".lower)[1:] == (None, -1)
    ff = lambda x: x  # noqa: E731
    correct_line = ff.__code__.co_firstlineno
    assert get_func_name(ff, win_characters=False)[-1] == "<lambda>"
    code, file, first_line = get_func_code(ff)
    assert "lambda x: x" in code
    assert file == __file__.replace(".pyc", ".py")
    assert first_line == correct_line
    # Simulate a function defined in __main__
    ff.__module__ = "__main__"
    assert get_func_name(ff, win_characters=False)[-1] == "<lambda>"
    code, file, first_line = get_func_code(ff)
    assert "lambda x: x" in code
    assert file == __file__.replace(".pyc", ".py")
    assert first_line == correct_line


def func_with_kwonly_args(a, b, *, kw1="kw1", kw2="kw2"):
    pass


def func_with_signature(a: int, b: int) -> None:
    pass


def func_with_kwonly_default_before_required(*, kw1="kw1", kw2):
    pass


def test_filter_args_kwonly_default_before_required():
    assert filter_args(
        func_with_kwonly_default_before_required, [], (), {"kw2": 2}
    ) == {"kw1": "kw1", "kw2": 2}
    assert filter_args(
        func_with_kwonly_default_before_required, [], (), {"kw1": 1, "kw2": 2}
    ) == {"kw1": 1, "kw2": 2}


def test_filter_args_edge_cases():
    assert filter_args(func_with_kwonly_args, [], (1, 2), {"kw1": 3, "kw2": 4}) == {
        "a": 1,
        "b": 2,
        "kw1": 3,
        "kw2": 4,
    }

    # filter_args doesn't care about keyword-only arguments so you
    # can pass 'kw1' into *args without any problem
    with raises(ValueError, match="Too many arguments for"):
        filter_args(func_with_kwonly_args, [], (1, 2, 3), {"kw2": 2})

    assert filter_args(
        func_with_kwonly_args, ["b", "kw2"], (1, 2), {"kw1": 3, "kw2": 4}
    ) == {"a": 1, "kw1": 3}

    assert filter_args(func_with_signature, ["b"], (1, 2)) == {"a": 1}


def test_bound_methods():
    """Make sure that calling the same method on two different instances
    of the same class does resolv to different signatures.
    """
    a = Klass()
    b = Klass()
    assert filter_args(a.f, [], (1,)) != filter_args(b.f, [], (1,))


@parametrize(
    "exception,regex,func,args",
    [
        (
            ValueError,
            "ignore_lst must be a list of parameters to ignore",
            f,
            ["bar", (None,)],
        ),
        (
            ValueError,
            r"Ignore list: argument \'(.*)\' is not defined",
            g,
            [["bar"], (None,)],
        ),
        (ValueError, "Wrong number of arguments", h, [[]]),
    ],
)
def test_filter_args_error_msg(exception, regex, func, args):
    """Make sure that filter_args returns decent error messages, for the
    sake of the user.
    """
    with raises(exception) as excinfo:
        filter_args(func, *args)
    excinfo.match(regex)


def test_filter_args_no_kwargs_mutation():
    """None-regression test against 0.12.0 changes.

    https://github.com/joblib/joblib/pull/75

    Make sure filter args doesn't mutate the kwargs dict that gets passed in.
    """
    kwargs = {"x": 0}
    filter_args(g, [], [], kwargs)
    assert kwargs == {"x": 0}


def test_clean_win_chars():
    string = r"C:\foo\bar\main.py"
    mangled_string = _clean_win_chars(string)
    for char in ("\\", ":", "<", ">", "!"):
        assert char not in mangled_string


@parametrize(
    "func,args,kwargs,sgn_expected",
    [
        (g, [list(range(5))], {}, "g([0, 1, 2, 3, 4])"),
        (k, [1, 2, (3, 4)], {"y": True}, "k(1, 2, (3, 4), y=True)"),
    ],
)
def test_format_signature(func, args, kwargs, sgn_expected):
    # Test signature formatting.
    path, sgn_result = format_signature(func, *args, **kwargs)
    assert sgn_result == sgn_expected


def test_format_signature_long_arguments():
    shortening_threshold = 1500
    # shortening gets it down to 700 characters but there is the name
    # of the function in the signature and a few additional things
    # like dots for the ellipsis
    shortening_target = 700 + 10

    arg = "a" * shortening_threshold
    _, signature = format_signature(h, arg)
    assert len(signature) < shortening_target

    nb_args = 5
    args = [arg for _ in range(nb_args)]
    _, signature = format_signature(h, *args)
    assert len(signature) < shortening_target * nb_args

    kwargs = {str(i): arg for i, arg in enumerate(args)}
    _, signature = format_signature(h, **kwargs)
    assert len(signature) < shortening_target * nb_args

    _, signature = format_signature(h, *args, **kwargs)
    assert len(signature) < shortening_target * 2 * nb_args


@with_numpy
def test_format_signature_numpy():
    """Test the format signature formatting with numpy."""


def test_special_source_encoding():
    from joblib.test.test_func_inspect_special_encoding import big5_f

    func_code, source_file, first_line = get_func_code(big5_f)
    assert first_line == 5
    assert "def big5_f():" in func_code
    assert "test_func_inspect_special_encoding" in source_file


def _get_code():
    from joblib.test.test_func_inspect_special_encoding import big5_f

    return get_func_code(big5_f)[0]


def test_func_code_consistency():
    from joblib.parallel import Parallel, delayed

    codes = Parallel(n_jobs=2)(delayed(_get_code)() for _ in range(5))
    assert len(set(codes)) == 1


def dummy_decorator(func):
    @functools.wraps(func)
    def inner(*args, **kwargs):
        return func(*args, **kwargs)

    return inner


def test_decorated_functions():
    # Non-regression test for https://github.com/joblib/joblib/issues/1371
    def func():
        return 1 + 1

    decorated_func = dummy_decorator(func)
    decorated_func()  # Code coverage!
    code = get_func_code(func)
    decorated_code = get_func_code(decorated_func)
    assert code == decorated_code


def _get_code_no_source():
    # Emulate a function defined in a notebook cell: the source cannot be
    # retrieved, so get_func_code falls back to digesting the code object.
    ns = {}
    exec(
        compile(
            "def f(x):\n    return x\n",
            filename="<ipython-input-0-000000000000>",
            mode="exec",
        ),
        None,
        ns,
    )
    return get_func_code(ns["f"])[0]


def test_func_code_consistency_without_source():
    # Non-regression test for #1694: the fallback used to be
    # str(hash(func.__code__)), which is salted per process, so workers
    # disagreed and wiped each other's cache entries.
    from joblib.parallel import Parallel, delayed

    codes = Parallel(n_jobs=2)(delayed(_get_code_no_source)() for _ in range(5))
    assert set(codes) == {_get_code_no_source()}


def build_signature_oracle(func, ignore_lst, args, kwargs):
    """Independent inspect.signature().bind() oracle for filter_args."""
    sig = inspect.signature(func)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    result = {}
    if inspect.ismethod(func):
        self_name = next(iter(inspect.signature(func.__func__).parameters))
        result[self_name] = func.__self__
    for name, param in sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            result["*"] = list(bound.arguments[name])
        elif param.kind is inspect.Parameter.VAR_KEYWORD:
            result["**"] = dict(bound.arguments[name])
        else:
            if name not in bound.arguments:
                raise TypeError(f"missing required argument: {name}")
            result[name] = bound.arguments[name]
    for item in ignore_lst:
        if item not in result:
            raise ValueError(f"missing ignore item: {item}")
        result.pop(item)
    return result


def test_filter_args_bypasses_signature_and_get_func_name_on_fast_path(monkeypatch):
    def fail_signature(*_args, **_kwargs):
        raise AssertionError("inspect.signature must not run on filter_args fast path")

    def fail_get_func_name(*_args, **_kwargs):
        raise AssertionError("get_func_name must not run on filter_args fast path")

    monkeypatch.setattr(func_inspect_module.inspect, "signature", fail_signature)
    monkeypatch.setattr(func_inspect_module, "get_func_name", fail_get_func_name)

    def tagged(x, y=1):
        return x + y

    tagged.custom_tag = "fast"

    class Sample:
        def method(self, a, /, b=2, *, c=3, **kw):
            pass

        @classmethod
        def cls_method(cls, x, y=4):
            pass

        @staticmethod
        def static_method(x, y=5):
            pass

    sample = Sample()
    caller_args = [1, 2, 3]

    plain_result = filter_args(
        h, ["y"], (val for val in [10, 20, 30]), {"z": 40, "extra": 50}
    )
    tagged_result = filter_args(tagged, ("y",), (5,))
    varargs_result = filter_args(k, set(), caller_args, {"a": 1})
    varargs_result["*"].append(99)
    method_result = filter_args(
        sample.method, frozenset(["c"]), (1,), {"b": 9, "self": "kw"}
    )
    classmethod_result = filter_args(Sample.cls_method, [], (7,))
    staticmethod_result = filter_args(Sample.static_method, [], (8,))
    posonly_result = filter_args(n, [], (), {"x": 42})

    assert plain_result == {"x": 10, "z": 40, "*": [30], "**": {"extra": 50}}
    assert tagged_result == {"x": 5}
    assert caller_args == [1, 2, 3], "caller args list must not be aliased"
    assert method_result == {"self": sample, "a": 1, "b": 9, "**": {"self": "kw"}}
    assert classmethod_result == {"cls": Sample, "x": 7, "y": 4}
    assert staticmethod_result == {"x": 8, "y": 5}
    assert posonly_result == {"x": 0, "**": {"x": 42}}


def test_filter_args_falls_back_for_wrapped_custom_signature_and_special_methods():
    @functools.wraps(f)
    def wrapped_f(*args, **kwargs):
        return f(*args, **kwargs)

    def custom_sig_fn(a):
        return a

    custom_sig_fn.__signature__ = inspect.Signature(
        [
            inspect.Parameter(
                "renamed", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=7
            )
        ]
    )

    def text_sig_fn(a):
        return a

    text_sig_fn.__text_signature__ = "(renamed=9)"

    def oversized_defaults_fn(a):
        return a

    oversized_defaults_fn.__defaults__ = (10, 20, 30)

    class SpecialMethods:
        def method(self, x, y=0):
            return x + y

        pm = functools.partialmethod(method, y=5)

        def only_varargs(*args):
            return args

    special = SpecialMethods()
    partial_method = types.MethodType(functools.partial(h, 1), special)

    wrapped_result = filter_args(wrapped_f, ["y"], (10,))
    custom_result = filter_args(custom_sig_fn, [], ())
    text_sig_result = filter_args(text_sig_fn, [], ())
    oversized_result = filter_args(oversized_defaults_fn, [], ())
    partialmethod_result = filter_args(SpecialMethods.pm, [], (special, 3))
    varargs_method_result = filter_args(special.only_varargs, [], (1, 2))
    partial_method_result = filter_args(partial_method, [], (2,))
    mapping_kwargs_result = filter_args(f, [], (1,), types.MappingProxyType({"y": 6}))
    gen_ignore_result = filter_args(f, (name for name in ["y"]), (1,))

    assert wrapped_result == {"x": 10}
    assert custom_result == {"renamed": 7}
    assert text_sig_result == {"renamed": 9}
    assert oversized_result == {"a": 10}
    assert partialmethod_result == {"self": special, "x": 3, "y": 5}
    assert varargs_method_result == {"args": special, "*": [1, 2]}
    assert partial_method_result == {"y": special, "*": [2], "z": 1, "**": {}}
    assert mapping_kwargs_result == {"x": 1, "y": 6}
    assert gen_ignore_result == {"x": 1}


def test_filter_args_missing_kwonly_and_generator_error_paths():
    with raises(ValueError, match="Wrong number of arguments"):
        filter_args(m1, [], (1,), {})

    with raises(ValueError, match="Wrong number of arguments"):
        filter_args(m2, [], (1,), {})

    with raises(ValueError, match="Ignore list: argument 'x' is not defined"):
        filter_args(f, (name for name in ["x", "x"]), (val for val in [1]), {})

    with raises(TypeError):
        filter_args(f, None, (1,), {})

    with raises(ValueError, match="Wrong number of arguments"):
        filter_args(f, 123, (), {})

    def posonly_only(a=0, /):
        return a

    with raises(ValueError, match="Too many keyword arguments"):
        filter_args(posonly_only, [], (), {"a": 1})

    obj = Klass()
    with raises(ValueError, match="Too many keyword arguments"):
        filter_args(obj.f, [], (1,), {"self": obj})


def test_filter_args_matches_signature_oracle_on_seeded_random_callables():
    rng = random.Random(20261227)

    for trial in range(120):
        posonly_n = rng.randint(0, 2)
        poskw_n = rng.randint(0, 3)
        pos_def_n = rng.randint(0, posonly_n + poskw_n)
        has_varargs = rng.choice([False, True])
        kwonly_n = rng.randint(0, 2)
        kw_def_mask = rng.randint(0, (1 << kwonly_n) - 1)
        has_varkw = rng.choice([False, True])
        as_method = rng.choice([False, True])

        parts = ["self"] if as_method else []
        idx = 0
        for pos_i in range(posonly_n):
            param = f"p{idx}"
            if pos_i >= posonly_n + poskw_n - pos_def_n:
                param += f"={idx + 100}"
            parts.append(param)
            idx += 1
        if posonly_n > 0:
            parts.append("/")
        for kw_i in range(poskw_n):
            param = f"p{idx}"
            if posonly_n + kw_i >= posonly_n + poskw_n - pos_def_n:
                param += f"={idx + 100}"
            parts.append(param)
            idx += 1
        if has_varargs:
            parts.append("*vargs")
        elif kwonly_n > 0:
            parts.append("*")
        for k_i in range(kwonly_n):
            param = f"k{k_i}"
            if kw_def_mask & (1 << k_i):
                param += f"={k_i + 200}"
            parts.append(param)
        if has_varkw:
            parts.append("**vkw")

        ns = {}
        if as_method:
            exec(f"class Generated:\n    def m({', '.join(parts)}): pass\n", ns)
            func = ns["Generated"]().m
        else:
            exec(f"def generated({', '.join(parts)}): pass\n", ns)
            func = ns["generated"]

        args = tuple(range(rng.randint(0, posonly_n + poskw_n + 2)))
        kw_pool = (
            [f"p{i}" for i in range(posonly_n + poskw_n)]
            + [f"k{i}" for i in range(kwonly_n)]
            + ["extra", "self"]
        )
        sample_n = rng.randint(0, min(4, len(kw_pool)))
        kwargs = {k: i for i, k in enumerate(rng.sample(kw_pool, sample_n))}
        ignore = rng.sample(
            ["self", "p0", "k0", "*", "**", "missing"], rng.choice([0, 0, 1])
        )

        oracle_error = None
        oracle_result = None
        try:
            oracle_result = build_signature_oracle(func, ignore, args, kwargs)
        except (TypeError, ValueError) as exc:
            oracle_error = exc

        if oracle_error is not None:
            with raises(ValueError):
                filter_args(func, ignore, args, kwargs)
        else:
            actual_result = filter_args(func, ignore, args, kwargs)
            assert actual_result == oracle_result, f"trial {trial}: mismatch"
