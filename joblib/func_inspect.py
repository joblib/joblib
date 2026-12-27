"""
My own variation on function-specific inspect-like features.
"""

# Author: Gael Varoquaux <gael dot varoquaux at normalesup dot org>
# Copyright (c) 2009 Gael Varoquaux
# License: BSD Style, 3 clauses.

import collections
import inspect
import os
import re
import types
import warnings

from .hashing import hash
from .logger import pformat

full_argspec_fields = (
    "args varargs varkw defaults kwonlyargs kwonlydefaults annotations"
)
full_argspec_type = collections.namedtuple("FullArgSpec", full_argspec_fields)


def get_func_code(func):
    """Attempts to retrieve a reliable function code hash.

    Returns
    -------
    func_code: string
        The function code
    source_file: string
        The path to the file in which the function is defined.
    first_line: int
        The first line of the code in the source file.

    Notes
    ------
    This function does a bit more magic than inspect, and is thus
    more robust.
    """
    source_file = None
    # Ignore wrappers.
    while hasattr(func, "__wrapped__"):
        func = func.__wrapped__
    try:
        source_file = inspect.getsourcefile(func)
        code, first_line = inspect.getsourcelines(func)
        m = re.fullmatch(r"<doctest (.*)\[(\d+)\]>", source_file)
        if m:
            source_file = f"<doctest {m.group(1)}>"
            first_line = int(m.group(2)) + 1
        return "".join(code), source_file, first_line
    except Exception:
        # If the source code fails, we use the hash. This is fragile and
        # might change from one session to another.
        if hasattr(func, "__code__"):
            return hash(func.__code__), source_file, -1
        else:
            # Weird objects like numpy ufunc don't have __code__
            # This is fragile, as quite often the id of the object is
            # in the repr, so it might not persist across sessions,
            # however it will work for ufuncs.
            return repr(func), source_file, -1


def _clean_win_chars(string):
    """Windows cannot encode some characters in filename."""
    from urllib.parse import quote

    for char in ("<", ">", "!", ":", "\\"):
        string = string.replace(char, quote(char))
    return string


def get_func_name(func, resolv_alias=True, win_characters=True):
    """Return the function import path (as a list of module names), and
    a name for the function.

    Parameters
    ----------
    func: callable
        The func to inspect
    resolv_alias: boolean, optional
        If true, possible local aliases are indicated.
    win_characters: boolean, optional
        If true, substitute special characters using urllib.quote
        This is useful in Windows, as it cannot encode some filenames
    """
    if hasattr(func, "__module__"):
        module = func.__module__
    else:
        try:
            module = inspect.getmodule(func)
        except TypeError:
            if hasattr(func, "__class__"):
                module = func.__class__.__module__
            else:
                module = "unknown"
    if module is None:
        # Happens in doctests, eg
        module = ""
    if module == "__main__":
        try:
            filename = os.path.abspath(inspect.getsourcefile(func))
        except:  # noqa: E722
            filename = None
        if filename is not None:
            # mangling of full path to filename
            parts = filename.split(os.sep)
            if parts[-1].startswith("<ipython-input"):
                # We're in a IPython (or notebook) session. parts[-1] comes
                # from func.__code__.co_filename and is of the form
                # <ipython-input-N-XYZ>, where:
                # - N is the cell number where the function was defined
                # - XYZ is a hash representing the function's code (and name).
                #   It will be consistent across sessions and kernel restarts,
                #   and will change if the function's code/name changes
                # We remove N so that cache is properly hit if the cell where
                # the func is defined is re-exectuted.
                # The XYZ hash should avoid collisions between functions with
                # the same name, both within the same notebook but also across
                # notebooks
                split = parts[-1].split("-")
                parts[-1] = "-".join(split[:2] + split[3:])
            elif len(parts) > 2 and parts[-2].startswith("ipykernel_"):
                # In a notebook session (ipykernel). Filename seems to be 'xyz'
                # of above. parts[-2] has the structure ipykernel_XXXXXX where
                # XXXXXX is a six-digit number identifying the current run (?).
                # If we split it off, the function again has the same
                # identifier across runs.
                parts[-2] = "ipykernel"
            filename = "-".join(parts)
            if filename.endswith(".py"):
                filename = filename[:-3]
            module = module + "-" + filename
    module = module.split(".")
    if hasattr(func, "func_name"):
        name = func.func_name
    elif hasattr(func, "__name__"):
        name = func.__name__
    else:
        name = "unknown"
    # Hack to detect functions not defined at the module-level
    if resolv_alias:
        # TODO: Maybe add a warning here?
        if hasattr(func, "func_globals") and name in func.func_globals:
            if func.func_globals[name] is not func:
                name = "%s-alias" % name
    if hasattr(func, "__qualname__") and func.__qualname__ != name:
        # Extend the module name in case of nested functions to avoid
        # (module, name) collisions
        module.extend(func.__qualname__.split(".")[:-1])
    if inspect.ismethod(func):
        # We need to add the name of the class
        if hasattr(func, "im_class"):
            klass = func.im_class
            module.append(klass.__name__)
    if os.name == "nt" and win_characters:
        # Windows can't encode certain characters in filenames
        name = _clean_win_chars(name)
        module = [_clean_win_chars(s) for s in module]
    return module, name


def _signature_str(function_name, arg_sig):
    """Helper function to output a function signature"""
    return "{}{}".format(function_name, arg_sig)


def _function_called_str(function_name, args, kwargs):
    """Helper function to output a function call"""
    template_str = "{0}({1}, {2})"

    args_str = repr(args)[1:-1]
    kwargs_str = ", ".join("%s=%s" % (k, v) for k, v in kwargs.items())
    return template_str.format(function_name, args_str, kwargs_str)


_SIGNATURE_OVERRIDE_ATTRS = frozenset(
    (
        "__signature__",
        "__wrapped__",
        "_partialmethod",
        "__partialmethod__",
        "__text_signature__",
    )
)


def _filter_args_fast(func, ignore_lst, args, kwargs):
    """Fast path for plain Python functions and bound methods via __code__."""
    if type(func) is types.FunctionType:
        is_method = False
        raw_fn = func
    else:
        is_method = True
        raw_fn = func.__func__
        if type(raw_fn) is not types.FunctionType:
            return None

    if type(kwargs) is not dict:
        return None

    raw_dict = raw_fn.__dict__
    if raw_dict and not raw_dict.keys().isdisjoint(_SIGNATURE_OVERRIDE_ATTRS):
        return None

    code = raw_fn.__code__
    argcount = code.co_argcount
    if is_method and argcount == 0:
        return None

    offset = 1 if is_method else 0
    len_args = len(args)
    flags = code.co_flags
    has_varargs = bool(flags & inspect.CO_VARARGS)
    if len_args + offset > argcount and not has_varargs:
        return None

    kwonlyargcount = code.co_kwonlyargcount
    has_varkw = bool(flags & inspect.CO_VARKEYWORDS)
    varnames = code.co_varnames
    defaults = raw_fn.__defaults__
    first_default = argcount - len(defaults) if defaults else argcount
    if first_default < 0:
        return None
    posonly = code.co_posonlyargcount
    if is_method and posonly < 1:
        posonly = 1

    arg_dict = {}
    if is_method:
        arg_dict[varnames[0]] = func.__self__

    has_kwargs = bool(kwargs)
    matched_kwargs = 0
    for i in range(offset, argcount):
        arg_name = varnames[i]
        arg_idx = i - offset
        if arg_idx < len_args:
            if has_kwargs and i >= posonly and arg_name in kwargs:
                return None
            arg_dict[arg_name] = args[arg_idx]
        elif has_kwargs and i >= posonly and arg_name in kwargs:
            arg_dict[arg_name] = kwargs[arg_name]
            matched_kwargs += 1
        elif i >= first_default:
            arg_dict[arg_name] = defaults[i - first_default]
        else:
            return None

    if has_varargs:
        n_pos = argcount - offset
        arg_dict["*"] = list(args[n_pos:]) if len_args > n_pos else []

    if kwonlyargcount:
        kwdefaults = raw_fn.__kwdefaults__
        for i in range(argcount, argcount + kwonlyargcount):
            arg_name = varnames[i]
            if has_kwargs and arg_name in kwargs:
                arg_dict[arg_name] = kwargs[arg_name]
                matched_kwargs += 1
            elif kwdefaults is not None and arg_name in kwdefaults:
                arg_dict[arg_name] = kwdefaults[arg_name]
            else:
                return None

    if has_kwargs and matched_kwargs < len(kwargs):
        if not has_varkw:
            return None
        named_args = set(varnames[posonly : argcount + kwonlyargcount])
        arg_dict["**"] = {k: v for k, v in kwargs.items() if k not in named_args}
    elif has_varkw:
        arg_dict["**"] = {}

    if type(ignore_lst) not in (list, tuple, set, frozenset):
        return None
    if ignore_lst:
        for item in ignore_lst:
            if item in arg_dict:
                arg_dict.pop(item)
            else:
                return None

    return arg_dict


def filter_args(func, ignore_lst, args=(), kwargs=dict()):
    """Filters the given args and kwargs using a list of arguments to
    ignore, and a function specification.

    Parameters
    ----------
    func: callable
        Function giving the argument specification
    ignore_lst: list of strings
        List of arguments to ignore (either a name of an argument
        in the function spec, or '*', or '**')
    *args: list
        Positional arguments passed to the function.
    **kwargs: dict
        Keyword arguments passed to the function

    Returns
    -------
    filtered_args: list
        List of filtered positional and keyword arguments.
    """
    if type(args) not in (tuple, list):
        args = list(args)
    if isinstance(ignore_lst, str):
        # Catch a common mistake
        raise ValueError(
            "ignore_lst must be a list of parameters to ignore "
            f"{ignore_lst} (type {type(ignore_lst)}) was given"
        )
    # Special case for functools.partial objects
    if type(func) not in (types.FunctionType, types.MethodType):
        if ignore_lst:
            warnings.warn(
                f"Cannot inspect object {func}, ignore list will not work.",
                stacklevel=2,
            )
        return {"*": list(args), "**": kwargs}

    arg_dict = _filter_args_fast(func, ignore_lst, args, kwargs)
    if arg_dict is not None:
        return arg_dict

    args = list(args)
    arg_sig = inspect.signature(func)
    arg_names = []
    arg_kwonlyargs = []
    arg_varargs = None
    arg_varkw = None
    arg_dict = dict()
    n_positional_only = 0
    for param in arg_sig.parameters.values():
        if param.kind is param.POSITIONAL_OR_KEYWORD:
            arg_names.append(param.name)
        elif param.kind is param.POSITIONAL_ONLY:
            arg_names.append(param.name)
            n_positional_only += 1
        elif param.kind is param.KEYWORD_ONLY:
            arg_kwonlyargs.append(param.name)
        elif param.kind is param.VAR_POSITIONAL:
            arg_varargs = param.name
        elif param.kind is param.VAR_KEYWORD:
            arg_varkw = param.name
        if param.default is not param.empty:
            arg_dict[param.name] = param.default
    if inspect.ismethod(func):
        # First argument is 'self', it has been removed by Python
        # we need to add it back:
        args = [
            func.__self__,
        ] + args
        # func is an instance method, inspect.signature(func) does not
        # include self, we need to fetch it from the class method, i.e
        # func.__func__
        class_method_sig = inspect.signature(func.__func__)
        self_name = next(iter(class_method_sig.parameters))
        arg_names = [self_name] + arg_names
        n_positional_only += 1
    # XXX: Maybe I need an inspect.isbuiltin to detect C-level methods, such
    # as on ndarrays.

    _, name = get_func_name(func, resolv_alias=False)

    # Check for positional argument of the function, that can be
    # passed either as positional or keyword arguments in the call
    for arg_position, arg_name in enumerate(arg_names):
        if arg_position < len(args):
            # given as positional
            arg_dict[arg_name] = args[arg_position]
            if arg_position >= n_positional_only and arg_name in kwargs:
                raise ValueError(
                    f"Argument {arg_name} was given both as positional and as keyword"
                    f" for {_signature_str(name, arg_sig)}:\n"
                    f"    {_function_called_str(name, args, kwargs)} was called."
                )
        elif arg_position >= n_positional_only and arg_name in kwargs:
            # given as keyword if not positional only
            arg_dict[arg_name] = kwargs[arg_name]
        elif arg_name not in arg_dict:
            # Missing argument
            raise ValueError(
                f"Wrong number of arguments for {_signature_str(name, arg_sig)}:\n"
                f"    {_function_called_str(name, args, kwargs)} was called."
            )

    # If more positional arguments are given, they correspond
    # to *args, store them in vargs
    if len(args) > len(arg_names):
        if arg_varargs is None:
            raise ValueError(
                f"Too many arguments for {_signature_str(name, arg_sig)}:\n"
                f"    {_function_called_str(name, args, kwargs)} was called."
            )
        arg_dict["*"] = args[len(arg_names) :]
    elif arg_varargs is not None:
        arg_dict["*"] = []

    # Check keyword only arguments
    for arg_name in arg_kwonlyargs:
        if arg_name in kwargs:
            arg_dict[arg_name] = kwargs[arg_name]
        elif arg_name not in arg_dict:
            # required keyword only argument that is missing,
            # raise an error
            raise ValueError(
                f"Wrong number of arguments for {_signature_str(name, arg_sig)}:\n"
                f"    {_function_called_str(name, args, kwargs)} was called."
            )

    # If more keyword arguments are given, store them in varkwargs
    named_args = {*arg_names[n_positional_only:], *arg_kwonlyargs}
    varkwargs = {k: v for k, v in kwargs.items() if k not in named_args}
    if arg_varkw is not None:
        arg_dict["**"] = varkwargs
    elif varkwargs:
        raise ValueError(
            f"Too many keyword arguments for {_signature_str(name, arg_sig)}:\n"
            f"    {_function_called_str(name, args, kwargs)} was called."
        )

    # Now remove the arguments to be ignored
    for item in ignore_lst:
        if item in arg_dict:
            arg_dict.pop(item)
        else:
            raise ValueError(
                f"Ignore list: argument '{item}' is not defined for "
                f"function {_signature_str(name, arg_sig)}"
            )
    # XXX: Return a sorted list of pairs?
    return arg_dict


def _format_arg(arg):
    formatted_arg = pformat(arg, indent=2)
    if len(formatted_arg) > 1500:
        formatted_arg = "%s..." % formatted_arg[:700]
    return formatted_arg


def format_signature(func, *args, **kwargs):
    # XXX: Should this use inspect.formatargvalues/formatargspec?
    module, name = get_func_name(func)
    module = [m for m in module if m]
    if module:
        module.append(name)
        module_path = ".".join(module)
    else:
        module_path = name
    arg_str = list()
    previous_length = 0
    for arg in args:
        formatted_arg = _format_arg(arg)
        if previous_length > 80:
            formatted_arg = "\n%s" % formatted_arg
        previous_length = len(formatted_arg)
        arg_str.append(formatted_arg)
    arg_str.extend(["%s=%s" % (v, _format_arg(i)) for v, i in kwargs.items()])
    arg_str = ", ".join(arg_str)

    signature = "%s(%s)" % (name, arg_str)
    return module_path, signature


def format_call(func, args, kwargs, object_name="Memory"):
    """Returns a nicely formatted statement displaying the function
    call with the given arguments.
    """
    path, signature = format_signature(func, *args, **kwargs)
    msg = "%s\n[%s] Calling %s...\n%s" % (80 * "_", object_name, path, signature)
    return msg
    # XXX: Not using logging framework
    # self.debug(msg)
