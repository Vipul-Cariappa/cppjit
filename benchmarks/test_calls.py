"""Benchmarks of calling C++ functions from Python, in instructions.

Every case is measured twice:

- test_first_call: the first call of a function, which also pays for
  cppjit's lazy setup (wrapper generation, converter lookup, template
  instantiation, overload resolution). It calls the function from the `cold`
  copy of the API, after calling it once from the `warmup` copy: that call
  absorbs the process-wide first-use costs (say, the first converter for a
  type), which would otherwise land on whichever case happens to run first.
- test_successive_call: a call of the `hot` copy's function after a first one.

Cases that share a function name (overloads, template instantiations) share
the copies too, so for all but the first of them the first call is that of a
particular overload or instantiation, not of the whole overload set.

Run by callgrind.sh, each measured call becomes a callgrind dump named after
its test, which `report.py collect` turns into an instruction count. Counts
do not depend on the machine's load, so one call is enough, and CI compares
them across runs and runners. Only the call is counted: the lookup of the
function and the construction of its arguments happen before the markers.
Run plainly, the tests only check the results.
"""

import ctypes
import gc
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Optional

import cppjit
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))

# the C++ side builds on demand, like the test dictionaries
subprocess.run(["make", "cpp/callsDict.so"], cwd=HERE, check=True)
cppjit.load_reflection_info(os.path.join(HERE, "cpp", "callsDict"))

# callgrind markers; they do nothing outside valgrind
_markers = ctypes.CDLL(os.path.join(HERE, "cpp", "callsDict.so"))
_markers.bench_dump.argtypes = [ctypes.c_char_p]
_toggle = _markers.bench_toggle_collect

if (
    os.environ.get("CPPJIT_BENCH_CALLGRIND") == "1"
    and _markers.bench_on_valgrind() != 1
):
    raise RuntimeError(
        "counting instructions needs callgrind.sh and a callsDict.so built with "
        "the valgrind headers (make CPPFLAGS=-I<valgrind include dir>)"
    )

# The markers' own cost, which collect subtracts from every count. The empty
# measurement mirrors _measure, so that only the call itself remains.
_noop = lambda fn, args: None  # noqa: E731


def _measure(name, invoke, fn, args):
    # a collection triggered inside the call would count towards it, and
    # whether one triggers depends on everything allocated before
    gc.collect()
    gc.disable()
    _toggle()
    result = invoke(fn, args)
    _toggle()
    gc.enable()
    _markers.bench_dump(name.encode())
    return result


_measure("baseline", _noop, None, ())

# arguments stay alive: a callback that dies hands its wrapper to the next one
_keepalive = []

_UNCHECKED = object()


@dataclass(frozen=True)
class Case:
    group: str
    func: str
    # builds fresh arguments for one call
    args: Callable[[], tuple]
    expect: Any = _UNCHECKED
    # explicit template arguments, as in func[tmpl](*args)
    tmpl: Optional[str] = None
    name: Optional[str] = None

    @property
    def id(self):
        return "%s/%s" % (self.group, self.name or self.func)

    def invoker(self):
        if self.tmpl is None:
            return lambda fn, args: fn(*args)
        tmpl = self.tmpl
        return lambda fn, args: fn[tmpl](*args)


def _primitive_cases():
    # tag: (value, result, pointer argument, reference argument)
    # The char types' pointers are C strings, so they take a str; the other
    # pointers and all references take a ctypes object.
    primitives = {
        "bool": (True, True, lambda: ctypes.c_bool(True), ctypes.c_bool),
        "char": ("a", "a", lambda: "a", lambda v: ctypes.c_char(b"a")),
        "schar": (1, "\x01", lambda: "\x01", ctypes.c_byte),
        "uchar": (1, "\x01", lambda: ctypes.c_ubyte(1), ctypes.c_ubyte),
        "wchar": ("a", "a", lambda: "a", ctypes.c_wchar),
        "char16": ("a", "a", lambda: "a", lambda v: ctypes.c_uint16(ord(v))),
        "char32": ("a", "a", lambda: "a", lambda v: ctypes.c_uint32(ord(v))),
        "short": (1, 1, lambda: ctypes.c_short(1), ctypes.c_short),
        "ushort": (1, 1, lambda: ctypes.c_ushort(1), ctypes.c_ushort),
        "int": (1, 1, lambda: ctypes.c_int(1), ctypes.c_int),
        "uint": (1, 1, lambda: ctypes.c_uint(1), ctypes.c_uint),
        "long": (1, 1, lambda: ctypes.c_long(1), ctypes.c_long),
        "ulong": (1, 1, lambda: ctypes.c_ulong(1), ctypes.c_ulong),
        "llong": (1, 1, lambda: ctypes.c_longlong(1), ctypes.c_longlong),
        "ullong": (1, 1, lambda: ctypes.c_ulonglong(1), ctypes.c_ulonglong),
        "float": (1.0, 1.0, lambda: ctypes.c_float(1.0), ctypes.c_float),
        "double": (1.0, 1.0, lambda: ctypes.c_double(1.0), ctypes.c_double),
        "ldouble": (1.0, 1.0, lambda: ctypes.c_longdouble(1.0), ctypes.c_longdouble),
    }
    # cppjit has no converter for const references to the wide char types
    no_cref = {"wchar", "char16", "char32"}

    cases = []
    for tag, (value, result, ptr, ref) in primitives.items():
        cases.append(Case("primitive", "pass_" + tag, lambda v=value: (v,), result))
        cases.append(Case("primitive", "pass_ptr_" + tag, lambda p=ptr: (p(),), result))
        cases.append(
            Case("primitive", "pass_ref_" + tag, lambda r=ref, v=value: (r(v),), result)
        )
        if tag not in no_cref:
            cases.append(
                Case("primitive", "pass_cref_" + tag, lambda v=value: (v,), result)
            )
    return cases


def _string_cases():
    return [
        Case("string", "pass_string", lambda: ("abc",), "abc"),
        Case("string", "pass_string_cref", lambda: ("abc",), "abc"),
        Case("string", "pass_string_view", lambda: ("abc",), "abc"),
        Case("string", "pass_cstring", lambda: ("abc",), "abc"),
    ]


def _class_cases():
    g = cppjit.gbl
    return [
        Case("class", "pass_point", lambda: (g.Point(),)),
        Case("class", "pass_color", lambda: (g.Blue,), g.Blue),
        Case("class", "pass_shape", lambda: (g.Shape.Square,), g.Shape.Square),
        Case(
            "class",
            "pass_value_args",
            lambda: (g.Point(), g.Red, g.Shape.Circle),
            0,
        ),
        Case(
            "class",
            "pass_ref_args",
            lambda: (g.Point(), g.Widget(), g.Shape.Circle),
            0,
        ),
        Case("class", "pass_ptr_args", lambda: (g.Point(), g.Widget(), g.Red), 0),
        Case(
            "class",
            "pass_mixed_args",
            lambda: (g.Particle(), g.Widget(), g.Point(), g.Red, g.Shape.Circle),
            0,
        ),
    ]


def _overload_cases():
    g = cppjit.gbl
    args = [
        lambda: (g.Point(), g.Red),
        lambda: (g.Widget(), g.Shape.Circle),
        lambda: (g.Particle(), g.Point(), g.Red),
        lambda: (g.Widget(), g.Particle(), g.Point()),
        lambda: (g.Red, g.Shape.Circle),
    ]
    return [
        Case("overload", "overloaded", a, i + 1, name="overloaded_%d" % (i + 1))
        for i, a in enumerate(args)
    ]


def _template_cases():
    cases = [
        Case("template", "tmpl_deduce", lambda: (1,), 1, name="tmpl_deduce(int)"),
        Case("template", "tmpl_deduce", lambda: (1.0,), 1.0, name="tmpl_deduce(float)"),
        Case(
            "template", "tmpl_deduce", lambda: (True,), True, name="tmpl_deduce(bool)"
        ),
    ]
    explicit = [
        ("bool", True, True),
        ("char", "a", "a"),
        ("short", 1, 1),
        ("unsigned int", 1, 1),
        ("long", 1, 1),
        ("unsigned long long", 1, 1),
        ("float", 1.0, 1.0),
        ("double", 1.0, 1.0),
        ("long double", 1.0, 1.0),
    ]
    for tmpl, value, result in explicit:
        cases.append(
            Case(
                "template",
                "tmpl_pass",
                lambda v=value: (v,),
                result,
                tmpl=tmpl,
                name="tmpl_pass[%s]" % tmpl,
            )
        )
    return cases


def _template_overload_cases():
    g = cppjit.gbl
    cases = []
    for cls in ("Point", "Widget", "Particle"):
        make = getattr(g, cls)
        cases += [
            Case(
                "template_overload",
                "tmpl_overloaded",
                lambda m=make: (m(),),
                1,
                name="tmpl_overloaded_1(%s)" % cls,
            ),
            Case(
                "template_overload",
                "tmpl_overloaded",
                lambda m=make: (m(), g.Red),
                2,
                name="tmpl_overloaded_2(%s)" % cls,
            ),
        ]
    cases += [
        Case(
            "template_overload",
            "tmpl_overloaded",
            lambda: (g.Point(), g.Widget(), g.Shape.Circle),
            3,
            name="tmpl_overloaded_3(Point,Widget)",
        ),
        Case(
            "template_overload",
            "tmpl_overloaded",
            lambda: (g.Particle(), g.Point(), g.Shape.Circle),
            3,
            name="tmpl_overloaded_3(Particle,Point)",
        ),
    ]
    return cases


def _callback_cases():
    # The args build a new Python callable per call, so that the first call
    # also pays for wrapping it; the hot benchmark reuses one callable.
    g = cppjit.gbl
    return [
        Case(
            "callback",
            "invoke",
            lambda: (lambda x: x, 1),
            1,
            name="invoke(int(*)(int))",
        ),
        Case(
            "callback",
            "invoke",
            lambda: (lambda x: x, 1.0),
            1.0,
            name="invoke(double(*)(double))",
        ),
        Case(
            "callback",
            "invoke",
            lambda: (lambda p: 3, g.Point()),
            3,
            name="invoke(int(*)(const Point&))",
        ),
        Case(
            "callback",
            "invoke",
            lambda: (lambda w, c: 4, g.Widget(), g.Red),
            4,
            name="invoke(std::function<int(Widget&,Color)>)",
        ),
        Case(
            "callback",
            "invoke",
            lambda: (lambda x, y: x, 5, 6),
            5,
            tmpl="int",
            name="invoke[int](T(*)(T,T))",
        ),
        Case(
            "callback",
            "invoke",
            lambda: (lambda x, y: x, 5.0, 6.0),
            5.0,
            tmpl="double",
            name="invoke[double](T(*)(T,T))",
        ),
    ]


def _all_cases():
    return (
        _primitive_cases()
        + _string_cases()
        + _class_cases()
        + _overload_cases()
        + _template_cases()
        + _template_overload_cases()
        + _callback_cases()
    )


CASES = _all_cases()
cases = pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])


def _check(case, result):
    if case.expect is not _UNCHECKED:
        assert result == case.expect, case.id


def _call(case, ns):
    fn, args = getattr(ns, case.func), case.args()
    _keepalive.append(args)
    return fn, args


@cases
def test_first_call(request, case):
    invoke = case.invoker()
    _check(case, invoke(*_call(case, cppjit.gbl.warmup)))
    _check(case, _measure(request.node.name, invoke, *_call(case, cppjit.gbl.cold)))


@cases
def test_successive_call(request, case):
    invoke = case.invoker()
    fn, args = _call(case, cppjit.gbl.hot)
    _check(case, invoke(fn, args))
    _check(case, _measure(request.node.name, invoke, fn, args))
