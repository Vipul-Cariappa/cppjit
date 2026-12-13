"""Explicit C-like type qualifiers for use in Python annotations.

cppjit reads the ``__annotations__`` of a Python callable to work out the C++
function pointer type that it stands for.  A bare annotation names a type that
is taken by value; the qualifiers in this module add a reference, a pointer,
and/or a const to it, exactly as the corresponding C++ declarators would::

    from cppjit import gbl, const, pointer, ref

    State = gbl.std.array[gbl.double, 3]

    def rhs(x: const[ref[State]], dxdt: ref[State], t: float) -> None:
        ...

Qualifiers compose, and ``const`` always binds to the pointee/referee, just as
it conventionally does when written out in C++ (so ``const[pointer[T]]`` and
``pointer[const[T]]`` both spell ``const T*``, and a top level ``T* const``,
which is of no consequence for a parameter, cannot be spelled).
"""

__all__ = ["const", "pointer", "ref"]


# Python builtins that have a natural C++ counterpart; note that a Python float
# is a C++ double (the 32b type is spelled cppjit.gbl.float)
_BUILTIN_TYPES = {
    bool: "bool",
    int: "int",
    float: "double",
    str: "std::string",
    complex: "std::complex<double>",
}


def cpp_name_of(tp):
    """Return the name of the C++ type that the annotation tp stands for."""

    if isinstance(tp, str):
        return tp

    if tp is None or tp is type(None):
        return "void"

    try:
        return _BUILTIN_TYPES[tp]
    except (KeyError, TypeError):
        pass

    cppname = getattr(tp, "__cpp_name__", None)
    if isinstance(cppname, str):
        return cppname

    raise TypeError(
        "%r does not name a C++ type; use a C++ type (e.g. cppjit.gbl.double), "
        "a Python builtin, or a C++ type name as a string" % (tp,)
    )


# a qualified type is a tree of ("base", name) / ("const"|"ptr"|"ref", node)
def _render(node):
    kind = node[0]
    if kind == "base":
        return node[1]
    if kind == "const":
        return "const " + _render(node[1])
    if kind == "ptr":
        return _render(node[1]) + "*"
    return _render(node[1]) + "&"


def _apply(kind, node):
    if kind == "const":
        inner = node[0]
        if inner == "const":
            return node
        if inner in ("ptr", "ref"):
            # const binds to the pointee/referee: const[ref[T]] is const T&
            return (inner, _apply("const", node[1]))
        return ("const", node)

    if node[0] == "ref":
        raise TypeError(
            "cppjit.%s: a %s to a reference (%s) is not a C++ type"
            % (kind, "reference" if kind == "ref" else "pointer", _render(node))
        )

    return ("ref" if kind == "ref" else "ptr", node)


class Qualified:
    """A C++ type carrying explicit qualifiers, for use in an annotation."""

    __slots__ = ("_node", "__cpp_name__", "__weakref__")

    def __init__(self, node):
        self._node = node
        self.__cpp_name__ = _render(node)

    @property
    def __name__(self):
        return self.__cpp_name__

    def __repr__(self):
        return "<cppjit type '%s'>" % self.__cpp_name__

    def __str__(self):
        return self.__cpp_name__

    def __hash__(self):
        return hash(self._node)

    def __eq__(self, other):
        if isinstance(other, Qualified):
            return self._node == other._node
        return NotImplemented


_qualified_cache = {}


def _qualify(kind, tp):
    node = tp._node if isinstance(tp, Qualified) else ("base", cpp_name_of(tp))
    node = _apply(kind, node)
    try:
        return _qualified_cache[node]
    except KeyError:
        pass
    qual = _qualified_cache[node] = Qualified(node)
    return qual


class _Qualifier:
    """Marker adding a single C++ declarator to the type it is applied to."""

    __slots__ = ("_kind",)

    def __init__(self, kind):
        self._kind = kind

    @property
    def __name__(self):
        return self._kind

    def __repr__(self):
        return "cppjit." + self._kind

    def __getitem__(self, tp):
        if isinstance(tp, tuple):
            raise TypeError(
                "cppjit.%s takes a single type, as in %s[T]" % (self._kind, self._kind)
            )
        return _qualify(self._kind, tp)

    def __call__(self, *args, **kwds):
        raise TypeError(
            "cppjit.%s is not callable; apply it as %s[T]" % (self._kind, self._kind)
        )


ref = _Qualifier("ref")
pointer = _Qualifier("pointer")
const = _Qualifier("const")
