"""cppjit extensions for numba"""

import operator
import re

import numba
import numba.core.cgutils as nb_cgu
import numba.core.datamodel as nb_dm
import numba.core.errors as nb_errors
import numba.core.imputils as nb_iutils
import numba.core.registry as nb_reg
import numba.core.types as nb_types
import numba.core.typing as nb_typing
import numba.core.typing.templates as nb_tmpl
import numba.extending as nb_ext
from llvmlite import ir

import cppjit
import cppjit.reflex as cpp_refl
import cppjit.types as cpp_types


# setuptools entry point for Numba
def _init_extension():
    pass


class Qualified:
    default = 0
    value = 1
    instance = 2
    # the class itself, rather than an object of it; calling it constructs
    klass = 3


ir_byte = ir.IntType(8)
ir_voidptr = ir.PointerType(ir_byte)  # by convention
ir_byteptr = ir_voidptr  # for clarity
ir_intptr_t = ir.IntType(cppjit.sizeof("void*") * 8)

# special case access to unboxing/boxing APIs
cppjit_as_voidptr = cppjit.addressof("Instance_AsVoidPtr")
cppjit_from_voidptr = cppjit.addressof("Instance_FromVoidPtr")


_cpp2numba = {
    "void": nb_types.void,
    "void*": nb_types.voidptr,
    "int8_t": nb_types.int8,
    "uint8_t": nb_types.uint8,
    "short": nb_types.short,
    "unsigned short": nb_types.ushort,
    "int": nb_types.intc,
    "unsigned int": nb_types.uintc,
    "int32_t": nb_types.int32,
    "uint32_t": nb_types.uint32,
    "int64_t": nb_types.int64,
    "uint64_t": nb_types.uint64,
    "long": nb_types.long_,
    "unsigned long": nb_types.ulong,
    "long long": nb_types.longlong,
    "unsigned long long": nb_types.ulonglong,
    "float": nb_types.float32,
    "double": nb_types.float64,
    "char": nb_types.char,
    "unsigned char": nb_types.uchar,
    "char*": nb_types.unicode_type,
}


def resolve_std_vector(val):
    return re.match(r"std::vector<(.+?)>", val).group(1)


def resolve_const_types(val):
    return re.match(r"const\s+(.+)\s*\*", val).group(1)


def cpp2numba(val):
    if not isinstance(val, str):
        # TODO: distinguish ptr/ref/byval
        # TODO: Only metaclasses/proxies end up here since
        #  ref cases makes the RETURN_TYPE from reflex a string
        return typeof_scope(val, nb_typing.typeof.Purpose.argument, Qualified.value)
    elif val.startswith("std::vector"):
        type_arr = getattr(numba, str(cpp2numba(resolve_std_vector(val))))[:]
        return type_arr
    elif val[-1] == "*" or val[-1] == "&":
        if val.startswith("const"):
            return nb_types.CPointer(cpp2numba(resolve_const_types(val)))
        return nb_types.CPointer(_cpp2numba[val[:-2]])
    return _cpp2numba[val]


_numba2cpp = dict()
# several C++ spellings can share one Numba type (long/long long/int64_t on
# LP64, say); keep them all for matching against a declaration
_numba2cpp_all = dict()
for key, value in _cpp2numba.items():
    _numba2cpp[value] = key
    _numba2cpp_all.setdefault(value, []).append(key)
# prefer "int" in the case of intc over "int32_t"
_numba2cpp[nb_types.intc] = "int"


def numba2cpp(val):
    if hasattr(val, "literal_type"):
        val = val.literal_type
        if val == nb_types.int64:  # Python int
            # TODO: this is only necessary until "best matching" is in place
            val = nb_types.intc  # more likely match candidate
    elif isinstance(val, numba.types.CPointer):
        return _numba2cpp[val.dtype]
    elif isinstance(val, numba.types.RawPointer):
        return _numba2cpp[nb_types.voidptr]
    elif isinstance(val, numba.types.Array):
        return "std::vector<" + _numba2cpp[val.dtype] + ">"
    elif isinstance(val, CppClassNumbaType):
        # Numba holds the C++ object by pointer, so what it has to offer is an
        # lvalue. Spelling the argument as a reference lets overload resolution
        # (and template argument deduction in particular) see that: deducing
        # from the plain type name yields 'const T &', which rejects any
        # parameter that writes through its argument. A by-value parameter
        # still binds, and is handled by is_byval_object_arg() on lowering.
        return val._scope.__cpp_name__ + " &"

    try:
        return _numba2cpp[val]
    except KeyError:
        raise RuntimeError("Type mapping failed from Numba to C++ for ", val)


def numba_arg_convertor(args):
    args_cpp = []
    for arg in list(args):
        # If the user explicitly passes an argument using numba CPointer, the regex match is used
        # to detect the pass by reference since the dispatcher always returns typeref[val*]
        match = re.search(r"typeref\[(.*?)\*\]", str(arg))
        if match:
            literal_val = match.group(1)
            arg_type = numba.typeof(eval(literal_val))
            args_cpp.append(to_ref(numba2cpp(arg_type)))
        else:
            args_cpp.append(numba2cpp(arg))
    return tuple(args_cpp)


def to_ref(type_list):
    ref_list = []
    for l in type_list:  # noqa: E741
        ref_list.append(l + " &")
    return ref_list


def cpp_parameter_types(decl):
    """Extract the parameter declarations from a C++ function declaration.

    Returns None if the parameter list can not be located.
    """

    if not decl:
        return None

    # locate the parameter list: the first '(' that is not nested in template
    # arguments, and its matching ')'
    angles = parens = 0
    start = -1
    for i, c in enumerate(decl):
        if c == "<":
            angles += 1
        elif c == ">" and angles:
            angles -= 1
        elif not angles and c == "(":
            if not parens:
                start = i
            parens += 1
        elif not angles and c == ")":
            parens -= 1
            if not parens and start >= 0:
                decl = decl[start + 1 : i]
                break
    else:
        return None

    # split on the top-level commas
    params, current, depth = [], "", 0
    for c in decl:
        if c in "<([":
            depth += 1
        elif c in ">)]" and depth:
            depth -= 1
        elif c == "," and not depth:
            params.append(current)
            current = ""
            continue
        current += c
    if current.strip():
        params.append(current)

    params = [p.split("=")[0].strip() for p in params]
    if len(params) == 1 and params[0] in ("", "void"):
        return []
    return params


def check_array_pointer_arg(nbtype, param, func):
    """Can a Numba array be handed to C++ parameter declaration 'param'?

    Only a raw pointer to the array's element type works: C++ then reads the
    buffer in place. Any other parameter type (a std::vector, a reference, an
    object) would receive the Numba array struct, which is not what it expects,
    so refuse to compile the call rather than compute garbage.
    """

    what = "argument of type '%s' to %s" % (nbtype, func)

    if param is None:
        raise nb_errors.TypingError(
            "can not determine the C++ parameter type for %s; "
            "arrays can only be passed to a raw pointer parameter" % what
        )

    # strip 'const' and the (optional) parameter name: "const double * x" -> "double *"
    decl = param.replace("const", " ").strip()
    named = re.match(r"^(.*\*)\s*\w*\s*$", decl)
    if named:
        decl = named.group(1).strip()
    if not decl.endswith("*") or decl.count("*") != 1:
        raise nb_errors.TypingError(
            "C++ parameter '%s' does not take a raw pointer, so it can not "
            "receive %s; pass a cppjit container proxy instead" % (param, what)
        )

    try:
        expected = _numba2cpp[nbtype.dtype]
        spellings = _numba2cpp_all[nbtype.dtype]
    except KeyError:
        raise nb_errors.TypingError("no C++ element type for %s" % what)

    if decl[:-1].split() not in [s.split() for s in spellings]:
        raise nb_errors.TypingError(
            "C++ parameter '%s' does not match %s (expected '%s *')"
            % (param, what, expected)
        )

    if nbtype.layout not in ("C", "F"):
        raise nb_errors.TypingError(
            "%s is not contiguous, so it has no buffer to pass to C++" % what
        )


def is_byval_object_arg(nbtype, param):
    """Does C++ parameter declaration 'param' take the object by value?

    Only objects that the x86-64 System V ABI passes in memory (trivially
    copyable and larger than two eightbytes) are reported: those are the ones
    that can be handed over as a pointer carrying the LLVM 'byval' attribute.
    Non-trivial types are passed indirectly by Clang as well, so for those the
    plain object pointer that Numba already has is the correct argument.
    """

    if not isinstance(nbtype, CppClassNumbaType):
        return False
    if nbtype.get_qualifier() != Qualified.default:
        return False
    if param is None or "&" in param or "*" in param:
        return False

    scope = nbtype.get_scope()
    try:
        if cppjit.sizeof(scope) <= 16:
            return False
        cppjit.include("type_traits")
        return bool(cppjit.gbl.std.is_trivially_copyable[scope.__cpp_name__].value)
    except Exception:
        return False


def _is_trivially_copyable(scope):
    try:
        cppjit.include("type_traits")
        return bool(cppjit.gbl.std.is_trivially_copyable[scope.__cpp_name__].value)
    except Exception:
        return False


def check_object_value_arg(nbtype, param, func):
    """Refuse a by-value object argument the ABI would pass in registers.

    Numba only ever has a pointer to the C++ object. That is the right
    argument when the ABI passes the object in memory: either because it is
    large (then the pointer carries 'byval', see is_byval_object_arg) or
    because it is not trivially copyable. A small trivially copyable object,
    though, travels in registers, and handing over the pointer instead would
    make C++ read the address as the object's contents, silently.
    """

    if not isinstance(nbtype, CppClassNumbaType):
        return
    if nbtype.get_qualifier() != Qualified.default:
        return
    if param is None or "&" in param or "*" in param:
        return

    scope = nbtype.get_scope()
    try:
        size = cppjit.sizeof(scope)
    except Exception:
        return

    if size <= 16 and _is_trivially_copyable(scope):
        raise nb_errors.TypingError(
            "C++ parameter '%s' of %s takes a small, trivially copyable object "
            "by value, which the ABI passes in registers; that is not supported "
            "from nopython mode. Declare the parameter as a reference." % (param, func)
        )


# TODO: looks like Numba treats unsigned types as signed when lowering,
# which seems to work as they're just reinterpret_casts
_cpp2ir = {
    "char *": ir_byteptr,
    "int8_t": ir.IntType(8),
    "uint8_t": ir.IntType(8),
    "short": ir.IntType(nb_types.short.bitwidth),
    "unsigned short": ir.IntType(nb_types.ushort.bitwidth),
    "int": ir.IntType(nb_types.intc.bitwidth),
    "unsigned int": ir.IntType(nb_types.uintc.bitwidth),
    "int32_t": ir.IntType(32),
    "uint32_t": ir.IntType(32),
    "int64_t": ir.IntType(64),
    "uint64_t": ir.IntType(64),
    "long": ir.IntType(nb_types.long_.bitwidth),
    "unsigned long": ir.IntType(nb_types.ulong.bitwidth),
    "long long": ir.IntType(nb_types.longlong.bitwidth),
    "unsigned long long": ir.IntType(nb_types.ulonglong.bitwidth),
    "float": ir.FloatType(),
    "double": ir.DoubleType(),
}


def cpp2ir(val):
    try:
        return _cpp2ir[val]
    except KeyError:
        if val.startswith("std::vector"):
            ## TODO should be possible to obtain the vector length from the CPPDataMember val
            type_arr = ir.VectorType(cpp2ir(resolve_std_vector(val)), 3)
            return type_arr
        elif val != "char *" and val[-1] == "*":
            if val.startswith("const"):
                return ir.PointerType(cpp2ir(resolve_const_types(val)))
            type_2 = _cpp2ir[val[:-2]]
            return ir.PointerType(type_2)


#
# C++ function pointer -> Numba
#
class CppFunctionNumbaType(nb_types.Callable):
    targetdescr = nb_reg.cpu_target
    requires_gil = False

    def __init__(self, func, is_method=False):
        super(CppFunctionNumbaType, self).__init__("CppFunction(%s)" % str(func))

        self.sig = None
        self._func = func
        self._is_method = is_method

        self._signatures = list()
        self._impl_keys = dict()
        self._arg_set_matched = tuple()
        self.ret_type = None

    def is_precise(self):
        return True  # by definition

    def get_call_type(self, context, args, kwds):
        try:
            return self._impl_keys[args].sig
        except KeyError:
            pass

        ol = CppFunctionNumbaType(
            self._func.__overload__(numba_arg_convertor(args)), self._is_method
        )

        thistype = None
        if self._is_method:
            thistype = nb_types.voidptr

        self.ret_type = cpp2numba(ol._func.__cpp_reflex__(cpp_refl.RETURN_TYPE))
        ol.sig = nb_typing.Signature(
            return_type=self.ret_type, args=args, recvr=thistype
        )

        extsig = ol.sig
        if self._is_method:
            self.ret_type = ol.sig.return_type
            args = (nb_types.voidptr, *args)
            extsig = nb_typing.Signature(
                return_type=ol.sig.return_type, args=args, recvr=None
            )

        self._impl_keys[args] = ol
        self._arg_set_matched = numba_arg_convertor(args)

        # objects that C++ takes by value need the 'byval' attribute on the
        # pointer that Numba holds, b/c the ABI passes them in memory
        offset = 1 if self._is_method else 0  # the 'this' pointer
        params = cpp_parameter_types(ol._func.__doc__)
        have_params = params is not None and len(params) == len(ol.sig.args)
        byval_args = set()
        if have_params:
            for i, argtype in enumerate(ol.sig.args):
                if is_byval_object_arg(argtype, params[i]):
                    byval_args.add(i + offset)
                else:
                    check_object_value_arg(argtype, params[i], self._func)

        # Numba arrays: C++ sees a raw pointer to the buffer, never the Numba
        # array struct. Anything else would be handed the struct's first word
        # (the meminfo) as the argument, which silently corrupts memory.
        array_args = dict()
        for i, argtype in enumerate(ol.sig.args):
            if not isinstance(argtype, nb_types.Array):
                continue
            check_array_pointer_arg(
                argtype, params[i] if have_params else None, self._func
            )
            array_args[i + offset] = argtype

        @nb_iutils.lower_builtin(ol, *args)
        def lower_external_call(
            context,
            builder,
            sig,
            args,
            ty=nb_types.ExternalFunctionPointer(extsig, ol.get_pointer),
            pyval=self._func,
            is_method=self._is_method,
            byval_args=byval_args,
            array_args=array_args,
        ):
            ptrval = context.add_dynamic_addr(
                builder, ty.get_pointer(pyval), info=str(pyval)
            )

            if array_args:
                args = list(args)
                for i, aty in array_args.items():
                    ary = context.make_array(aty)(context, builder, value=args[i])
                    args[i] = ary.data

            if byval_args or array_args:
                fnty = ir.FunctionType(
                    context.get_value_type(sig.return_type), [a.type for a in args]
                )
                fptr = builder.bitcast(ptrval, ir.PointerType(fnty))
                return builder.call(
                    fptr, args, arg_attrs={i: ("byval",) for i in byval_args}
                )

            ptrty = context.get_function_pointer_type(ty)
            fptr = builder.bitcast(ptrval, ptrty)
            return context.call_function_pointer(builder, fptr, args)

        return ol.sig

    def get_call_signatures(self):
        return list(self._signatures), False

    def get_impl_key(self, sig):
        return self._impl_keys[sig.args]

    # TODO: Remove the redundancy of __overload__ matching and use this function
    # to only obtain the address given the matched overload
    def get_pointer(self, func):
        if func is None:
            func = self._func

        ol = func.__overload__(numba_arg_convertor(self.sig.args))

        address = cppjit.addressof(ol)
        if not address:
            raise RuntimeError("unresolved address for %s" % str(ol))
        return address

    @property
    def key(self):
        return self._func


@nb_ext.typeof_impl.register(cpp_types.Function)
def typeof_function(val, c):
    return CppFunctionNumbaType(val)


@nb_ext.typeof_impl.register(cpp_types.Template)
def typeof_template(val, c):
    if hasattr(val, "__overload__"):
        return CppFunctionNumbaType(val)
    raise RuntimeError("only function templates supported")


@nb_ext.register_model(CppFunctionNumbaType)
class CppFunctionModel(nb_dm.models.PrimitiveModel):
    def __init__(self, dmm, fe_type):
        # the function pointer of this overload can not be exactly typed, but
        # only the storage size is relevant, so simply use a void*
        be_type = ir.PointerType(dmm.lookup(nb_types.void).get_value_type())
        super(CppFunctionModel, self).__init__(dmm, fe_type, be_type)


@nb_iutils.lower_constant(CppFunctionNumbaType)
def constant_function_pointer(context, builder, ty, pyval):
    # The lowering of the actual overload is handled dynamically (see
    # lower_external_call), so the constant itself is never used. It does need
    # to be a value of the model's type, though: Numba stores it in a variable
    # when e.g. a parfor hoists the global into its gufunc.
    return ir.Constant(context.get_value_type(ty), None)


#
# C++ method / data member -> Numba
#
def _opaque_storage_type(cpptype):
    """A Numba stand-in for a C++ type that has no Numba equivalent.

    The stand-in is a tuple of bytes of the same size as the C++ type, so that
    a struct model built from it reserves the right amount of storage and the
    members that *do* map keep their positions. It is never loaded: data member
    access goes through the recorded offsets (see ImplClassModel.get).
    """

    try:
        size = cppjit.sizeof(cpptype)
    except Exception:
        size = 0
    return nb_types.UniTuple(nb_types.uint8, max(1, size))


class CppDataMemberInfo(object):
    __slots__ = ["f_name", "f_offset", "f_cpptype", "f_nbtype", "f_irtype", "f_opaque"]

    def __init__(self, name, offset, cpptype):
        self.f_name = name
        self.f_offset = offset
        self.f_cpptype = cpptype

        # A data member of a type that Numba does not know about must not make
        # the whole class unusable: the class' methods, and its other data
        # members, can still be perfectly callable/readable from nopython mode.
        # Such a member is kept as opaque storage; reading it raises a typing
        # error (see CppClassFieldResolver).
        try:
            nbtype = cpp2numba(cpptype)
        except Exception:
            nbtype = None
        try:
            irtype = cpp2ir(cpptype)
        except Exception:
            irtype = None

        self.f_opaque = nbtype is None or irtype is None
        if self.f_opaque:
            self.f_nbtype = _opaque_storage_type(cpptype)
            self.f_irtype = None
        else:
            self.f_nbtype = nbtype
            self.f_irtype = irtype


#
# Constructing a C++ object from nopython mode
#
# A C++ constructor has no address of its own that compiled code could call,
# so a tiny extern "C" thunk is emitted per class and argument list, which
# placement-news the object into storage Numba hands it.
#
_ctor_thunks = dict()
_ctor_thunk_count = 0


def _ctor_thunk_names():
    global _ctor_thunk_count
    _ctor_thunk_count += 1
    return _ctor_thunk_count


def _cpp_type_name(scope):
    return scope.__cpp_name__


def _type_trait(scope, trait, default=False):
    try:
        cppjit.include("type_traits")
        return bool(getattr(cppjit.gbl.std, trait)[_cpp_type_name(scope)].value)
    except Exception:
        return default


def _alignof(scope):
    try:
        cppjit.include("type_traits")
        return int(cppjit.gbl.std.alignment_of[_cpp_type_name(scope)].value)
    except Exception:
        return 16  # max_align_t; safe for anything not over-aligned


def ctor_param_type(nbtype):
    """The C++ parameter spelling for a Numba type, exact in size and ABI.

    Deliberately not numba2cpp(): that one maps an integer literal to 'int' to
    help overload resolution along, which would not agree with the 64-bit value
    Numba actually hands over. The thunk's parameters have to match the lowered
    values exactly; C++ then converts to whatever the constructor wants.
    """

    if isinstance(nbtype, nb_types.Literal):
        nbtype = nbtype.literal_type
    if isinstance(nbtype, CppClassNumbaType):
        return _cpp_type_name(nbtype.get_scope()) + " &"
    try:
        return _numba2cpp[nbtype]
    except KeyError:
        raise nb_errors.TypingError(
            "no C++ equivalent for constructor argument of type '%s'" % (nbtype,)
        )


def ctor_thunk_address(scope, cpp_params):
    """Address of an extern "C" thunk that constructs 'scope' in place."""

    key = (_cpp_type_name(scope), tuple(cpp_params))
    try:
        return _ctor_thunks[key]
    except KeyError:
        pass

    decl = ", ".join("%s a%d" % (t, i) for i, t in enumerate(cpp_params))
    use = ", ".join("a%d" % i for i in range(len(cpp_params)))
    params = "void* self" + (", " + decl if decl else "")

    # an aggregate has no constructor to call: it is brace-initialised
    forms = ["{%s}", "(%s)"]
    if not scope.__cpp_reflex__(cpp_refl.IS_AGGREGATE):
        forms.reverse()

    address = 0
    for form in forms:
        # a fresh name per attempt: a form that does not compile must not get
        # in the way of the next one with a redefinition
        name = "__cppjit_numba_construct_%d" % _ctor_thunk_names()
        code = '#include <new>\nextern "C" void %s(%s) { new (self) %s%s; }' % (
            name,
            params,
            _cpp_type_name(scope),
            form % use,
        )
        try:
            if not cppjit.cppdef(code):
                continue
            address = cppjit.addressof(getattr(cppjit.gbl, name))
        except Exception:
            address = 0
        if address:
            break

    if not address:
        raise nb_errors.TypingError(
            "no usable C++ constructor %s(%s)"
            % (_cpp_type_name(scope), ", ".join(cpp_params))
        )

    _ctor_thunks[key] = address
    return address


class CppConstructor(object):
    """Lowering key for one construction of one class."""

    __slots__ = ["sig"]

    def __init__(self):
        self.sig = None


#
# C++ class -> Numba
#
class CppClassNumbaType(CppFunctionNumbaType):
    def __init__(self, scope, qualifier):
        addr = None
        cppinstance_val = None
        if qualifier == Qualified.instance:
            addr = cppjit.addressof(scope)
            cppinstance_val = scope
            scope = type(scope)
            qualifier = Qualified.default
        super(CppClassNumbaType, self).__init__(scope.__init__)
        self.name = "CppClass(%s)" % scope.__cpp_name__  # overrides value in Type
        self._scope = scope
        self._qualifier = qualifier
        self._cppinstanceval = cppinstance_val
        self._addr = addr

    def get_scope(self):
        return self._scope

    def get_qualifier(self):
        return self._qualifier

    def get_call_type(self, context, args, kwds):
        if self._qualifier == Qualified.klass:
            return self.get_construct_type(context, args, kwds)
        sig = super(CppClassNumbaType, self).get_call_type(context, args, kwds)
        self.sig = sig
        return sig

    def get_construct_type(self, context, args, kwds):
        """Calling the class itself constructs an object of it."""

        try:
            return self._impl_keys[args].sig
        except KeyError:
            pass

        scope = self._scope
        if not _type_trait(scope, "is_trivially_destructible"):
            raise nb_errors.TypingError(
                "%s is not trivially destructible, so it can not be constructed "
                "in nopython mode: its destructor would never run" % self.name
            )

        # a tuple argument is spread over the constructor's parameters, which is
        # how an aggregate such as std::array is filled in (a Python list can
        # not be: it is a Numba container, not a C++ one)
        plan, flat = [], []
        for i, argtype in enumerate(args):
            if isinstance(argtype, nb_types.BaseTuple):
                plan.append((i, len(argtype)))
                flat.extend(argtype)
            elif isinstance(argtype, (nb_types.List, nb_types.ListType)):
                raise nb_errors.TypingError(
                    "a list can not be handed to a C++ constructor in nopython "
                    "mode; use a tuple, as in %s((1.0, 2.0, 3.0))" % self.name
                )
            else:
                plan.append((i, None))
                flat.append(argtype)

        cpp_params = [ctor_param_type(a) for a in flat]
        address = ctor_thunk_address(scope, cpp_params)

        rettype = typeof_scope(scope, context, Qualified.default)
        key = CppConstructor()
        key.sig = nb_typing.Signature(return_type=rettype, args=args, recvr=None)
        self._impl_keys[args] = key

        size = cppjit.sizeof(scope)
        align = _alignof(scope)

        @nb_iutils.lower_builtin(key, *args)
        def lower_construct(
            context,
            builder,
            sig,
            args,
            address=address,
            size=size,
            align=align,
            plan=plan,
            rettype=rettype,
        ):
            storage = nb_cgu.alloca_once(builder, ir.ArrayType(ir_byte, size))
            storage.align = align
            obj = builder.bitcast(storage, ir_voidptr)

            call_args = [obj]
            for i, count in plan:
                if count is None:
                    call_args.append(args[i])
                else:
                    call_args.extend(nb_cgu.unpack_tuple(builder, args[i], count))

            fnty = ir.FunctionType(ir.VoidType(), [a.type for a in call_args])
            ptrval = context.add_dynamic_addr(builder, address, info="C++ ctor")
            builder.call(builder.bitcast(ptrval, ir.PointerType(fnty)), call_args)

            model = nb_dm.default_manager.lookup(rettype)
            return builder.bitcast(obj, model.get_value_type())

        return key.sig

    def is_precise(self):
        return True

    @property
    def key(self):
        return (self._scope, self._qualifier)


@nb_tmpl.infer_getattr
class CppClassFieldResolver(nb_tmpl.AttributeTemplate):
    key = CppClassNumbaType

    def generic_resolve(self, typ, attr):
        if typ.get_qualifier() == Qualified.klass:
            # the class itself, not an object of it: its instance members are
            # not reachable, and in particular __call__ must not be found here,
            # or calling the class would run operator() instead of constructing
            return None

        ft = typ.__dict__.get(attr, None)
        if ft is not None:
            return ft

        try:
            f = getattr(typ._scope, attr)
        except AttributeError:
            f = None

        # a templated member function is a Template, not a Function, but it
        # resolves to an overload the same way once the arguments are known
        if isinstance(f, cpp_types.Function) or (
            isinstance(f, cpp_types.Template) and hasattr(f, "__overload__")
        ):
            ft = CppFunctionNumbaType(f, is_method=True)

        f = typ._scope.__dict__.get(attr, None)
        if isinstance(f, cpp_types.DataMember):
            ct = f.__cpp_reflex__(cpp_refl.TYPE)
            try:
                ft = cpp2numba(ct)
            except Exception:
                raise nb_errors.TypingError(
                    "data member '%s' of %s has type '%s', which has no Numba "
                    "equivalent; it can not be read in nopython mode"
                    % (attr, typ.name, ct)
                )

        if ft is not None:
            typ.__dict__[attr] = ft

        return ft


#
# C++ operator[] -> Numba getitem/setitem
#
def _resolve_subscript(typ, context=None):
    """The CppFunctionNumbaType for operator[] of 'typ', or None.

    The same instance is handed out every time (it is cached on the Numba
    type), which is what lets the lowering find the overload that typing
    resolved.
    """

    if not isinstance(typ, CppClassNumbaType):
        return None
    return CppClassFieldResolver(context).generic_resolve(typ, "__getitem__")


def _subscript_signature(ft, idxtype):
    """The (this, index) signature operator[] was registered under."""

    args = (nb_types.voidptr, idxtype)
    return nb_typing.Signature(
        return_type=ft._impl_keys[args].sig.return_type, args=args, recvr=None
    )


def _lower_subscript(context, builder, objtype, idxtype, obj, idx):
    """Call operator[]; returns the (pointer-typed) reference it yields."""

    ft = _resolve_subscript(objtype)
    msig = _subscript_signature(ft, idxtype)
    impl = context.get_function(ft, msig)
    return impl(builder, [builder.bitcast(obj, ir_voidptr), idx]), msig.return_type


@nb_tmpl.infer_global(operator.getitem)
class CppClassGetItem(nb_tmpl.AbstractTemplate):
    def generic(self, args, kws):
        if kws or len(args) != 2:
            return None

        objtype, idxtype = args
        ft = _resolve_subscript(objtype, self.context)
        if ft is None:
            return None

        ret = ft.get_call_type(self.context, (idxtype,), {}).return_type
        if isinstance(ret, nb_types.CPointer):
            # operator[] commonly returns a reference; hand back the value
            ret = ret.dtype
        return nb_typing.Signature(return_type=ret, args=args, recvr=None)


@nb_iutils.lower_builtin(operator.getitem, CppClassNumbaType, nb_types.Any)
def cppclass_getitem_impl(context, builder, sig, args):
    objtype, idxtype = sig.args
    res, retty = _lower_subscript(context, builder, objtype, idxtype, args[0], args[1])
    if isinstance(retty, nb_types.CPointer):
        res = builder.load(res)
    return nb_iutils.impl_ret_untracked(context, builder, sig.return_type, res)


@nb_tmpl.infer_global(operator.setitem)
class CppClassSetItem(nb_tmpl.AbstractTemplate):
    def generic(self, args, kws):
        if kws or len(args) != 3:
            return None

        objtype, idxtype, valtype = args
        ft = _resolve_subscript(objtype, self.context)
        if ft is None:
            return None

        ret = ft.get_call_type(self.context, (idxtype,), {}).return_type
        if not isinstance(ret, nb_types.CPointer):
            # without a reference there is nothing to assign through
            return None
        return nb_typing.Signature(
            return_type=nb_types.void, args=(objtype, idxtype, ret.dtype), recvr=None
        )


@nb_iutils.lower_builtin(
    operator.setitem, CppClassNumbaType, nb_types.Any, nb_types.Any
)
def cppclass_setitem_impl(context, builder, sig, args):
    objtype, idxtype, valtype = sig.args
    ptr, _ = _lower_subscript(context, builder, objtype, idxtype, args[0], args[1])
    builder.store(args[2], ptr)
    return context.get_dummy_value()


@nb_iutils.lower_getattr_generic(CppClassNumbaType)
def cppclass_getattr_impl(context, builder, typ, val, attr):
    # TODO: the following relies on the fact that numba will first lower the
    # field access, then immediately lower the call; and that the `val` loads
    # the struct representing the C++ object. Neither need be stable.
    if attr in typ._scope.__dict__ and isinstance(
        typ._scope.__dict__[attr], cpp_types.DataMember
    ):
        dm = typ._scope.__dict__[attr]
        ct = dm.__cpp_reflex__(cpp_refl.TYPE)
        offset = dm.__cpp_reflex__(cpp_refl.OFFSET)

        q = typ.get_qualifier()
        if q == Qualified.default:
            llval = builder.bitcast(val, ir_byteptr)
            pfc = builder.gep(llval, [ir.Constant(ir_intptr_t, offset)])
            pf = builder.bitcast(pfc, ir.PointerType(cpp2ir(ct)))
            return builder.load(pf)

        elif q == Qualified.value:
            model = nb_dm.default_manager.lookup(typ)
            return model.get(builder, val, attr)

        else:
            assert not "unknown qualified type"

        # TODO: easier with inttoptr and ptrtoint (cgutils.pointer_add)?
        llval = builder.bitcast(val, ir_byteptr)
        pfc = builder.gep(llval, [ir.Constant(ir_intptr_t, offset)])
        pf = builder.bitcast(pfc, ir.PointerType(cpp2ir(ct)))
        return builder.load(pf)

    # assume this is a method
    q = typ.get_qualifier()
    if q == Qualified.default:
        return builder.bitcast(val, ir_voidptr)

    elif q == Qualified.value:
        return None

    assert not "unknown qualified type"
    return None


class ImplAggregateValueModel(nb_dm.models.StructModel):
    def get(self, builder, val, pos):
        """Get a field at the given position/field name"""

        if isinstance(pos, str):
            pos = self.get_field_position(pos)

        # Use the offsets for direct addressing, rather than getting the elements
        # from the struct type.
        dmi = self._data_members[pos]

        stack = nb_cgu.alloca_once(builder, self.get_data_type())
        builder.store(val, stack)

        llval = builder.bitcast(stack, ir_byteptr)
        pfc = builder.gep(llval, [ir.Constant(ir_intptr_t, dmi.f_offset)])
        pf = builder.bitcast(pfc, ir.PointerType(dmi.f_irtype))

        return builder.load(pf)


class ImplClassValueModel(ImplAggregateValueModel):
    # TODO : Should the address have to be passed here and stored in meminfo
    # value: representation inside function body. Maybe stored in stack.
    #        The representation here are flexible.
    def get_value_type(self):
        return self.get_data_type()

    # data: representation used when storing into containers (e.g. arrays).
    def get_data_type(self):
        # The struct model relies on data being a POD, but for C++ objects, there
        # can be hidden data (e.g. vtable, thunks, or simply private members), and
        # the alignment of Cling and Numba also need not be the same. Therefore, the
        # struct is split in a series of byte members to get the total size right
        # and to allow addressing at the correct offsets.
        if self._data_type is None:
            self._data_type = ir.LiteralStructType(
                [ir_byte for i in range(self._sizeof)], packed=True
            )
        return self._data_type

    # return: representation used for return argument.
    def get_return_type(self):
        return self.get_data_type()


scope_numbatypes = (dict(), dict(), dict(), dict())


@nb_ext.typeof_impl.register(cpp_types.Scope)
def typeof_scope_value(val, c):
    """A C++ scope appearing as a value: a namespace, or a class to construct.

    An object of the class is typed by typeof_instance; here the class itself
    is meant, so it gets its own Numba type. Without that distinction calling
    it would be ambiguous with calling a functor's operator().
    """

    if val.__cpp_reflex__(cpp_refl.IS_NAMESPACE):
        return typeof_scope(val, c)
    return typeof_scope(val, c, Qualified.klass)


def typeof_scope(val, c, q=Qualified.default):
    is_instance = False
    cppinstance_val = None
    if q == Qualified.instance:
        cppinstance_val = val
        val = type(val)
        q = Qualified.default
        is_instance = True

    global scope_numbatypes

    try:
        return scope_numbatypes[q][val]
    except KeyError:
        pass

    if val.__cpp_reflex__(cpp_refl.IS_NAMESPACE):
        cnt = nb_types.Module(val)
        scope_numbatypes[Qualified.default][val] = cnt
        return cnt

    class ImplClassType(CppClassNumbaType):
        pass

    if q == Qualified.klass:
        # the class is a compile-time constant; it carries no data
        cnt = ImplClassType(val, q)
        scope_numbatypes[q][val] = cnt
        nb_ext.register_model(ImplClassType)(nb_dm.models.OpaqueModel)
        return cnt

    if is_instance:
        cnt = ImplClassType(cppinstance_val, Qualified.instance)
    else:
        cnt = ImplClassType(val, q)

    scope_numbatypes[q][val] = cnt

    # If anything below fails the scope must not stay half-registered in the
    # cache: a later lookup would hand out a type that has no data model.
    try:
        # declare data members to Numba
        data_members = list()
        member_methods = dict()

        for name, field in val.__dict__.items():
            if isinstance(field, cpp_types.DataMember):
                data_members.append(
                    CppDataMemberInfo(
                        name,
                        field.__cpp_reflex__(cpp_refl.OFFSET),
                        field.__cpp_reflex__(cpp_refl.TYPE),
                    )
                )
            elif isinstance(field, cpp_types.Function):
                member_methods[name] = field.__cpp_reflex__(cpp_refl.RETURN_TYPE)

        # TODO: this refresh is needed b/c the scope type is registered as a
        # callable after the tracing started; no idea of the side-effects ...
        nb_reg.cpu_target.typing_context.refresh()

        # create a model description for Numba
        if q == Qualified.default:

            @nb_ext.register_model(ImplClassType)
            class ImplClassModel(nb_dm.models.StructModel):
                def __init__(self, dmm, fe_type):
                    self._data_members = data_members
                    self._member_methods = member_methods

                    # TODO: eventually we need not derive from StructModel
                    members = [(dmi.f_name, dmi.f_nbtype) for dmi in data_members]
                    nb_dm.models.StructModel.__init__(self, dmm, fe_type, members)

                # proxies are always accessed by pointer, which are not composites
                def traverse(self, builder):
                    return []

                def traverse_models(self):
                    return []

                def traverse_types(self):
                    return [self._fe_type]  # from StructModel

                # data: representation used when storing into containers (e.g. arrays).
                # TODO ...

                # value: representation inside function body. Maybe stored in stack.
                #        The representation here are flexible.
                def get_value_type(self):
                    # the C++ object, b/c through a proxy, is always accessed by pointer; it is
                    # represented as a pointer to POD to allow indexing by Numba for data member
                    # type checking, but the address offsetting for loading data member values is
                    # independent (see get(), below), so the exact layout need not match a POD

                    # TODO: this doesn't work for real PODs, b/c those are unpacked into their elements
                    # and passed through registers
                    return ir.PointerType(super(ImplClassModel, self).get_value_type())

                # argument: representation used for function argument. Needs to be builtin type,
                #           but unlike other Numba composites, C++ proxies are not flattened.
                def get_argument_type(self):
                    return self.get_value_type()

                def as_argument(self, builder, value):
                    return value

                def from_argument(self, builder, value):
                    return value

                # return: representation used for return argument.
                # TODO ...

                # access to public data members
                def get(self, builder, val, pos):
                    """Get a field at the given position/field name"""

                    if isinstance(pos, str):
                        pos = self.get_field_position(pos)

                    dmi = self._data_members[pos]

                    llval = builder.bitcast(val, ir_byteptr)
                    pfc = builder.gep(llval, [ir.Constant(ir_intptr_t, dmi.f_offset)])
                    pf = builder.bitcast(pfc, ir.PointerType(dmi.f_irtype))

                    return builder.load(pf)

        elif q == Qualified.value:
            if val.__cpp_reflex__(cpp_refl.IS_AGGREGATE):

                @nb_ext.register_model(ImplClassType)
                class ImplClassModel(ImplAggregateValueModel):
                    pass
            else:

                @nb_ext.register_model(ImplClassType)
                class ImplClassModel(ImplClassValueModel):
                    pass

            def init(self, dmm, fe_type, sz=cppjit.sizeof(val)):
                self._data_members = data_members
                self._member_methods = member_methods
                self._sizeof = sz

                # TODO: this code exists purely to be able to use the indexing and hierarchy
                # of the base class StructModel, which isn't much of a reason
                members = [(dmi.f_name, dmi.f_nbtype) for dmi in data_members]
                nb_dm.models.StructModel.__init__(self, dmm, fe_type, members)

            ImplClassModel.__init__ = init

        else:
            assert not "unknown qualified type"

        # Python proxy unwrapping for arguments into the Numba trace
        @nb_ext.unbox(ImplClassType)
        def unbox_instance(typ, obj, c):
            global cppjit_as_voidptr

            ptrty = ir.PointerType(ir.FunctionType(ir_voidptr, [ir_voidptr]))
            ptrval = c.context.add_dynamic_addr(
                c.builder, cppjit_as_voidptr, info="Instance_AsVoidPtr"
            )
            fp = c.builder.bitcast(ptrval, ptrty)

            vptr = c.context.call_function_pointer(c.builder, fp, [obj])
            model = nb_dm.default_manager.lookup(typ)
            pobj = c.builder.bitcast(vptr, model.get_argument_type())

            return nb_ext.NativeValue(pobj, is_error=None, cleanup=None)

        def make_implclass(context, builder, typ, **kwargs):
            return nb_cgu.create_struct_proxy(typ)(context, builder, **kwargs)

        # C++ object to Python proxy wrapping for returns from Numba trace
        @nb_ext.box(ImplClassType)
        def box_instance(typ, val, c):
            assert not "requires object model and passing of intact object, not memberwise copy"

            global cppjit_from_voidptr

            if isinstance(val, ir.Constant):
                if val.constant == ir.Undefined:
                    assert not "Value passed to instance boxing is undefined"
                    return NULL  # noqa: F821

            implclass = make_implclass(c.context, c.builder, typ)
            classobj = c.pyapi.unserialize(c.pyapi.serialize_object(cpp_types.Instance))

            box_list = []

            model = implclass._datamodel  # noqa: F841
            cfr = CppClassFieldResolver(c.context)

            for i in typ._scope.__dict__:
                if isinstance(cfr.generic_resolve(typ, i), nb_types.Type):
                    box_list.append(
                        c.box(cfr.generic_resolve(typ, i), getattr(implclass, i))
                    )

            box_res = c.pyapi.call_function_objargs(classobj, tuple(box_list))
            # Required for nopython mode, numba nrt requres each member box call to decref
            # since it steals the reference
            for i in box_list:
                c.pyapi.decref(i)

            return box_res

    except Exception:
        del scope_numbatypes[q][val]
        raise

    return cnt


#
# C++ instance -> Numba
#
@nb_ext.typeof_impl.register(cpp_types.Instance)
def typeof_instance(val, c):
    global scope_numbatypes

    try:
        return scope_numbatypes[Qualified.default][type(val)]
    except KeyError:
        pass
    # Pass the val itself to obtain Cling address of the CPPInstance for reference to C++ objects
    return typeof_scope(val, c, Qualified.instance)
