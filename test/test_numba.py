import math
import os
import time

from pytest import mark, raises
from support import IS_LINUX_ARM, IS_VALGRIND

try:
    import numba

    has_numba = True
except ImportError:
    has_numba = False

if IS_LINUX_ARM and IS_VALGRIND:
    has_numba = False


class TestREFLEX:
    def setup_class(cls):
        import cppjit.reflex  # noqa: F401

    def test01_instance_box_unbox(self):
        """Access to box/unbox methods"""

        import cppjit

        assert cppjit.addressof("Instance_AsVoidPtr")
        assert cppjit.addressof("Instance_FromVoidPtr")

        with raises(TypeError):
            cppjit.addressof("doesnotexist")

    def test02_method_reflection(self):
        """Method reflection tooling"""

        import cppjit
        import cppjit.reflex as r

        cppjit.cppdef("""\
        namespace ReflexTest {
        int free1() { return 42; }
        double free2() { return 42.; }

        class MyData_m1 {};
        }""")

        ns = cppjit.gbl.ReflexTest

        assert ns.free1.__cpp_reflex__(r.RETURN_TYPE) == "int"
        assert ns.free2.__cpp_reflex__(r.RETURN_TYPE) == "double"

        assert ns.MyData_m1.__init__.__cpp_reflex__(r.RETURN_TYPE) == ns.MyData_m1
        assert (
            ns.MyData_m1.__init__.__cpp_reflex__(r.RETURN_TYPE, r.OPTIMAL)
            == ns.MyData_m1
        )
        assert (
            ns.MyData_m1.__init__.__cpp_reflex__(r.RETURN_TYPE, r.AS_TYPE)
            == ns.MyData_m1
        )
        assert (
            ns.MyData_m1.__init__.__cpp_reflex__(r.RETURN_TYPE, r.AS_STRING)
            == "ReflexTest::MyData_m1"
        )

    def test03_datamember_reflection(self):
        """Data member reflection tooling"""

        import cppjit
        import cppjit.reflex as r

        cppjit.cppdef("""\
        namespace ReflexTest {
        class MyData_d1 {
        public:
           int    m_int;
           double m_double;
        }; }""")

        ns = cppjit.gbl.ReflexTest

        assert ns.MyData_d1.__dict__["m_int"].__cpp_reflex__(r.TYPE) == "int"
        assert ns.MyData_d1.__dict__["m_double"].__cpp_reflex__(r.TYPE) == "double"

        d = ns.MyData_d1()
        daddr = cppjit.addressof(d)
        assert ns.MyData_d1.__dict__["m_int"].__cpp_reflex__(r.OFFSET) == 0
        assert (
            ns.MyData_d1.__dict__["m_double"].__cpp_reflex__(r.OFFSET)
            == cppjit.addressof(d, "m_double") - daddr
        )


@mark.skipif(has_numba == False, reason="numba not found")
class TestNUMBA:
    def setup_class(cls):
        import cppjit.numba_ext  # noqa: F401

    def compare(self, go_slow, go_fast, N, *args):
        t0 = time.time()
        for i in range(N):
            go_slow(*args)
        slow_time = time.time() - t0

        t0 = time.time()
        for i in range(N):
            go_fast(*args)
        fast_time = time.time() - t0

        return fast_time < slow_time

    def test01_compiled_free_func(self):
        """Numba-JITing of a compiled free function"""

        import cppjit
        import numpy as np

        def go_slow(a):
            trace = 0.0
            for i in range(a.shape[0]):
                trace += math.tanh(a[i, i])
            return a + trace

        @numba.jit(nopython=True)
        def go_fast(a):
            trace = 0.0
            for i in range(a.shape[0]):
                trace += cppjit.gbl.tanh(a[i, i])
            return a + trace

        x = np.arange(100, dtype=np.float64).reshape(10, 10)

        assert (go_fast(x) == go_slow(x)).all()
        assert self.compare(go_slow, go_fast, 300000, x)

    def test02_JITed_template_free_func(self):
        """Numba-JITing of Cling-JITed templated free function"""

        import cppjit
        import numpy as np

        cppjit.cppdef(r"""\
        template<class T>
        T add42(T t) {
            return T(t+42);
        }""")

        def add42(t):
            return type(t)(t + 42)

        def go_slow(a):
            trace = 0.0
            for i in range(a.shape[0]):
                trace += add42(a[i, i]) + add42(int(a[i, i]))
            return a + trace

        @numba.jit(nopython=True)
        def go_fast(a):
            trace = 0.0
            for i in range(a.shape[0]):
                trace += cppjit.gbl.add42(a[i, i]) + cppjit.gbl.add42(int(a[i, i]))
            return a + trace

        x = np.arange(100, dtype=np.float64).reshape(10, 10)

        assert (go_fast(x) == go_slow(x)).all()
        assert self.compare(go_slow, go_fast, 100000, x)

    def test03_proxy_argument_for_field(self):
        """Numba-JITing of a free function taking a proxy argument for field access"""

        import cppjit
        import numpy as np

        cppjit.cppdef(r"""\
        struct MyNumbaData03 {
            MyNumbaData03(int64_t i1, int64_t i2) : fField1(i1), fField2(i2) {}
            int64_t fField1;
            int64_t fField2;
        };""")

        def go_slow(a, d):
            trace = 0.0
            for i in range(a.shape[0]):
                trace += d.fField1 + d.fField2
            return a + trace

        @numba.jit(nopython=True)
        def go_fast(a, d):
            trace = 0.0
            for i in range(a.shape[0]):
                trace += d.fField1 + d.fField2
            return a + trace

        # note: need a sizable array to outperform given the unboxing overhead
        x = np.arange(10000, dtype=np.float64).reshape(100, 100)
        d = cppjit.gbl.MyNumbaData03(42, 27)

        assert (go_fast(x, d) == go_slow(x, d)).all()
        assert self.compare(go_slow, go_fast, 10000, x, d)

    def test04_proxy_argument_for_method(self):
        """Numba-JITing of a free function taking a proxy argument for method access"""

        import cppjit
        import numpy as np

        cppjit.cppdef(r"""\
        struct MyNumbaData04 {
            MyNumbaData04(int64_t i) : fField(i) {}
            int64_t get_field() { return fField; }
            int64_t fField;
        };""")

        def go_slow(a, d):
            trace = 0.0
            for i in range(a.shape[0]):
                trace += d.get_field()
            return a + trace

        @numba.jit(nopython=True)
        def go_fast(a, d):
            trace = 0.0
            for i in range(a.shape[0]):
                trace += d.get_field()
            return a + trace

        # note: need a sizable array to outperform given the unboxing overhead
        x = np.arange(10000, dtype=np.float64).reshape(100, 100)
        d = cppjit.gbl.MyNumbaData04(42)

        assert (go_fast(x, d) == go_slow(x, d)).all()
        assert self.compare(go_slow, go_fast, 10000, x, d)

    def test05_multiple_arguments_function(self):
        """Numba-JITing of functions with multiple arguments"""

        import cppjit
        import numpy as np

        cppjit.cppdef("""
               double add_double(double a, double b, double c) {
                   double d = a + b + c;
                   return d;
                   }
               """)

        @numba.njit()
        def loop_add(x):
            sum = 0
            for row in x:
                sum += cppjit.gbl.add_double(row[0], row[1], row[2])
            return sum

        x = np.arange(3000, dtype=np.float64).reshape(1000, 3)
        sum = 0
        for row in x:
            sum += row[0] + row[1] + row[2]

        assert sum == loop_add(x)

    def test06_multiple_arguments_template_freefunction(self):
        """Numba-JITing of a free template function that recieves more than one template arg"""

        import cppjit
        import numpy as np

        cppjit.cppdef("""
                namespace NumbaSupportExample {
                template<typename T1>
                T1 add(T1 a, T1 b) { return a + b; }
                }""")

        @numba.jit(nopython=True)
        def tma(x):
            sum = 0
            for row in x:
                sum += cppjit.gbl.NumbaSupportExample.add(row[0], row[1])
            return sum

        x = np.arange(2000, dtype=np.float64).reshape(1000, 2)
        sum = 0
        for row in x:
            sum += row[0] + row[1]

        assert sum == tma(x)

    def test07_datatype_mapping(self):
        """Numba-JITing of various data types"""

        import cppjit

        @numba.jit(nopython=True)
        def access_field(d):
            return d.fField

        code = """\
        namespace NumbaDTT {
        struct M%d { M%d(%s f) : fField(f) {};
             %s buf, fField;
        }; }"""

        cppjit.cppdef("namespace NumbaDTT { }")
        ns = cppjit.gbl.NumbaDTT

        types = (
            # 'int8_t', 'uint8_t',     # TODO b/c check using return type fails
            "short",
            "unsigned short",
            "int",
            "unsigned int",
            "int32_t",
            "uint32_t",
            "int64_t",
            "uint64_t",
            "long",
            "unsigned long",
            "long long",
            "unsigned long long",
            "float",
            "double",
        )

        nl = cppjit.gbl.std.numeric_limits
        for i, ntype in enumerate(types):
            cppjit.cppdef(code % (i, i, ntype, ntype))
            for m in ("min", "max"):
                val = getattr(nl[ntype], m)()
                assert access_field(getattr(ns, "M%d" % i)(val)) == val

    def test08_object_returns(self):
        """Numba-JITing of a function that returns an object"""

        import cppjit
        import numpy as np

        cppjit.cppdef(r"""\
        struct MyNumbaData06 {
            MyNumbaData06(int64_t i1) : fField(i1) {}
            int64_t fField;
        };

        MyNumbaData06 get_numba_data_06() { return MyNumbaData06(42); }
        """)

        def go_slow(a):
            trace = 0.0
            for i in range(a.shape[0]):
                trace += cppjit.gbl.get_numba_data_06().fField
            return a + trace

        @numba.jit(nopython=True)
        def go_fast(a):
            trace = 0.0
            for i in range(a.shape[0]):
                trace += cppjit.gbl.get_numba_data_06().fField
            return a + trace

        x = np.arange(100, dtype=np.float64).reshape(10, 10)

        assert (go_fast(x) == go_slow(x)).all()
        assert self.compare(go_slow, go_fast, 100000, x)

    def test09_non_typed_templates(self):
        """Numba-JITing of a free template function that recieves multiple template args with non types"""

        import cppjit
        import numpy as np

        cppjit.cppdef("""
                namespace NumbaSupportExample {
                template<typename T1, typename T2>
                double add(double a, T1 b, T2 c) { return a + b + c; }
                }""")

        @numba.jit(nopython=True)
        def tma(x):
            sum = 0
            for row in x:
                sum += cppjit.gbl.NumbaSupportExample.add(row[0], row[1], row[2])
            return sum

        x = np.arange(3000, dtype=np.float64).reshape(1000, 3)
        sum = 0
        for row in x:
            sum += row[0] + row[1] + row[2]

        assert sum == tma(x)

    def test10_returning_a_reference(self):
        import cppjit
        import numba
        import numpy as np

        cppjit.cppdef("""
        int64_t& ref_add(int64_t x, int64_t y) {
        int64_t c = x + y;
        static int64_t result = 0;
        result = c;
        return result;
        }
        """)

        def slow_add(X):
            i = 0
            k = []
            for row in X:
                k.append(row[0] + row[1])
                i = i + 1
            return k

        @numba.njit()
        def fast_add(X):
            res = []
            for row in X:
                a = row[0]
                b = row[1]
                k = cppjit.gbl.ref_add(a, b)
                res.append(k[0])
            return res

        X = np.arange(100, dtype=np.int64).reshape(50, 2)
        assert fast_add(X) == slow_add(X)

    def test11_ptr_ref_support(self):
        """Numba-JITing of a increment method belonging to a class, and also swaps the pointers and reflects the change on the python ctypes variables"""
        import ctypes
        import random

        import cppjit

        cppjit.cppdef("""
           namespace RefTest {
               class Box{
                   public:
                       long a;
                       long *b;
                       long *c;
                       Box(long i, long& j, long& k){
                       a = i;
                       b = &j;
                       c = &k;
                       }

                       void swap_ref(long &a, long &b) {
                            long temp = a;
                            a = b;
                            b = temp;
                        }

                       void inc(long* value) {
                        (*value)++;
                        }
                   };
               }
           """)

        ns = cppjit.gbl.RefTest
        assert ns.Box.__dict__["a"].__cpp_reflex__(cppjit.reflex.TYPE) == "long"
        assert ns.Box.__dict__["b"].__cpp_reflex__(cppjit.reflex.TYPE) == "long *"

        @numba.njit()
        def inc_b(d, k):
            for i in range(k):
                d.inc(d.b)

        @numba.njit()
        def inc_c(d, k):
            for i in range(k):
                d.inc(d.c)

        x = random.randint(1, 5000)
        y = random.randint(1, 5000)
        z = random.randint(1, 5000)
        b = ctypes.c_long(y)
        c = ctypes.c_long(z)

        d = ns.Box(x, b, c)
        k = 5000

        inc_b(d, k)
        inc_c(d, k)

        assert b.value == y + k
        assert c.value == z + k

        d.swap_ref(d.b, d.c)

        assert b.value == z + k
        assert c.value == y + k

    @mark.xfail(
        condition=IS_LINUX_ARM, run=False, reason="Crash in llvmlite on Linux ARM"
    )
    def test12_std_vector_pass_by_ref(self):
        """Numba-JITing of a method that performs scalar addition to a std::vector initialised through pointers"""

        import cppjit
        import numba
        import numpy as np

        cppjit.cppdef("""
        template<typename T>
        std::vector<T> make_vector(const std::vector<T>& v, std::vector<T> l) {
           std::vector<T> u(l);
           u.insert(u.end(), v.begin(), v.end());
           return u;
        }
           namespace RefTest {
               class BoxVector{
                    public:
                        std::vector<long>* a;

                        BoxVector() : a(new std::vector<long>()) {}
                        BoxVector(std::vector<long>* i) : a(i){}


                           void square_vec(){
                           for (auto& num : *a) {
                                num = num * num;
                            }
                        }

                            void add_2_vec(long k){
                           for (auto& num : *a) {
                                num = num + k;
                            }
                        }

                            void append_vector(const std::vector<long>& value) {
                                *a = make_vector(value, *a);
                            }
                       };
                   }
           """)
        ns = cppjit.gbl.RefTest

        @numba.njit()
        def add_vec_fast(d):
            for i in range(10000):
                d.add_2_vec(i)

        @numba.njit()
        def add_vec_slow(x):
            for i in range(10000):
                x = x + i
            return x

        @numba.njit()
        def square_vec_fast(d):
            for i in range(5):
                d.square_vec()

        @numba.njit()
        def square_vec_slow(x):
            for i in range(5):
                x = np.square(x)
            return x

        assert (
            ns.BoxVector.__dict__["a"].__cpp_reflex__(cppjit.reflex.TYPE)
            == "std::vector<long> *"
        )

        add_vec_fast(ns.BoxVector())
        square_vec_fast(ns.BoxVector())

        # We use b to run square_vec where the values must be < 4 to avoid exceeding longs max value
        a = np.random.randint(1, 100, size=10000, dtype=np.int64)
        b = np.random.randint(1, 4, size=10, dtype=np.int64)

        # std::vector no longer fill-constructs from a raw buffer; go via list
        x = cppjit.gbl.std.vector["long"](a.flatten().tolist())
        y = cppjit.gbl.std.vector["long"](b.flatten().tolist())

        t0 = time.time()
        add_vec_fast(ns.BoxVector(x))
        time_add_njit = time.time() - t0

        t0 = time.time()
        square_vec_fast(ns.BoxVector(y))
        time_square_njit = time.time() - t0

        t0 = time.time()
        np_add_res = add_vec_slow(a)
        time_add_normal = time.time() - t0

        t0 = time.time()
        np_square_res = square_vec_slow(b)
        time_square_normal = time.time() - t0

        assert (np.array(y) == np_square_res).all()
        assert (np.array(x) == np_add_res).all()

    def test13_std_vector_dot_product(self):
        """Numba-JITing of a dot_product method of a class that stores pointers to std::vectors on the python side"""
        import cppjit
        import cppjit.ll
        import cppjit.numba_ext
        import numba
        import numpy as np

        cppjit.cppdef("""
        namespace RefTest {
            class DotVector{
                private:
                    std::vector<long>* a;
                    std::vector<long>* b;

                public:
                    long g = 0;
                    long *res = &g;
                    DotVector(std::vector<long>* i, std::vector<long>* j) : a(i), b(j) {}

                    long self_dot_product() {
                        long result = 0;
                        size_t size = a->size();  // Cache the vector size
                        const long* data_a = a->data();
                        const long* data_b = b->data();

                        for (size_t i = 0; i < size; ++i) {
                            result += data_a[i] * data_b[i];
                        }
                        return result;
                    }

                    long dot_product(const std::vector<long>& vec1, const std::vector<long>& vec2) {
                                        long result = 0;
                                        for (size_t i = 0; i < vec1.size(); ++i) {
                                            result += vec1[i] * vec2[i];
                                        }
                                        return result;
                    }
                };
            }""")

        @numba.njit()
        def dot_product_fast(d):
            res = 0
            for i in range(10000):
                res += d.self_dot_product()
            return res

        def np_dot_product(x, y):
            res = 0
            for i in range(10000):
                res += np.dot(x, y)
            return res

        ns = cppjit.gbl.RefTest

        a = np.arange(20000, dtype=np.int64)
        b = np.arange(20000, dtype=np.int64)

        # TODO : Interestingly njit fails while passing a list of std.vectors because it
        #  cannot reflect element of reflected container: reflected list(reflected list(CppClass(std::vector<long>))<iv=None>)<iv=None>
        # vec_list = []
        # for i in a:
        #     vec_list.append([vector['long'](i[0]), vector['long'](i[1])])

        # std::vector no longer fill-constructs from a raw buffer; go via list
        x = cppjit.gbl.std.vector["long"](a.flatten().tolist())
        y = cppjit.gbl.std.vector["long"](b.flatten().tolist())
        d = ns.DotVector(x, y)
        dot_product_fast(d)
        res = 0

        t0 = time.time()
        njit_res = dot_product_fast(d)
        time_njit = time.time() - t0

        res = 0
        t0 = time.time()
        res = np_dot_product(x, y)
        time_np = time.time() - t0

        assert njit_res == res
        # assert (time_njit < time_np)

    @mark.skip(reason="Fails at ImplCLassType Boxing call in lowering")
    def test14_eigen_numba(self):
        """Numba-JITing of a function that uses a cppjit declared Eigen Vector"""

        import warnings

        import cppjit
        import cppjit.numba_ext
        import numba

        inc_paths = [
            os.path.join(os.path.sep, "usr", "include"),
            os.path.join(os.path.sep, "usr", "local", "include"),
        ]

        eigen_path = None
        for p in inc_paths:
            p = os.path.join(p, "eigen3")
            if os.path.exists(p):
                eigen_path = p

        cppjit.add_include_path(eigen_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cppjit.include("Eigen/Dense")

        # Define the templated function that takes Eigen objects
        cppjit.cppdef("""
        template<typename T>
        T multiply_scalar(T value, int64_t scalar) {
            return value * scalar;
        }
        """)

        cppjit.cppdef("""
        #include <iostream>
        #include <vector>
        namespace EigenFake {
        template <typename T, int Rows, int Cols>
        class Matrix {
        public:
            std::vector<T> data_;
            Matrix() {
                data_.resize(Rows * Cols);
            }
            Matrix(std::initializer_list<T> values) {
                if (values.size() != Rows * Cols) {
                throw std::runtime_error("Initializer list size does not match matrix dimensions.");
                }
                std::copy(values.begin(), values.end(), data_.begin());
            }

            T& operator()(int row, int col) {
                return data_[row * Cols + col];
            }

            const T& operator()(int row, int col) const {
                return data_[row * Cols + col];
            }
        };
        }
        """)

        @numba.jit(nopython=True)
        def mul_njit(m, x):
            matrix = cppjit.gbl.multiply_scalar(m, x)
            return matrix

        mat = cppjit.gbl.EigenFake.Matrix(int, 2, 2)
        mat = {1.0, 2.0, 3.0, 4.0}

        vector = cppjit.gbl.Eigen.VectorXd(2)
        vector[0] = 4.0
        vector[1] = 2.0
        vector[2] = 3.0
        matrix2 = cppjit.gbl.multiply_scalar(vector, 5)
        result = mul_njit(vector, 5)
        assert result == matrix2

    def test15_integer_literal_arguments(self):
        """Numba-JITing of a function called with Python integer constants"""

        import cppjit

        cppjit.cppdef(r"""\
        double numba_mixed15(double a, double b, double c,
                             int i1, int i2, int i3, double d) {
            return (a + b + c + d) * (i1 + i2 + i3);
        }""")

        I1, I2, I3 = 2, 3, 5

        @numba.jit(nopython=True)
        def go_fast(a, b):
            return cppjit.gbl.numba_mixed15(a, b, 0.25, I1, I2, I3, 0.75)

        assert go_fast(1.5, 2.5) == (1.5 + 2.5 + 0.25 + 0.75) * 10
        assert go_fast(1.5, 2.5) == cppjit.gbl.numba_mixed15(
            1.5, 2.5, 0.25, I1, I2, I3, 0.75
        )

    def test16_object_argument_by_value(self):
        """Numba-JITing of a template function taking an object by value"""

        import cppjit

        cppjit.cppdef(r"""\
        struct NumbaPoint16 {
            NumbaPoint16(double x, double y, double z) : fX(x), fY(y), fZ(z) {}
            double sum() const { return fX + fY + fZ; }
            double fX, fY, fZ;
        };

        template<typename T>
        double scaled_sum16(T t, double scale, int n) {
            return t.sum() * scale * n;
        }""")

        @numba.jit(nopython=True)
        def go_fast(p):
            return cppjit.gbl.scaled_sum16(p, 0.5, 4)

        p = cppjit.gbl.NumbaPoint16(1.0, 2.0, 3.0)

        assert go_fast(p) == 12.0
        assert go_fast(p) == cppjit.gbl.scaled_sum16(p, 0.5, 4)

    def test17_parallel_loop_call(self):
        """Numba-JITing of a parallel loop calling a free function"""

        import cppjit
        import numpy as np

        cppjit.cppdef(r"""\
        double numba_poly17(double x, double a, int n) {
            double r = 0.;
            for (int i = 0; i < n; ++i)
                r += a * x + i;
            return r;
        }""")

        A, N = 2.0, 3

        @numba.jit(nopython=True, parallel=True)
        def go_fast(x):
            out = np.empty_like(x)
            for i in numba.prange(x.size):
                out[i] = cppjit.gbl.numba_poly17(x[i], A, N)
            return out

        x = np.linspace(0.5, 10.0, 16)
        expected = np.array([cppjit.gbl.numba_poly17(v, A, N) for v in x])

        assert np.allclose(go_fast(x), expected)

    def test18_unmappable_data_members(self):
        """A data member with no Numba equivalent must not disable the class"""

        import cppjit

        cppjit.cppdef(r"""\
        #include <array>
        namespace NumbaTest18 {
            struct Opaque18 { double a, b, c, d; };

            struct Holder18 {
                Opaque18 fOpaque;              // no Numba equivalent
                std::array<double, 3> fArray;  // no Numba equivalent either
                int64_t fField;                // this one maps

                Holder18(int64_t i) : fOpaque{0., 0., 0., 0.}, fArray{1., 2., 3.}, fField(i) {}
                int64_t get_field() const { return fField; }
                double get_array(int i) const { return fArray[i]; }
            };
        }""")

        d = cppjit.gbl.NumbaTest18.Holder18(42)

        # methods remain callable from nopython mode
        @numba.njit()
        def call_methods(d, n):
            total = 0.0
            for _ in range(n):
                total += d.get_field() + d.get_array(1)
            return total

        assert call_methods(d, 3) == 3 * (42 + 2.0)

        # the data member that *does* map is still readable
        @numba.njit()
        def read_mappable(d):
            return d.fField

        assert read_mappable(d) == 42

        # reading an unmappable one is a typing error, not a KeyError
        @numba.njit()
        def read_unmappable(d):
            return d.fArray

        with raises(numba.core.errors.TypingError):
            read_unmappable(d)

        # ... and that failure must not have poisoned the registration
        assert read_mappable(d) == 42
        assert call_methods(d, 1) == 42 + 2.0

    def test19_array_to_raw_pointer(self):
        """A NumPy array passed to a C++ raw pointer parameter is the buffer itself"""

        import cppjit
        import numpy as np

        cppjit.cppdef(r"""\
        namespace NumbaTest19 {
            void bump19(double* x, int n, double by) {
                for (int i = 0; i < n; ++i) x[i] += by;
            }
            double sum19(const double* x, int n) {
                double s = 0.;
                for (int i = 0; i < n; ++i) s += x[i];
                return s;
            }
            double by_value19(std::vector<double> v) { return v.size(); }
        }""")

        ns = cppjit.gbl.NumbaTest19

        @numba.njit()
        def bump(x, by):
            ns.bump19(x, x.shape[0], by)
            return ns.sum19(x, x.shape[0])

        x = np.array([1.0, 2.0, 3.0])
        # the C++ side must see (and mutate) the array's own buffer
        assert bump(x, 1.0) == 9.0
        assert (x == np.array([2.0, 3.0, 4.0])).all()

        # a parameter that is not a raw pointer can not take the Numba array
        # struct; that must be a typing error, never a silent wrong answer
        @numba.njit()
        def by_value(x):
            return ns.by_value19(x)

        with raises(numba.core.errors.TypingError):
            by_value(x)

        # neither may a mismatched element type
        @numba.njit()
        def wrong_dtype(x):
            return ns.sum19(x, x.shape[0])

        with raises(numba.core.errors.TypingError):
            wrong_dtype(np.array([1, 2, 3], dtype=np.int32))

        # nor a non-contiguous array
        @numba.njit()
        def strided(x):
            return ns.sum19(x, x.shape[0])

        with raises(numba.core.errors.TypingError):
            strided(np.arange(6, dtype=np.float64)[::2])

    def test20_templated_method_with_object_arguments(self):
        """Numba-JITing of a templated method taking C++ objects by reference"""

        import cppjit

        cppjit.cppdef(r"""\
        namespace NumbaTest20 {
            struct State20 { double v = 0.; };
            struct Rate20 {
                double k, unused1, unused2;
                Rate20(double k) : k(k), unused1(0.), unused2(0.) {}
                void operator()(State20& s, double dt) const { s.v += k * dt; }
            };
            struct Stepper20 {
                template<typename Sys, typename St>
                void advance(Sys sys, St& s, double dt) const { sys(s, dt); }
            };
        }""")

        ns = cppjit.gbl.NumbaTest20

        # the argument spelling handed to overload resolution must be an lvalue
        # reference, or deduction yields 'const St &' and the instantiation is
        # rejected (the callee writes through it)
        ol = ns.Stepper20().advance.__overload__(
            ("NumbaTest20::Rate20 &", "NumbaTest20::State20 &", "double")
        )
        assert "State20 & s" in ol.__doc__

        @numba.njit()
        def run(stepper, rate, state, dt, n):
            for _ in range(n):
                stepper.advance(rate, state, dt)

        state = ns.State20()
        run(ns.Stepper20(), ns.Rate20(2.0), state, 0.5, 4)
        assert state.v == 4.0

    def test21_small_object_by_value_is_refused(self):
        """A by-value object the ABI passes in registers must not be miscompiled"""

        import cppjit

        cppjit.cppdef(r"""\
        namespace NumbaTest21 {
            struct Small21 {
                double k;
                Small21(double k) : k(k) {}
                double get() const { return k; }
            };
            double use21(Small21 s) { return s.get(); }
            double use21_ref(const Small21& s) { return s.get(); }
        }""")

        ns = cppjit.gbl.NumbaTest21
        s = ns.Small21(3.0)

        # Numba only has a pointer to the object; a small trivially copyable
        # object travels in registers, so the pointer is not a valid argument
        @numba.njit()
        def by_value(s):
            return ns.use21(s)

        with raises(numba.core.errors.TypingError):
            by_value(s)

        # by reference, the pointer is exactly what C++ wants
        @numba.njit()
        def by_ref(s):
            return ns.use21_ref(s)

        assert by_ref(s) == 3.0

    def test22_operator_subscript(self):
        """Numba-JITing of operator[] on a C++ object"""

        import cppjit

        cppjit.cppdef(r"""\
        namespace NumbaTest22 {
            struct Row22 {
                double v[4];
                Row22() : v{1., 2., 3., 4.} {}
                double& operator[](int i) { return v[i]; }
            };
        }""")

        r = cppjit.gbl.NumbaTest22.Row22()

        @numba.njit()
        def total(r, n):
            s = 0.0
            for i in range(n):
                s += r[i]
            return s

        assert total(r, 4) == 10.0

        # operator[] returns a reference, so assignment goes through it
        @numba.njit()
        def scale(r, n, f):
            for i in range(n):
                r[i] = r[i] * f

        scale(r, 4, 2.0)
        assert total(r, 4) == 20.0
        assert r[3] == 8.0

        # the same, on a std::array proxy
        state = cppjit.gbl.std.array[cppjit.gbl.double, 3]([1.0, 2.0, 3.0])
        assert total(state, 3) == 6.0
        scale(state, 3, 3.0)
        assert list(state) == [3.0, 6.0, 9.0]

    def test23_template_deduction_from_class_arguments(self):
        """Numba-JITing of a free function template deduced from C++ objects"""

        import cppjit

        cppjit.cppdef(r"""\
        namespace NumbaTest23 {
            struct State23 { double v = 0.; double pad1 = 0., pad2 = 0.; };
            struct Rate23 {
                double k, pad1, pad2;
                Rate23(double k) : k(k), pad1(0.), pad2(0.) {}
                void operator()(State23& s, double dt) const { s.v += k * dt; }
            };

            template<typename Sys, typename St>
            void integrate23(Sys& sys, St& s, double dt, int n) {
                for (int i = 0; i < n; ++i) sys(s, dt);
            }
        }""")

        ns = cppjit.gbl.NumbaTest23

        @numba.njit()
        def run(rate, state, dt, n):
            ns.integrate23(rate, state, dt, n)

        state = ns.State23()
        run(ns.Rate23(2.0), state, 0.5, 4)
        assert state.v == 4.0

    def test24_template_after_python_callable_instantiation(self):
        """A cached instantiation must not be handed out for another signature"""

        import cppjit
        from cppjit import ref

        cppjit.cppdef(r"""\
        namespace NumbaTest24 {
            struct Val24 { double v = 0.; double pad1 = 0., pad2 = 0.; };
            struct Op24 {
                double k, pad1, pad2;
                Op24(double k) : k(k), pad1(0.), pad2(0.) {}
                void operator()(Val24& s) const { s.v += k; }
            };
            struct Runner24 {
                template<typename F> void apply(F f, Val24& s) const { f(s); }
            };
        }""")

        ns = cppjit.gbl.NumbaTest24

        # instantiate apply<> for a Python callable first; that caches an
        # overload taking a function pointer
        def pyop(x: ref[ns.Val24]) -> None:
            x.v += 100.0

        s = ns.Val24()
        ns.Runner24().apply(pyop, s)
        assert s.v == 100.0

        # asking for a C++ functor must instantiate apply<Op24>, not hand back
        # the cached function-pointer overload (which njit would then call
        # through a mismatched signature, crashing the interpreter)
        ol = ns.Runner24.apply.__overload__(
            ("NumbaTest24::Op24 &", "NumbaTest24::Val24 &")
        )
        assert "Op24 f" in ol.__doc__

        @numba.njit()
        def run(runner, op, s, n):
            for _ in range(n):
                runner.apply(op, s)

        s2 = ns.Val24()
        run(ns.Runner24(), ns.Op24(2.0), s2, 3)
        assert s2.v == 6.0

    def test25_construct_object(self):
        """Constructing a C++ object inside a nopython function"""

        import cppjit

        cppjit.cppdef(r"""\
        #include <array>
        namespace NumbaTest25 {
            struct Rate25 {
                double k, pad1, pad2;
                Rate25(double k) : k(k), pad1(0.), pad2(0.) {}
                double at(double t) const { return k * t; }
                // a functor: calling the *class* must still construct
                double operator()(double t) const { return -k * t; }
            };
            struct Owner25 {
                double v;
                Owner25(double v) : v(v) {}
                ~Owner25() {}            // not trivially destructible
            };
        }""")

        ns = cppjit.gbl.NumbaTest25

        # construct, read a data member, call a method
        @numba.njit()
        def build(k, t):
            r = ns.Rate25(k)
            return r.k + r.at(t)

        assert build(2.0, 3.0) == 8.0

        # the constructed object is a perfectly ordinary argument to C++
        cppjit.cppdef(r"""\
        namespace NumbaTest25 {
            double twice25(const Rate25& r, double t) { return 2. * r.at(t); }
        }""")

        @numba.njit()
        def build_and_pass(k, t):
            return ns.twice25(ns.Rate25(k), t)

        assert build_and_pass(2.0, 3.0) == 12.0

        # a class template instantiation, which has no constructor of its own:
        # std::array is an aggregate and is brace-initialised
        state = cppjit.gbl.std.array[cppjit.gbl.double, 3]

        @numba.njit()
        def build_array(a, b, c):
            x = state(a, b, c)
            return x[0] + x[2]

        assert build_array(1.0, 2.0, 3.0) == 4.0

        # ... and a tuple is spread over the initialisers
        @numba.njit()
        def build_array_tuple(t):
            x = state(t)
            return x[1]

        assert build_array_tuple((1.0, 2.0, 3.0)) == 2.0

        # a Numba list is not a C++ one; say so rather than guess
        @numba.njit()
        def build_from_list():
            return state([1.0, 2.0, 3.0])[0]

        with raises(numba.core.errors.TypingError):
            build_from_list()

        # the object lives in the Numba frame, so its destructor would never
        # run: refuse rather than leak
        @numba.njit()
        def build_owner(v):
            return ns.Owner25(v).v

        with raises(numba.core.errors.TypingError):
            build_owner(1.0)


@mark.skipif(has_numba == False, reason="numba not found")
class TestNUMBA_DOC:
    def setup_class(cls):
        import cppjit.numba_ext  # noqa: F401

    def test01_templated_freefunction(self):
        """Numba support documentation example: free templated function"""

        import cppjit
        import numba
        import numpy as np

        cppjit.cppdef("""
        namespace NumbaSupportExample {
        template<typename T>
        T square(T t) { return t*t; }
        }""")

        @numba.jit(nopython=True)
        def tsa(a):
            total = type(a[0])(0)
            for i in range(len(a)):
                total += cppjit.gbl.NumbaSupportExample.square(a[i])
            return total

        a = np.array(range(10), dtype=np.float32)
        assert type(tsa(a)) == float
        assert tsa(a) == 285.0

        a = np.array(range(10), dtype=np.int64)
        assert type(tsa(a)) == int
        assert tsa(a) == 285

    def test02_class_features(self):
        """Numba support documentation example: class features"""

        import cppjit
        import numba
        import numpy as np

        cppjit.cppdef("""\
        namespace NumbaSupportExample {
        class MyData {
        public:
            MyData(int i, int j) : fField1(i), fField2(j) {}
            virtual ~MyData() {}

        public:
            int get_field1() { return fField1; }
            int get_field2() { return fField2; }

            MyData copy() { return *this; }

        public:
            int fField1;
            int fField2;
        }; }""")

        @numba.jit(nopython=True)
        def tsdf(a, d):
            total = type(a[0])(0)
            for i in range(len(a)):
                total += a[i] + d.fField1 + d.fField2
            return total

        d = cppjit.gbl.NumbaSupportExample.MyData(5, 6)
        a = np.array(range(10), dtype=np.int32)

        assert tsdf(a, d) == 155

        @numba.jit(nopython=True)
        def tsdm(a, d):
            total = type(a[0])(0)
            for i in range(len(a)):
                total += a[i] + d.get_field1() + d.get_field2()
            return total

        assert tsdm(a, d) == 155

        @numba.jit(nopython=True)
        def tsdcm(a, d):
            total = type(a[0])(0)
            for i in range(len(a)):
                total += a[i] + d.copy().fField1 + d.get_field2()
            return total

        assert tsdcm(a, d) == 155

        @numba.jit(nopython=True)
        def tsdcmm(a, d):
            total = type(a[0])(0)
            for i in range(len(a)):
                total += a[i] + d.copy().fField1 + d.copy().fField2
            return total

        assert tsdcmm(a, d) == 155
