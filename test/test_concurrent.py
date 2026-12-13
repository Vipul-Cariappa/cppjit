from pytest import mark, skip
from support import IS_FREE_THREADED, IS_LINUX_ARM, IS_MAC_ARM


class TestCONCURRENT:
    def setup_class(cls):
        import cppjit

        cls.data = [3.1415, 2.7183, 1.4142, 1.3807, -9.2848]

        cppjit.cppdef("""\
        namespace Workers {
            double calc(double d) { return d*42.; }
        }""")

        cppjit.gbl.Workers.calc.__release_gil__ = True

    def test01_simple_threads(self):
        """Run basic Python threads"""

        import threading

        import cppjit

        cppjit.gbl.Workers.calc.__release_gil__ = True

        threads = []
        for d in self.data:
            threads.append(threading.Thread(target=cppjit.gbl.Workers.calc, args=(d,)))

        for t in threads:
            t.start()

        for t in threads:
            t.join()

    def test02_futures(self):
        """Run with Python futures"""

        import cppjit

        try:
            import concurrent.futures
        except ImportError:
            skip("module concurrent is not installed")

        total = 0.0
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(self.data)
        ) as executor:
            futures = [executor.submit(cppjit.gbl.Workers.calc, d) for d in self.data]
            for f in concurrent.futures.as_completed(futures):
                total += f.result()
        assert round(total + 26.4642, 8) == 0.0

    def test03_timeout(self):
        """Time-out with threads"""

        return
        import threading
        import time

        import cppjit

        cppjit.cppdef("""\
        namespace test12_timeout {
            bool _islive = false; volatile bool* islive = &_islive;
            bool _stopit = false; volatile bool* stopit = &_stopit;
        }""")

        cppjit.gbl.cling.runtime.gCling.process.__release_gil__ = True
        cmd = r"""\
           *test12_timeout::islive = true;
           while (!*test12_timeout::stopit);
        """

        t = threading.Thread(
            target=cppjit.gbl.cling.runtime.gCling.process, args=(cmd,)
        )
        t.start()

        # have to give ProcessLine() time to actually start doing work
        while not cppjit.gbl.test12_timeout.islive:
            time.sleep(0.1)  # in seconds

        # join the thread with a timeout after 0.1s
        t.join(0.1)  # id.

        if t.is_alive():  # was timed-out
            cppjit.gbl.test12_timeout.stopit[0] = True

    def test04_cpp_threading_with_exceptions(self):
        """Threads and Python exceptions"""

        if IS_MAC_ARM:
            skip("JIT exceptions can not be caught in JITed code on Mac ARM")

        import cppjit

        cppjit.include("cpyrt/PyException.h")

        cppjit.cppdef("""
        #include <thread>
        namespace thread_test {

        struct consumer {
            virtual ~consumer() {}
            virtual void process(int) = 0;
        };

        struct worker {
            worker(consumer* c) : cons(c) { }
            ~worker() { wait(); }

            void start() {
                t = std::thread([this] {
                    int counter = 0;
                    while (counter++ < 10)
                        try {
                            cons->process(counter);
                        } catch (cppjit::cpyrt::PyException& e) {
                            err_msg = e.what();
                            return;
                        }
                });
            }

            void wait() {
                if (t.joinable())
                    t.join();
            }

            std::thread t;
            consumer* cons = nullptr;
            std::string err_msg;
        }; }""")

        ns = cppjit.gbl.thread_test
        consumer = ns.consumer
        worker = ns.worker
        worker.wait.__release_gil__ = True

        class C(consumer):
            count = 0

            def process(self, c):
                self.count += 1

        c = C()
        assert c.count == 0

        w = worker(c)
        w.start()
        w.wait()

        assert c.count == 10

        class C(consumer):
            count = 0

            def process(self, c):
                raise RuntimeError("all wrong")

        c = C()

        w = worker(c)
        w.start()
        w.wait()

        assert "RuntimeError" in w.err_msg
        assert "all wrong" in w.err_msg

    @mark.xfail(condition=IS_LINUX_ARM, run=False, reason="Crashes pytest on Linux ARM")
    def test05_float2d_callback(self):
        """Passing of 2-dim float arguments"""

        import cppjit

        cppjit.cppdef("""\
        #include <thread>
        namespace FloatDim2 {

        struct Buffer {
            Buffer() = default;

            void setData(float** newData) {
                data = newData;
            }

            void setSample(int newChannel, int newSample, float value) {
                data[newChannel][newSample] = value;
            }

            float** data = nullptr;
        };

        struct Processor {
            virtual ~Processor() = default;
            virtual void process(float** data, int channels, int samples) = 0;
        };

        void callback(Processor& p) {
            std::thread t([&p] {
                int channels = 2;
                int samples = 32;

                float** data = new float*[channels];
                for (int i = 0; i < channels; ++i)
                    data[i] = new float[samples];

                p.process(data, channels, samples);

                for (int i = 0; i < channels; ++i)
                    delete[] data[i];

                delete[] data;
            });

            t.join();
        } }""")

        cppjit.gbl.FloatDim2.callback.__release_gil__ = True

        class Processor(cppjit.gbl.FloatDim2.Processor):
            buffer = cppjit.gbl.FloatDim2.Buffer()

            def process(self, data, channels, samples):
                self.buffer.setData(data)

                try:
                    for c in range(channels):
                        for s in range(samples):
                            self.buffer.setSample(c, s, 0.0)  # < used to crash here
                except Exception as e:
                    print(e)

        p = Processor()
        cppjit.gbl.FloatDim2.callback(p)

    @mark.xfail(condition=IS_FREE_THREADED, run=False, reason="Crashes without the GIL")
    def test06_overload_reuse_in_threads(self):
        """Threads reuse overload objects; check for clashes"""

        import threading

        import cppjit

        cppjit.cppdef("""\
        namespace CPPOverloadReuse {
        class Simulation1 {
        public:
            virtual void set_something(std::map<std::string, std::string>, std::string) {}
        }; }""")

        def test():
            o = {"a": "b"}  # causes a temporary to be created
            simulation = cppjit.gbl.CPPOverloadReuse.Simulation1()
            simulation.set_something(o, ".")

        threads = [threading.Thread(target=test) for i in range(0, 100)]

        for t in threads:
            t.start()

        for t in threads:
            t.join()

    @mark.xfail(condition=IS_FREE_THREADED, run=False, reason="Crashes without the GIL")
    def test07_overload_reuse_in_threads_wo_gil(self):
        """Threads reuse overload objects; check for clashes if no GIL"""

        if IS_MAC_ARM:
            # the culprit here is occasional std::system_error if a thread can not be joined
            skip("JIT exceptions can not be caught in JITed code on Mac ARM")

        import threading

        import cppjit

        cppjit.cppdef("""\
        namespace CPPOverloadReuse {
        class Simulation2 {
            int fCount;
        public:
            Simulation2(int count) : fCount(count) {}
            virtual int do_something() { return fCount; }
        }; }""")

        cppjit.gbl.CPPOverloadReuse.Simulation2.do_something.__release_gil__ = True

        class State(object):
            lock = threading.Lock()
            c1, c2, c3 = 0, 0, 0

        def test(i, state=State):
            # global c1, c2, c3, lock

            simulation = cppjit.gbl.CPPOverloadReuse.Simulation2(i)
            res = simulation.do_something()

            with state.lock:
                state.c3 += state.c1
                state.c2 += res
                state.c1 += 1

        threads = [threading.Thread(target=test, args=[i]) for i in range(0, 1000)]

        for t in threads:
            t.start()

        for t in threads:
            t.join()

        assert State.c1 == 1000
        assert State.c2 == State.c3

    def test08_python_callabcks_with_release_gil(self):
        """Test release GIL, when the C++ func calls back into Python"""
        import cppjit
        from cppjit import gbl

        cppjit.cppdef(r"""
            namespace NS1 {
            int callback(int(*fn)(int, int), int x, int y) {
              return fn(x, y);
            }
            };
        """)

        def add(x: int, y: int) -> int:
            return x + y

        callback = gbl.NS1.callback
        callback.__release_gil__ = True
        assert callback(add, 1, 2) == 3

    def test09_release_gil_on_templates(self):
        """Test __release_gil__ on a TemplateProxy"""

        import threading
        import time

        import cppjit
        from cppjit import gbl

        cppjit.cppdef(r"""
            namespace TemplateGIL {
            template<typename T>
            T spin(T t, int ms) {
                auto end = std::chrono::steady_clock::now() +
                           std::chrono::milliseconds(ms);
                while (std::chrono::steady_clock::now() < end) {}
                return t + t;
            }
            struct Holder {
                template<typename T>
                T spin(T t, int ms) { return TemplateGIL::spin(t, ms); }
            }; }
        """)

        def timed(callable_, nthreads=4, ms=200):
            results = []
            lock = threading.Lock()

            def run(v):
                res = callable_(v, ms)
                with lock:
                    results.append(res)

            threads = [
                threading.Thread(target=run, args=(float(i),)) for i in range(nthreads)
            ]
            start = time.time()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            elapsed = time.time() - start

            assert sorted(results) == [2.0 * i for i in range(nthreads)]
            return elapsed

        spin = gbl.TemplateGIL.spin

        # the flag is off by default and shared by all handles of the template
        assert spin.__release_gil__ is False
        spin.__release_gil__ = True
        assert gbl.TemplateGIL.spin.__release_gil__ is True
        assert spin["double"].__release_gil__ is True

        # auto-instantiation, explicit instantiation and the memoized path
        serial = 4 * 0.200
        assert timed(spin) < serial
        assert timed(spin) < serial  # now memoized
        assert timed(spin["double"]) < serial

        # also for a templated method of a class
        holder = gbl.TemplateGIL.Holder()
        holder.spin.__release_gil__ = True
        assert timed(holder.spin) < serial

        # and it can be turned off again
        spin.__release_gil__ = False
        assert spin.__release_gil__ is False
        if not IS_FREE_THREADED:  # without the GIL, the calls run in parallel anyway
            assert timed(spin) >= serial
