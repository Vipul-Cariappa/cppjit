# Call benchmarks

`test_calls.py` measures the cost of calling C++ functions from Python with
[pytest-benchmark](https://pytest-benchmark.readthedocs.io). The C++ side
(`cpp/calls.h`) is built into `cpp/callsDict.so` by `make` on the first run.

Every case is measured twice:

- `test_first_call`: the first call of a function, including cppjit's lazy
  setup (wrapper generation, template instantiation, overload resolution).
  Each round calls the function from a fresh copy of the API
  (`cold_<n>` namespaces), so it is one sample per copy.
- `test_successive_call`: repeated calls of an already-called function.

The groups cover primitive types (by value, pointer, reference and const
reference), strings, classes and enums, a non-templated overload set,
single and overloaded templates, and higher order functions taking a Python
callback. Function bodies only return their input, so the numbers are
cppjit's overhead.

```bash
pip install -r requirements.txt          # pytest-benchmark
cd benchmarks
python -m pytest test_calls.py                       # everything (~2 min)
python -m pytest test_calls.py -k successive_call    # hot path only
python -m pytest test_calls.py --benchmark-json=out.json
```

Do not run them with `-n` (pytest-xdist disables the timing).
