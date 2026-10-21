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

## CI

`.github/workflows/benchmark.yml` runs the suite on one Linux runner.

- On a pull request it builds the PR (merged into `main`) and `main`, then
  runs head's benchmarks with both builds, alternating between them. Each
  benchmark is summarised by its fastest round over all runs. Benchmarks
  that come out slower are re-run a few more times before
  `report.py compare` decides. The job fails if any benchmark is more than
  5% slower than `main`, and the report is posted as a PR comment.
- On a push to `main` the results are published to the `gh-pages` branch
  with [github-action-benchmark](https://github.com/benchmark-action/github-action-benchmark),
  which charts every benchmark over time under `/benchmarks/`.

To compare two local builds the same way:

```bash
python -m pytest test_calls.py --benchmark-json=base.json   # with main installed
python -m pytest test_calls.py --benchmark-json=head.json   # with your branch
python report.py compare --base base.json --head head.json
```
