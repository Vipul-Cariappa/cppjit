# Call benchmarks

`test_calls.py` measures what calling C++ functions from Python costs in
cppjit, as the number of instructions [callgrind](https://valgrind.org/docs/manual/cl-manual.html)
counts for a call. Instruction counts do not depend on the machine's load,
so a single call per case is enough, and runs on different machines (with
the same toolchain) can be compared. The C++ side (`cpp/calls.h`) is built
into `cpp/callsDict.so` by `make` on the first run.

Every case is measured twice:

- `test_first_call`: the first call of a function, including cppjit's lazy
  setup (wrapper generation, template instantiation, overload resolution).
  It calls a never-called copy of the function (namespace `cold`), after
  warming up the process on another copy (`warmup`).
- `test_successive_call`: a call of an already-called function (`hot`).

The groups cover primitive types (by value, pointer, reference and const
reference), strings, classes and enums, a non-templated overload set,
single and overloaded templates, and higher order functions taking a Python
callback. Function bodies only return their input, so the counts are
cppjit's overhead.

```bash
cd benchmarks
./callgrind.sh counts.json                 # count everything (~2 min)
./callgrind.sh counts.json -- -k first     # only some cases
python -m pytest test_calls.py             # no counts, only check results
python report.py compare --base main.json --head counts.json
```

`callgrind.sh` needs valgrind and its headers (pass `CPPFLAGS=-I<dir>` if
they are not on the default include path). To make counts repeatable it
runs Python with ASLR off and a fixed environment. In docker, turning ASLR
off needs `--security-opt seccomp=unconfined`.

## CI

`.github/workflows/benchmark.yml` counts on Linux x86_64 with Release builds.

- A push to `main` publishes its counts to the `gh-pages` branch: charts of
  every benchmark over time (with
  [github-action-benchmark](https://github.com/benchmark-action/github-action-benchmark),
  under `/benchmarks/`) and `benchmarks/baseline.json`.
- A pull request counts only itself and compares against that baseline.
  `main` is counted again on the same runner when the baseline is missing,
  was counted with another toolchain (the `fingerprint`), or shows a
  regression, which this confirms. The job fails when a benchmark runs more
  than 5% more instructions than `main`, and the comparison is posted as a
  PR comment.
