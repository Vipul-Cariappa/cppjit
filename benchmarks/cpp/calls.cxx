#include "calls.h"

#define BENCH_NS hot
#include "calls_api_impl.h"
#undef BENCH_NS

#define BENCH_NS warmup
#include "calls_api_impl.h"
#undef BENCH_NS

#define BENCH_NS cold
#include "calls_api_impl.h"
#undef BENCH_NS
