#ifndef CPPJIT_BENCHMARKS_CALLS_H
#define CPPJIT_BENCHMARKS_CALLS_H

#include <functional>
#include <string>
#include <string_view>

// Argument types shared by every copy of the API, so that the benchmarks can
// build their arguments once, outside the timed region.
struct Point {
  double x = 0., y = 0.;
};

class Widget {
public:
  Widget() = default;
  int id = 0;
};

struct Particle {
  Point position, velocity;
  double mass = 1.;
};

enum Color { Red, Green, Blue };
enum class Shape : int { Circle, Square, Triangle };

// (tag, type) of every primitive type the benchmarks pass across
#define BENCH_PRIMITIVES(X)                                                    \
  X(bool, bool)                                                                \
  X(char, char)                                                                \
  X(schar, signed char)                                                        \
  X(uchar, unsigned char)                                                      \
  X(wchar, wchar_t)                                                            \
  X(char16, char16_t)                                                          \
  X(char32, char32_t)                                                          \
  X(short, short)                                                              \
  X(ushort, unsigned short)                                                    \
  X(int, int)                                                                  \
  X(uint, unsigned int)                                                        \
  X(long, long)                                                                \
  X(ulong, unsigned long)                                                      \
  X(llong, long long)                                                          \
  X(ullong, unsigned long long)                                                \
  X(float, float)                                                              \
  X(double, double)                                                            \
  X(ldouble, long double)

// `hot` serves the successive-call benchmarks. Each first-call round takes the
// next `cold_<n>` copy; test_calls.py's COLD_COPIES must match their count.
#define BENCH_NS hot
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_0
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_1
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_2
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_3
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_4
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_5
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_6
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_7
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_8
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_9
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_10
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_11
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_12
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_13
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_14
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_15
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_16
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_17
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_18
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_19
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_20
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_21
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_22
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_23
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_24
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_25
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_26
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_27
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_28
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_29
#include "calls_api.h"
#undef BENCH_NS

#define BENCH_NS cold_30
#include "calls_api.h"
#undef BENCH_NS

#endif // CPPJIT_BENCHMARKS_CALLS_H
