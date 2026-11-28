// How long one reading of std::chrono::steady_clock takes. Every timing vbb reports includes
// this cost, so it is the floor under all the per-stage latencies.
#include <chrono>

#include <benchmark/benchmark.h>

static void BM_SteadyClockNow(benchmark::State& st) {
  for (auto _ : st) {
    auto t = std::chrono::steady_clock::now();
    benchmark::DoNotOptimize(t);
  }
}
BENCHMARK(BM_SteadyClockNow);
