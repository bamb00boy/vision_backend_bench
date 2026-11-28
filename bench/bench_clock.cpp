// The time taken by one reading of std::chrono::steady_clock. This cost is included in every
// timing reported by vbb, so it is the floor under all the per-stage latencies.
#include <chrono>

#include <benchmark/benchmark.h>

static void BM_SteadyClockNow(benchmark::State& st) {
  for (auto _ : st) {
    auto t = std::chrono::steady_clock::now();
    benchmark::DoNotOptimize(t);
  }
}
BENCHMARK(BM_SteadyClockNow);
