# main() comes from benchmark_main, so each new bench_*.cpp only needs adding to this list.
add_executable(vbb_bench bench_clock.cpp)
target_link_libraries(vbb_bench PRIVATE vbb benchmark::benchmark_main)
