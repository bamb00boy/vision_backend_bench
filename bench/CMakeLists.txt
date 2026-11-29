# main() is provided by benchmark_main, so each new bench_*.cpp only has to be added to this list.
add_executable(vbb_bench
  bench_clock.cpp
  bench_metal.cpp
  bench_preprocess.cpp
  preprocess_no_simd.cpp)
target_link_libraries(vbb_bench PRIVATE vbb benchmark::benchmark_main)

# The no-SIMD baseline is compiled with the vectorisers turned off: -fno-tree-vectorize for GCC,
# and -fno-vectorize plus -fno-slp-vectorize for clang.
set_source_files_properties(preprocess_no_simd.cpp PROPERTIES COMPILE_OPTIONS
  "$<IF:$<CXX_COMPILER_ID:GNU>,-fno-tree-vectorize,-fno-vectorize;-fno-slp-vectorize>")
