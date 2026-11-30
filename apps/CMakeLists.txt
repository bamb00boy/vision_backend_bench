# The name vbb is already taken by the library's target, so the program's target is called
# vbb_cli; through OUTPUT_NAME, the file is still named vbb.
add_executable(vbb_cli vbb.cpp)
set_target_properties(vbb_cli PROPERTIES OUTPUT_NAME vbb)
target_link_libraries(vbb_cli PRIVATE vbb)
target_compile_definitions(vbb_cli PRIVATE VBB_VERSION="${PROJECT_VERSION}")
target_compile_options(vbb_cli PRIVATE -Wall -Wextra -Wpedantic)

# vbb-results, by which the reports of many runs are summarised as Markdown tables.
add_executable(vbb_results vbb_results.cpp)
set_target_properties(vbb_results PROPERTIES OUTPUT_NAME vbb-results)
target_link_libraries(vbb_results PRIVATE vbb)
target_compile_options(vbb_results PRIVATE -Wall -Wextra -Wpedantic)
