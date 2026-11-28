# The library's target is already called vbb, so the program's target is vbb_cli; OUTPUT_NAME
# still names the file vbb.
add_executable(vbb_cli vbb.cpp)
set_target_properties(vbb_cli PROPERTIES OUTPUT_NAME vbb)
target_link_libraries(vbb_cli PRIVATE vbb)
target_compile_definitions(vbb_cli PRIVATE VBB_VERSION="${PROJECT_VERSION}")
target_compile_options(vbb_cli PRIVATE -Wall -Wextra -Wpedantic)
