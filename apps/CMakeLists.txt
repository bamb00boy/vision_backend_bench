# The name vbb is already taken by the library's target, so the program's target is called
# vbb_cli; through OUTPUT_NAME, the file is still named vbb.
add_executable(vbb_cli vbb.cpp)
set_target_properties(vbb_cli PROPERTIES OUTPUT_NAME vbb)
target_link_libraries(vbb_cli PRIVATE vbb)
target_compile_definitions(vbb_cli PRIVATE VBB_VERSION="${PROJECT_VERSION}")
target_compile_options(vbb_cli PRIVATE -Wall -Wextra -Wpedantic)
