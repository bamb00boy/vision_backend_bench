#pragma once
#include <string_view>

namespace vbb {

// The name of COCO class `cls` (0 to 79), in the order of YOLOX's class scores, such as "person"
// for 0. "unknown" is returned for any other number.
[[nodiscard]] std::string_view coco_name(int cls);

}  // namespace vbb
