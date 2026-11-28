#include "vbb/version.hpp"

#include <onnxruntime_c_api.h>

#include <opencv2/core/utility.hpp>

namespace vbb {

std::string opencv_version() { return cv::getVersionString(); }

std::string onnxruntime_version() { return OrtGetApiBase()->GetVersionString(); }

}  // namespace vbb
