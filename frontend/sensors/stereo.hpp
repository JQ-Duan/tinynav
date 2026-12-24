#pragma once
#include "frontend/sensors/data_preparer.hpp"
#include "infrastructure/inference/inference_session.hpp"

namespace tinynav::frontend {

cv::Size retinify_size(cv::Size camera);
void retinify_depth(infrastructure::InferenceSession& engine, PreparedFrame& frame);

}  // namespace tinynav::frontend
