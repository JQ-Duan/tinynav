#pragma once
#include "frontend/pipeline.hpp"
#include <functional>
#include <string>

namespace tinynav::runtime {

using Progress = std::function<void(float)>;

// Read only raw sensor topics. No publishers are created, even when the bag
// contains old poses, driver commands, or a complete navigation session.
void replay(frontend::Pipeline& pipe, const std::string& directory, Progress progress = {});

}  // namespace tinynav::runtime
