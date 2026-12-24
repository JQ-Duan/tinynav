#pragma once

#include <filesystem>

namespace tinynav::mapping {

// Export the optimized keyframes as a COLMAP sparse text model, ASCII PLY
// and Nerfstudio transforms.json. Reference left images in place or copy
// synchronized RGB images to images/. Read SQLite only. Throw on failure.
void export_colmap(const std::filesystem::path& directory);

}  // namespace tinynav::mapping
