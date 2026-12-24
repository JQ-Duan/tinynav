#pragma once
#include "runtime/session.hpp"
#include <set>

namespace tinynav::runtime {

// A second filtered pass makes association independent of DDS arrival order
// and bounds memory even on long recordings. Only exact header stamps match.
void attach_color(const Options& options, mapping::Builder& builder,
                  std::set<std::int64_t> stamps, Progress progress);

}  // namespace tinynav::runtime
