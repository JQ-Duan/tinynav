#include "frontend/vio/track_manager.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace tinynav::frontend {
namespace {

struct Node {
    std::size_t frame_index;
    TrackObservation observation;
};

struct Candidate {
    std::size_t reference_node;
    std::size_t current_node;
    float score;
};

std::size_t root_of(std::vector<std::size_t>& parents, std::size_t node) {
    while (parents[node] != node) {
        parents[node] = parents[parents[node]];
        node = parents[node];
    }
    return node;
}

bool usable(const WindowFrame& frame, std::size_t index) {
    if (!frame.features.valid[index]) return false;
    const auto& pixel = frame.features.keypoints[index];
    const int u = static_cast<int>(pixel.x);
    const int v = static_cast<int>(pixel.y);
    const float depth = frame.depth_meters.at<float>(v, u);
    return frame.depth_valid_mask.at<std::uint8_t>(v, u) != 0 &&
           std::isfinite(depth) && depth > 0.1 && depth < 10.0;
}

}  // namespace

TrackManager::TrackManager() = default;
TrackManager::~TrackManager() = default;

TrackBuildResult TrackManager::build(const WindowData& window) const {
    TrackBuildResult result;
    try {
        std::map<std::uint64_t, std::size_t> frame_indices;
        for (std::size_t i = 0; i < window.frames.size(); ++i) {
            const auto& frame = window.frames[i];
            validate_features(frame.features);
            if (frame.features.frame_id != frame.state.frame_id ||
                frame.features.timestamp_ns != frame.state.timestamp_ns ||
                !frame_indices.emplace(frame.state.frame_id, i).second ||
                (i != 0 && frame.state.timestamp_ns <= window.frames[i - 1].state.timestamp_ns) ||
                frame.depth_meters.dims != 2 || frame.depth_meters.type() != CV_32FC1 ||
                frame.depth_valid_mask.dims != 2 || frame.depth_valid_mask.type() != CV_8UC1 ||
                frame.depth_meters.size() != frame.features.image_size ||
                frame.depth_valid_mask.size() != frame.features.image_size) {
                throw std::invalid_argument("Track frames have invalid IDs, timestamps, or depth layout");
            }
        }

        std::vector<Node> nodes;
        std::map<std::pair<std::size_t, std::size_t>, std::size_t> node_indices;
        const auto node_for = [&](std::size_t frame_index, std::size_t feature_index) {
            const auto key = std::make_pair(frame_index, feature_index);
            const auto found = node_indices.find(key);
            if (found != node_indices.end()) return found->second;
            const auto& frame = window.frames[frame_index];
            const auto& pixel = frame.features.keypoints[feature_index];
            const auto depth = frame.depth_meters.at<float>(static_cast<int>(pixel.y), static_cast<int>(pixel.x));
            const auto index = nodes.size();
            nodes.push_back({frame_index, {frame.state.frame_id, feature_index, pixel, depth}});
            node_indices.emplace(key, index);
            return index;
        };
        std::vector<Candidate> candidates;
        for (const auto& link : window.visual_links) {
            const auto reference = frame_indices.find(link.reference_frame_id);
            const auto current = frame_indices.find(link.current_frame_id);
            if (reference == frame_indices.end() || current == frame_indices.end() ||
                reference->second >= current->second) {
                throw std::invalid_argument("Track link references unknown frames or reversed time");
            }
            const auto& first = window.frames[reference->second];
            const auto& second = window.frames[current->second];
            for (const auto& match : link.inlier_matches) {
                if (match.reference_index >= first.features.keypoints.size() ||
                    match.current_index >= second.features.keypoints.size() ||
                    !std::isfinite(match.score)) {
                    throw std::invalid_argument("Track link contains an invalid feature index or score");
                }
                if (!usable(first, match.reference_index) || !usable(second, match.current_index)) {
                    ++result.rejected_matches;
                    continue;
                }
                const auto first_node = node_for(reference->second, match.reference_index);
                const auto second_node = node_for(current->second, match.current_index);
                candidates.push_back({first_node, second_node, match.score});
            }
        }
        // Resolve contradictory links in a reproducible order, preferring the
        // strongest accepted match; a track must never observe two points in
        // one image. Stable feature IDs survive masks and nonuniform counts.
        std::sort(candidates.begin(), candidates.end(), [&](const auto& left, const auto& right) {
            if (left.score != right.score) return left.score > right.score;
            const auto& lr = nodes[left.reference_node];
            const auto& lc = nodes[left.current_node];
            const auto& rr = nodes[right.reference_node];
            const auto& rc = nodes[right.current_node];
            return std::tie(lr.frame_index, lr.observation.feature_index, lc.frame_index, lc.observation.feature_index) <
                   std::tie(rr.frame_index, rr.observation.feature_index, rc.frame_index, rc.observation.feature_index);
        });
        std::vector<std::size_t> parents(nodes.size());
        std::iota(parents.begin(), parents.end(), 0);
        std::vector<std::map<std::size_t, std::size_t>> memberships(nodes.size());
        for (std::size_t i = 0; i < nodes.size(); ++i) memberships[i].emplace(nodes[i].frame_index, i);
        for (const auto& candidate : candidates) {
            auto first = root_of(parents, candidate.reference_node);
            auto second = root_of(parents, candidate.current_node);
            if (first == second) continue;
            bool conflict = false;
            for (const auto& [frame_index, node] : memberships[first]) {
                const auto found = memberships[second].find(frame_index);
                if (found != memberships[second].end() && found->second != node) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) {
                ++result.rejected_matches;
                continue;
            }
            if (first > second) std::swap(first, second);
            parents[second] = first;
            memberships[first].insert(memberships[second].begin(), memberships[second].end());
            memberships[second].clear();
        }
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            if (root_of(parents, i) != i || memberships[i].size() < 2) continue;
            FeatureTrack track;
            for (const auto& [frame_index, node] : memberships[i]) {
                static_cast<void>(frame_index);
                track.observations.push_back(nodes[node].observation);
            }
            result.tracks.push_back(std::move(track));
        }
        std::sort(result.tracks.begin(), result.tracks.end(), [&](const auto& left, const auto& right) {
            const auto& a = left.observations.front();
            const auto& b = right.observations.front();
            return std::make_pair(frame_indices.at(a.frame_id), a.feature_index) <
                   std::make_pair(frame_indices.at(b.frame_id), b.feature_index);
        });
        result.status = TrackBuildStatus::Ready;
    } catch (const std::invalid_argument& error) {
        result.tracks.clear();
        result.detail = error.what();
    } catch (const cv::Exception& error) {
        result.tracks.clear();
        result.detail = error.what();
    }
    return result;
}

}  // namespace tinynav::frontend
