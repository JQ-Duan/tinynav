#include "mapping/detail.hpp"
#include "mapping/colmap.hpp"
#include "maps/navigation_map.hpp"
#include "frontend/features/geometry_checker.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace tinynav::mapping {
namespace {

namespace fs = std::filesystem;
using maps::Array;
using maps::Scope;
using maps::WriteMode;

// Keep a failed replay invisible to navigation. Publish only after SQLite has
// closed and all sidecars exist. Never reuse an existing map directory.
class OutputDirectory {
public:
    explicit OutputDirectory(const std::string& path) {
        if (path.empty() || path.find('\0') != std::string::npos)
            throw std::invalid_argument("Expected a new map directory");
        target_ = fs::absolute(path).lexically_normal();
        if (target_.filename().empty()) target_ = target_.parent_path();
        if (fs::exists(fs::symlink_status(target_)))
            throw std::runtime_error("Map directory already exists: " + target_.string());
        fs::create_directories(target_.parent_path());
        std::string name = (target_.parent_path() / ".tinynav-build-XXXXXX").string();
        if (!::mkdtemp(name.data()))
            throw std::system_error(errno, std::generic_category(), "Create map staging directory");
        staging_ = name;
    }

    ~OutputDirectory() {
        std::error_code error;
        if (!staging_.empty()) fs::remove_all(staging_, error);
    }

    const fs::path& path() const { return staging_; }

    void publish() {
        if (::renameat2(AT_FDCWD, staging_.c_str(), AT_FDCWD, target_.c_str(), RENAME_NOREPLACE))
            throw std::system_error(errno, std::generic_category(), "Publish completed map");
        staging_.clear();
    }

private:
    fs::path target_, staging_;
};

Array vector_data(const cv::Mat& row) {
    auto result = Array::from_mat(row);
    result.shape = {static_cast<int>(row.total())};
    return result;
}

void write_png(const fs::path& file, const cv::Mat& image) {
    if (!cv::imwrite(file.string(), image))
        throw std::runtime_error("Could not write map image " + file.string());
}

std::optional<cv::Matx44d> check_loop(const maps::Keyframe& reference,
                                     const maps::Keyframe& current, const Config& config) {
    auto matches = config.match(reference.features, current.features);
    if (matches.size() < 100) return {};
    frontend::GeometryCheckerConfig options;
    options.min_inliers = 100;
    auto result = frontend::GeometryChecker(options).check(
        reference.features, current.features, matches, current.depth_meters, current.depth_meters > 0);
    if (result.status != frontend::GeometryStatus::Ready) return {};
    return result.T_reference_current;
}

struct Hypothesis {
    std::optional<cv::Matx44d> pose;
    std::size_t inliers{};
};

// Reprojection direction differs from loop detection. Use STORED depth to
// lift landmarks into map coordinates, then reproject into the live camera.
void test_candidate(const maps::Keyframe& stored, const frontend::FeatureSet& query,
                    const Config& config, Hypothesis& best) {
    const auto& f = stored.features;
    if (f.descriptors.cols != query.descriptors.cols)
        throw std::invalid_argument("Map and query feature descriptors are incompatible");
    const auto matches = config.match(f, query);
    if (matches.size() < 50) return;
    std::vector<cv::Point3d> world;
    std::vector<cv::Point2d> pixels;
    std::vector<bool> seen_map(f.keypoints.size()), seen_query(query.keypoints.size());
    const auto& K = f.intrinsics;
    for (const auto& m : matches) {
        const auto i = m.reference_index, j = m.current_index;
        if (i >= f.keypoints.size() || j >= query.keypoints.size() || !f.valid[i] ||
            !query.valid[j] || seen_map[i] || seen_query[j] || !std::isfinite(m.score)) continue;
        const int u = static_cast<int>(f.keypoints[i].x);
        const int v = static_cast<int>(f.keypoints[i].y);
        const double z = stored.depth_meters.at<float>(v, u);
        if (!(z > 0 && z < 50.0)) continue;
        const auto p = stored.T_map_camera *
            cv::Vec4d((u - K(0,2)) * z / K(0,0), (v - K(1,2)) * z / K(1,1), z, 1.0);
        seen_map[i] = seen_query[j] = true;
        world.emplace_back(p[0], p[1], p[2]);
        pixels.emplace_back(query.keypoints[j]);
    }
    if (world.size() <= 80) return;
    // Reject coincident/collinear support, even with many distinct slot IDs.
    cv::Mat observations(static_cast<int>(world.size()), 3, CV_64F);
    for (int i = 0; i < observations.rows; ++i) {
        auto* values = observations.ptr<double>(i);
        values[0] = world[i].x;
        values[1] = world[i].y;
        values[2] = world[i].z;
    }
    cv::Mat mean, singular;
    cv::reduce(observations, mean, 0, cv::REDUCE_AVG);
    cv::SVD::compute(observations - cv::repeat(mean, observations.rows, 1), singular);
    if (singular.at<double>(1) <= 1e-6 * singular.at<double>(0)) return;


    cv::Vec3d rvec, tvec;
    std::vector<int> indices;
    try {
        if (!cv::solvePnPRansac(world, pixels, query.intrinsics, cv::noArray(), rvec, tvec,
                                false, 100, 8.0F, 0.99, indices) ||
            !cv::checkRange(rvec) || !cv::checkRange(tvec)) return;
    } catch (const cv::Exception&) {
        // An ill-conditioned candidate should not discard the remaining ones.
        return;
    }
    cv::Matx33d rotation;
    cv::Rodrigues(rvec, rotation);
    std::size_t inliers = 0;
    for (const int index : indices) {
        const auto p = query.intrinsics * (rotation * cv::Vec3d(world.at(index)) + tvec);
        if (p[2] <= 0) continue;
        const auto error = cv::Point2d(p[0] / p[2], p[1] / p[2]) - pixels.at(index);
        if (error.dot(error) <= 64) ++inliers;
    }
    if (inliers < 50 || inliers <= best.inliers) return;
    const auto camera = -(rotation.t() * tvec);
    auto pose = cv::Matx44d::eye();
    for (int i = 0; i < 3; ++i) {
        pose(i, 3) = camera[i];
        for (int j = 0; j < 3; ++j) pose(i, j) = rotation(j, i);
    }
    best = {pose, inliers};
}

}  // namespace

struct Builder::Impl {
    Config config;
    OutputDirectory output;
    std::unique_ptr<maps::MapStore> db;
    maps::NavigationMap calibration;
    cv::Size image_size;
    cv::Matx44d previous_odom{};
    std::vector<cv::Mat> embeddings;
    detail::Stamps stamps;
    detail::Poses poses;
    std::vector<detail::Edge> edges;
    std::size_t refined_count{};
    bool has_loops{};

    Impl(const std::string& path, Config c)
        : config(std::move(c)), output(path),
          db(std::make_unique<maps::MapStore>(output.path() / "map.sqlite3", maps::OpenMode::Create)) {
        if (!config.match) throw std::invalid_argument("Missing keyframe matching callback");
        fs::create_directory(output.path() / "images");
    }

    void require_open() const {
        if (!db) throw std::logic_error("Map build already closed");
    }

    std::optional<detail::Edge> loop(const maps::Keyframe& frame, const cv::Mat& embedding) const {
        std::optional<std::size_t> best;
        double score = 0.90;
        for (std::size_t i = 0; i < stamps.size(); ++i) {
            if (frame.features.timestamp_ns - stamps[i] <= 10'000'000'000LL) break;
            const double similarity = embeddings[i].dot(embedding);
            if (similarity > score) {
                score = similarity;
                best = i;
            }
        }
        if (!best) return {};
        auto reference = maps::read_keyframe(*db, calibration, stamps[*best], *best);
        auto measured = check_loop(reference, frame, config);
        if (!measured) return {};
        return detail::Edge{*best, stamps.size(), *measured, true};
    }
};

Builder::Builder(const std::string& directory, Config config)
    : impl_(std::make_unique<Impl>(directory, std::move(config))) {}
Builder::~Builder() = default;

void Builder::add(const maps::Keyframe& frame, const cv::Mat& gray, double baseline_m) {
    auto& b = *impl_;
    b.require_open();
    const auto& f = frame.features;
    const auto n = b.stamps.size();
    if (f.timestamp_ns < 0 || (n && f.timestamp_ns <= b.stamps.back()))
        throw std::invalid_argument("Keyframe timestamps must increase");
    if (!std::isfinite(baseline_m) || baseline_m <= 0 || gray.size() != f.image_size)
        throw std::invalid_argument("Invalid mapping baseline or image size");
    if (n && (b.image_size != f.image_size ||
              cv::norm(b.calibration.intrinsics - f.intrinsics) > 1e-8 ||
              std::abs(b.calibration.baseline_m - baseline_m) > 1e-8))
        throw std::invalid_argument("Mapping calibration changed");

    auto fields = maps::encode_keyframe(frame);
    auto appearance = detail::describe(gray, b.config.dino);
    fields["embedding"] = vector_data(appearance.embedding);
    fields["patch_tokens"] = Array::from_mat(appearance.tokens);
    const auto edge = b.loop(frame, appearance.embedding);
    write_png(b.output.path() / "images" / (std::to_string(f.timestamp_ns) + ".png"), gray);
    b.db->write(Scope::Frame, f.timestamp_ns, fields);

    if (n == 0) {
        b.calibration.intrinsics = f.intrinsics;
        b.calibration.baseline_m = baseline_m;
        b.image_size = f.image_size;
        b.poses.push_back(frame.T_map_camera);
    } else {
        const auto relative = b.previous_odom.inv() * frame.T_map_camera;
        b.poses.push_back(b.poses.back() * relative);
        b.edges.push_back({n - 1, n, relative, false});
        if (edge) {
            b.edges.push_back(*edge);
            b.has_loops = true;
        }
    }
    b.previous_odom = frame.T_map_camera;
    b.stamps.push_back(f.timestamp_ns);
    b.embeddings.push_back(std::move(appearance.embedding));
    // A pure odometry chain already satisfies all measurements exactly.
    if (b.has_loops && b.poses.size() >= 1.1 * b.refined_count) {
        b.poses = detail::optimize(b.poses, b.edges, 5);
        b.refined_count = b.poses.size();
    }
}

void Builder::color(std::int64_t stamp, const cv::Mat& bgr, const std::vector<float>& semantic) {
    auto& b = *impl_;
    b.require_open();
    if (!std::binary_search(b.stamps.begin(), b.stamps.end(), stamp) || bgr.empty() ||
        bgr.type() != CV_8UC3 || bgr.dims != 2)
        throw std::invalid_argument("Expected colour image for an existing keyframe");
    const auto dir = b.output.path() / "rgb";
    fs::create_directory(dir);
    const auto path = dir / (std::to_string(stamp) + ".png");
    if (fs::exists(path)) throw std::invalid_argument("Duplicate keyframe colour");
    if (!semantic.empty()) {
        if (std::abs(cv::norm(semantic) - 1.0) > 1e-4 || !cv::checkRange(cv::Mat(semantic)))
            throw std::invalid_argument("Expected a normalized semantic vector");
        b.db->write(Scope::Frame, stamp, {{"semantic_embedding", vector_data(cv::Mat(semantic))}});
    }
    write_png(path,bgr);
}

void Builder::color_calibration(const std::optional<cv::Matx33d>& K,
                                const std::optional<cv::Matx44d>& left_from_rgb) {
    impl_->require_open();
    maps::Fields data;
    if (K) {
        if ((*K)(0,0) <= 0 || (*K)(1,1) <= 0 || !cv::checkRange(*K))
            throw std::invalid_argument("Invalid colour camera intrinsics");
        data.emplace("rgb_camera_intrinsics",Array::from_mat(cv::Mat(*K)));
    }
    if (left_from_rgb) {
        const auto R = left_from_rgb->get_minor<3,3>(0,0);
        if (!cv::checkRange(*left_from_rgb) || cv::norm(left_from_rgb->row(3)-cv::Matx14d(0,0,0,1))>1e-8 ||
            cv::norm(R.t()*R-cv::Matx33d::eye())>1e-5 || cv::determinant(R)<=0)
            throw std::invalid_argument("Invalid colour camera transform");
        data.emplace("T_rgb_to_infra1",Array::from_mat(cv::Mat(*left_from_rgb)));
    }
    if (!data.empty()) impl_->db->write(Scope::Map,0,data);
}

void Builder::odometry(std::int64_t stamp, const cv::Matx44d& pose, const cv::Vec3d& velocity) {
    impl_->require_open();
    const auto rotation = pose.get_minor<3, 3>(0, 0);
    if (stamp < 0 || !cv::checkRange(pose) || !cv::checkRange(velocity) ||
        cv::norm(pose.row(3) - cv::Matx14d(0, 0, 0, 1)) > 1e-8 ||
        cv::norm(rotation.t() * rotation - cv::Matx33d::eye()) > 1e-5 ||
        cv::determinant(rotation) <= 0)
        throw std::invalid_argument("Invalid odometry sample");
    impl_->db->write(Scope::Odom, stamp, {{"pose", Array::from_mat(cv::Mat(pose))},
                                        {"velocity", vector_data(cv::Mat(velocity))}});
}

void Builder::finish() {
    auto& b = *impl_;
    b.require_open();
    if (b.stamps.empty()) throw std::runtime_error("Cannot build a map without keyframes");
    if (b.has_loops) b.poses = detail::optimize(b.poses, b.edges, 1024);
    const cv::Mat centres = detail::vocabulary(*b.db, b.stamps);
    for (std::size_t i = 0; i < b.stamps.size(); ++i) {
        const auto stamp = b.stamps[i];
        const auto tokens = b.db->read(Scope::Frame, stamp, {"patch_tokens"}).at("patch_tokens").to_mat();
        const auto descriptor = detail::vlad(tokens, centres);
        b.db->write(Scope::Frame, stamp,
                    {{"pose", Array::from_mat(cv::Mat(b.poses[i]))},
                     {"vlad_descriptor", vector_data(descriptor)}}, WriteMode::Upsert);
    }

    const auto grid = detail::build_grid(*b.db, b.calibration.intrinsics, b.stamps, b.poses);
    auto baseline = Array::from_mat(cv::Mat(1, 1, CV_64F, cv::Scalar(b.calibration.baseline_m)));
    baseline.shape.clear();
    b.db->write(Scope::Map, 0, {
        {"intrinsics", Array::from_mat(cv::Mat(b.calibration.intrinsics))},
        {"baseline", std::move(baseline)},
        {"vlad_centres", Array::from_mat(centres)},
        {"occupancy_grid", Array::from_mat(grid.occupancy)},
        {"occupancy_meta", vector_data(cv::Mat(grid.origin_resolution))},
        {"sdf_map", Array::from_mat(grid.distance)}});

    write_png(b.output.path() / "occupancy_2d_image.png", grid.preview);
    std::ofstream pois;
    pois.exceptions(std::ios::failbit | std::ios::badbit);
    pois.open(b.output.path() / "pois.json");
    pois << R"({"0":{"id":0,"name":"home","position":[0.0,0.0,0.0]}})" << '\n';
    pois.close();
    b.db.reset();
    export_colmap(b.output.path());
    b.output.publish();
}

struct Localizer::Impl {
    Config config;
    maps::MapStore db;
    maps::NavigationMap map;
    cv::Mat index;

    Impl(const std::string& path, Config c)
        : config(std::move(c)), db(fs::path(path) / "map.sqlite3"),
          map(maps::load_navigation_map(db)) {
        if (!config.match) throw std::invalid_argument("Missing keyframe matching callback");
        if (map.vlad_centres.cols != (config.dino ? 768 : 64))
            throw std::invalid_argument("Map vocabulary incompatible with selected CPU/DINOv2 encoder");
        if (map.stamps.size() > static_cast<std::size_t>(INT_MAX) || map.vlad_centres.rows != 32)
            throw std::invalid_argument("Unexpected frame count or VLAD vocabulary size");
        index.create(static_cast<int>(map.stamps.size()), static_cast<int>(map.vlad_centres.total()), CV_32F);
        for (int i = 0; i < index.rows; ++i)
            maps::read_vlad(db, map, map.stamps[i]).copyTo(index.row(i));
    }
};

Localizer::Localizer(const std::string& directory, Config config)
    : impl_(std::make_unique<Impl>(directory, std::move(config))) {}
Localizer::~Localizer() = default;

std::optional<cv::Matx44d> Localizer::locate(const maps::Keyframe& live, const cv::Mat& gray) {
    const auto& db = *impl_;
    if (live.features.image_size != gray.size()) throw std::invalid_argument("Query image size mismatch");
    frontend::validate_features(live.features);
    if (live.features.keypoints.size() <= 80) return {};
    auto appearance = detail::describe(gray, db.config.dino);
    const auto query = detail::vlad(appearance.tokens, db.map.vlad_centres);
    const cv::Mat scores = db.index * query.t();
    std::vector<int> candidates(db.index.rows);
    std::iota(candidates.begin(), candidates.end(), 0);
    const auto count = std::min<std::size_t>(3, candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(),
                      [&](int a, int b) { return scores.at<float>(a) > scores.at<float>(b); });
    Hypothesis best;
    for (std::size_t rank = 0; rank < count; ++rank) {
        const auto id = candidates[rank];
        if (scores.at<float>(id) <= -1.0F) continue;
        const auto frame = maps::read_keyframe(db.db, db.map, db.map.stamps[id], id);
        test_candidate(frame, live.features, db.config, best);
    }
    return best.pose;
}

}  // namespace tinynav::mapping
