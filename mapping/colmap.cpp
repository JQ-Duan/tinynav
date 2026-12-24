#include "mapping/colmap.hpp"
#include "maps/map_store.hpp"

#include <opencv2/core/quaternion.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>
#include <system_error>

namespace tinynav::mapping {
namespace {

namespace fs = std::filesystem;
using maps::Array;
using maps::Scope;
using Pose = cv::Matx44d;
using K = cv::Matx33d;

struct Staging {
    fs::path path;

    explicit Staging(const fs::path& root) {
        auto name = (root / ".tinynav-colmap-XXXXXX").string();
        if (!::mkdtemp(name.data()))
            throw std::system_error(errno, std::generic_category(), "Create COLMAP staging directory");
        path = name;
    }

    ~Staging() {
        std::error_code error;
        fs::remove_all(path, error);
    }

    std::ofstream create(const char* name) const {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.imbue(std::locale::classic());
        out.open(path / name);
        return out;
    }
};

template<int N>
cv::Matx<double,N,N> matrix(const Array& a) {
    if ((a.dtype != "<f8" && a.dtype != "<f4") || a.shape != std::vector<int>{N,N})
        throw std::runtime_error("Invalid camera matrix in COLMAP export");
    cv::Matx<double,N,N> result;
    a.to_mat().convertTo(result, CV_64F);
    if (!cv::checkRange(result)) throw std::runtime_error("Non-finite camera matrix");
    if constexpr (N == 3) {
        if (result(0,0) <= 0 || result(1,1) <= 0)
            throw std::runtime_error("Invalid camera focal length");
    } else {
        const auto R = result.template get_minor<3,3>(0,0);
        if (cv::norm(result.row(3) - cv::Matx14d(0,0,0,1)) > 1e-8 ||
            cv::norm(R.t() * R - K::eye()) > 1e-5 || cv::determinant(R) <= 0)
            throw std::runtime_error("Invalid camera pose in COLMAP export");
    }
    return result;
}

void write_calibration(std::ostream& cameras, std::ostream& json, const K& k, cv::Size size) {
    cameras << "# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n1 PINHOLE "
            << size.width << ' ' << size.height << ' ' << std::setprecision(17)
            << k(0,0) << ' ' << k(1,1) << ' ' << k(0,2) << ' ' << k(1,2) << '\n';
    json << std::setprecision(17) << "{\n  \"camera_model\":\"PINHOLE\","
         << "\n  \"fl_x\":" << k(0,0) << ", \"fl_y\":" << k(1,1)
         << ", \"cx\":" << k(0,2) << ", \"cy\":" << k(1,2)
         << ", \"w\":" << size.width << ", \"h\":" << size.height << ",\n  \"frames\":[\n";
}

void write_pose(std::ostream& images, std::ostream& json, std::size_t id,
                const std::string& name, const Pose& world_from_image) {
    const Pose camera = world_from_image.inv();
    const auto q = cv::Quatd::createFromRotMat(camera.get_minor<3,3>(0,0)).normalize();
    images << id << ' ' << q.w << ' ' << q.x << ' ' << q.y << ' ' << q.z << ' '
           << camera(0,3) << ' ' << camera(1,3) << ' ' << camera(2,3)
           << " 1 " << name << "\n\n";

    // Nerfstudio uses camera-to-world and OpenGL camera axes.
    if (id) json << ",\n";
    json << "    {\"file_path\":\"images/" << name << "\", \"transform_matrix\":[";
    for (int row = 0; row < 4; ++row) {
        if (row) json << ',';
        json << '[' << world_from_image(row,0) << ',' << -world_from_image(row,1) << ','
             << -world_from_image(row,2) << ',' << world_from_image(row,3) << ']';
    }
    json << "]}";
}

void write_points(std::ostream& points, std::ostream& ply, std::size_t& count,
                  const cv::Mat& depth, const K& k, const Pose& T) {
    for (int v = 0; v < depth.rows; v += 64) {
        for (int u = 0; u < depth.cols; u += 64) {
            const double z = depth.at<float>(v,u);
            if (!(z >= 0.1 && z <= 3)) continue;
            const cv::Vec3d p((u-k(0,2))*z/k(0,0), (v-k(1,2))*z/k(1,1), z);
            if (cv::norm(p) > 2) continue;
            const auto xyz = T * cv::Vec4d(p[0],p[1],p[2],1);
            // Match the original uncolored depth samples without fabricating
            // a feature track or reprojection measurement.
            points << count++ << ' ' << xyz[0] << ' ' << xyz[1] << ' ' << xyz[2]
                   << " 0 0 0 0.000000\n";
            ply << xyz[0] << ' ' << xyz[1] << ' ' << xyz[2] << " 0 0 0\n";
        }
    }
}

void publish(const fs::path& folder, const fs::path& root) {
    const auto sparse = root / "sparse" / "0";
    if (fs::exists(folder / "images")) {
        if (fs::is_symlink(root / "images")) throw std::runtime_error("Unexpected image directory link");
        fs::create_directory(root / "images");
        for (const auto& entry : fs::directory_iterator(folder / "images"))
            fs::rename(entry.path(), root / "images" / entry.path().filename());
    }
    for (const auto& dir : {root / "sparse", sparse}) {
        if (fs::is_symlink(dir)) throw std::runtime_error("Unexpected COLMAP directory link");
        fs::create_directory(dir);
    }
    for (const char* file : {"cameras.txt", "images.txt", "points3D.txt"})
        fs::rename(folder / file, sparse / file);
    for (const char* file : {"pointcloud.ply", "transforms.json"})
        fs::rename(folder / file, root / file);
}

}  // namespace

void export_colmap(const fs::path& directory) {
    maps::MapStore db(directory / "map.sqlite3");
    const auto stamps = db.stamps(Scope::Frame);
    if (stamps.empty()) throw std::runtime_error("Cannot export an empty map");
    const K depth_k = matrix<3>(db.read(Scope::Map, 0, {"intrinsics"}).at("intrinsics"));
    K image_k = depth_k;
    Pose left_from_image = Pose::eye();
    const auto first = std::to_string(stamps.front()) + ".png";
    // Export one consistent camera. A partial RGB recording or missing
    // extrinsic falls back to the synchronized left images for all frames.
    const bool color = db.get(Scope::Map, 0, "rgb_camera_intrinsics") &&
        db.get(Scope::Map, 0, "T_rgb_to_infra1") &&
        std::all_of(stamps.begin(), stamps.end(), [&](auto stamp) {
            return fs::is_regular_file(directory / "rgb" / (std::to_string(stamp) + ".png"));
        });
    const auto folder = directory / (color ? "rgb" : "images");
    const bool legacy = !color && !fs::is_regular_file(folder / first);
    if (color || legacy) {
        // Separate RGB streams and legacy image_<stamp>.png files have
        // their own camera model. Use the left calibration for depth only.
        const auto rgb = db.read(Scope::Map, 0, {"rgb_camera_intrinsics", "T_rgb_to_infra1"});
        image_k = matrix<3>(rgb.at("rgb_camera_intrinsics"));
        left_from_image = matrix<4>(rgb.at("T_rgb_to_infra1"));
    }

    Staging stage(directory);
    if (color) fs::create_directory(stage.path / "images");
    auto cameras = stage.create("cameras.txt");
    auto images = stage.create("images.txt");
    auto json = stage.create("transforms.json");
    auto points = stage.create("points3D.txt");
    auto ply = stage.create("pointcloud.ply");
    images << "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[]\n"
           << std::fixed << std::setprecision(6);
    points << "# POINT3D_ID X Y Z R G B ERROR TRACK[]\n" << std::fixed << std::setprecision(6);
    ply << "ply\nformat ascii 1.0\nelement vertex ";
    const auto count_offset = ply.tellp();
    // Backfill the count after streaming one depth image at a time.
    ply << std::string(20,' ') << "\nproperty float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        << std::fixed << std::setprecision(6);
    cv::Size size;
    std::size_t vertices{};
    for (std::size_t i = 0; i < stamps.size(); ++i) {
        const auto stamp = stamps[i];
        const auto suffix = std::to_string(stamp) + ".png";
        const auto name = (color || legacy) ? "image_" + suffix : suffix;
        const auto file = folder / (legacy ? name : suffix);
        if (!fs::is_regular_file(file)) throw std::runtime_error("Missing image " + file.string());
        const auto image = cv::imread(file.string(), cv::IMREAD_UNCHANGED);
        if (image.empty()) throw std::runtime_error("Unreadable image " + file.string());
        if (color) fs::copy_file(file, stage.path / "images" / name);
        if (!i) {
            size = image.size();
            write_calibration(cameras, json, image_k, size);
        }
        const auto fields = db.read(Scope::Frame, stamp, {"pose", "depth"});
        const auto pose = matrix<4>(fields.at("pose"));
        const auto depth = fields.at("depth").to_mat();
        if (image.size() != size || depth.dims != 2 || depth.type() != CV_32FC1 ||
            depth.empty() || (!color && !legacy && depth.size() != size))
            throw std::runtime_error("Inconsistent image/depth at " + std::to_string(stamp));
        write_pose(images, json, i, name, pose * left_from_image);
        write_points(points, ply, vertices, depth, depth_k, pose);
    }
    json << "\n  ]\n}\n";
    ply.seekp(count_offset);
    ply << vertices;
    cameras.close();
    images.close();
    points.close();
    ply.close();
    json.close();
    publish(stage.path, directory);
}

}  // namespace tinynav::mapping
