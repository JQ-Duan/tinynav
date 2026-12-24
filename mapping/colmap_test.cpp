#include "mapping/colmap.hpp"
#include "maps/map_store.hpp"

#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {

namespace fs = std::filesystem;
using namespace tinynav::maps;
using tinynav::mapping::export_colmap;

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

struct Temporary {
    char path[64] = "/tmp/tinynav-colmap-XXXXXX";
    Temporary() { check(mkdtemp(path), "Cannot create temporary directory"); }
    ~Temporary() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

std::string content(const fs::path& path) {
    std::ifstream in(path);
    check(in.is_open(), "Missing export file");
    return {std::istreambuf_iterator<char>(in), {}};
}

void verify(const fs::path& root, bool color) {
    const auto sparse = root / "sparse" / "0";
    const auto camera = content(sparse / "cameras.txt");
    const auto expected = color ? "1 PINHOLE 20 12 11 12 9 5" : "1 PINHOLE 65 65 100 100 0 0";
    check(camera.find(expected) != std::string::npos, "Incorrect image calibration or size");
    const double y = color ? 2.5 : 2;
    std::istringstream images(content(sparse / "images.txt"));
    std::string line;
    while (std::getline(images, line) && !line.empty() && line[0] == '#') {}
    int id, camera_id;
    double w, qx, qy, qz, tx, ty, tz;
    std::string name;
    check(bool(std::istringstream(line) >> id >> w >> qx >> qy >> qz >> tx >> ty >> tz
                                        >> camera_id >> name), "Bad COLMAP pose record");
    check(id == 0 && camera_id == 1 && qx == 0 && qy == 0 && std::abs(w*qz+0.5) < 1e-6 &&
          tx == -y && ty == 1 && tz == -3, "Expected world-to-image pose");
    check(name == (color ? "image_42.png" : "42.png"), "Wrong image path");
    check(fs::is_regular_file(root / "images" / name), "Missing referenced image");
    const auto points = content(sparse / "points3D.txt");
    check(points.find("\n0 1.000000 2.000000 4.000000 0 0 0 0.000000\n") != std::string::npos &&
          points.find("\n1 ") == std::string::npos, "Invalid depth sample");
    const auto ply = content(root / "pointcloud.ply");
    check(ply.find("element vertex 1 ") != std::string::npos &&
          ply.find("\n1.000000 2.000000 4.000000 0 0 0\n") != std::string::npos, "PLY output");
    cv::FileStorage json((root / "transforms.json").string(), cv::FileStorage::READ);
    auto frame = json["frames"][0];
    auto T = frame["transform_matrix"];
    check(std::string(frame["file_path"]) == "images/" + name &&
          double(T[0][1]) == 1 && double(T[1][0]) == 1 && double(T[2][2]) == -1 &&
          double(T[1][3]) == y, "Expected OpenGL camera-to-world transform");
}

void run() {
    Temporary tmp;
    fs::path root(tmp.path);
    fs::create_directory(root / "images");
    const cv::Mat gray(65,65,CV_8U,cv::Scalar(31));
    check(cv::imwrite((root / "images/42.png").string(), gray), "Cannot write left image");
    {
        MapStore db(root / "map.sqlite3", OpenMode::Create);
        const cv::Matx33d k(100,0,0, 0,100,0, 0,0,1);
        const cv::Matx33d rgb(11,0,9, 0,12,5, 0,0,1);
        auto offset = cv::Matx44d::eye();
        offset(0,3) = 0.5;
        db.write(Scope::Map, 0, {{"intrinsics", Array::from_mat(cv::Mat(k))},
            {"rgb_camera_intrinsics", Array::from_mat(cv::Mat(rgb))},
            {"T_rgb_to_infra1", Array::from_mat(cv::Mat(offset))}});
        const cv::Matx44d pose(0,-1,0,1, 1,0,0,2, 0,0,1,3, 0,0,0,1);
        cv::Mat depth = cv::Mat::zeros(gray.size(), CV_32F);
        depth.at<float>(0,0) = 1;
        depth.at<float>(0,64) = 2.0f;
        depth.at<float>(64,0) = std::numeric_limits<float>::quiet_NaN();
        db.write(Scope::Frame,42,{{"pose",Array::from_mat(cv::Mat(pose))},
                                  {"depth",Array::from_mat(depth)}});
        db.write(Scope::Odom,43,{{"pose",Array::from_mat(cv::Mat(pose))}});
    }
    export_colmap(root);
    verify(root, false);
    fs::create_directory(root / "rgb");
    check(cv::imwrite((root / "rgb/42.png").string(), cv::Mat::ones(12,20,CV_8UC3)), "RGB write");
    export_colmap(root);
    verify(root, true);
    check(content(root / "images/image_42.png") == content(root / "rgb/42.png"), "RGB bytes changed");
    const auto saved = content(root / "transforms.json");
    std::ofstream(root / "rgb/42.png") << "invalid";
    bool rejected = false;
    try { export_colmap(root); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected && content(root / "transforms.json") == saved, "Published a failed export");
    check(MapStore(root / "map.sqlite3").verify().frames == 1, "Map modified by export");
}

}  // namespace

int main() {
    try { run(); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    return 0;
}
