#include "backend/planning.hpp"
#include "backend/route.hpp"
#include "backend/ros_output.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace tinynav::backend;
using namespace tinynav::maps;

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

const cv::Matx33d facing_x(0,0,1, -1,0,0, 0,-1,0);

void local() {
    const auto robot = robot_specs("pi_plus");
    const Pose camera(facing_x, facing_x * robot.camera_offset);
    const cv::Matx33d K(120,0,120, 0,120,90, 0,0,1);
    const auto target = Point(3, 0, 0);
    LocalPlanner local(robot);
    check(local.plan(camera, target).empty(), "Planned without depth");
    check(!local.update(cv::Mat::zeros(180, 240, CV_32F), K, camera), "Empty depth accepted");
    cv::Mat image(180, 240, CV_32F, cv::Scalar(4));
    check(local.update(image, K, camera), "Valid depth rejected");
    check(cv::countNonZero(local.obstacle_mask()) == 0, "Obstacle beyond local horizon");
    auto path = local.plan(camera, target);
    check(path.size() == 4, "Wrong output spacing");
    check(std::abs(path.back().translation()[0] - 0.93) < 1e-8, "Nominal velocity mismatch");
    check(std::abs(path.back().translation()[1]) < 1e-8, "Not driving straight");
    check(local.plan(camera, {0,3,0}).back().translation()[1] > 0, "Turn direction");
    const auto corners = local.footprint(camera);
    check(cv::norm(corners[0] - corners[2]) > 0.48, "Robot footprint");
    check(cv::norm(corners[0] + corners[2]) < 1e-8, "Camera offset");

    image.setTo(0.5f);
    for (int i = 0; i < 3; ++i) check(local.update(image, K, camera), "Obstacle update");
    check(cv::countNonZero(local.obstacle_mask()) > 0, "Missed near wall");
    const auto reverse = local.plan(camera, target);
    check(!reverse.empty() && reverse.back().translation()[0] < 0, "Reverse near wall");
    Controller controller(robot);
    controller.set_path(reverse, 0);
    check(controller.command(0.1).linear == -0.3, "Reverse speed");
    const auto shifted = Pose(facing_x, {15, 2, 1});
    image.setTo(4.f);
    check(local.update(image, K, shifted), "Rolling update failed");
    check(cv::countNonZero(local.obstacle_mask()) == 0, "Grid rolled stale obstacle");
}

void control() {
    const auto robot = robot_specs("pi_plus");
    Controller controller(robot);
    const Pose start(facing_x, {0,0,0});
    const Pose ahead(facing_x, {1,0,0});
    check(controller.command(1).linear == 0, "Controller starts moving");
    controller.set_path({start, ahead}, 1);
    check(controller.command(1.01).linear == 0.1, "Minimum launch speed");
    check(std::abs(controller.command(1.11).linear-0.16) < 1e-9, "Acceleration limit");
    check(controller.command(2.01).linear == 0, "Stale command");
    controller.set_path({start, Pose(facing_x, {0.1,0.6,0})}, 3);
    const auto turn = controller.command(3.1);
    check(turn.yaw > 0 && turn.yaw <= 0.6 && turn.linear == 0, "Rotate-first gate");
    controller.stop();
    check(controller.command(3.15).yaw == 0, "Failed hard stop");
    controller.set_path({start, Pose(facing_x, {-0.2,0,0})}, 4);
    check(std::abs(controller.command(4.5).linear+0.09) < 1e-8, "Stale slow reverse");
    check(controller.command(5).linear == 0, "Stale reverse");
    for (const auto& name : {"go2", "go2w", "b2", "b2w", "g1", "pi_plus"})
        check(robot_specs(name).length > 0, "Missing robot configuration");
    const auto msg = odometry(ahead, Header{}, "camera");
    check(cv::norm(decode_pose(msg).matrix-ahead.matrix) < 1e-9, "Quaternion conversion");
}

void global() {
    const auto pois = parse_pois(R"({"10":{"position":[8,1,0]},"2":{"position":[1,1,0]}})");
    check(pois.size() == 2 && pois[0][0] == 1, "POI numeric order");
    check(parse_pois("{}").empty(), "Unable to clear POIs");
    try {
        parse_pois(R"({"0":{"position":[1,0]}})");
        throw std::runtime_error("Accepted invalid POI");
    } catch (const std::invalid_argument&) {}
    NavigationMap map;
    map.origin = {0,0,0};
    map.resolution_m = 1;
    const int shape[] = {10,4,1};
    map.sdf_map = cv::Mat(3, shape, CV_32F, cv::Scalar(0));
    map.occupancy_grid = cv::Mat(3, shape, CV_8U, cv::Scalar(1));
    map.occupancy_grid.at<uchar>(3,1,0) = 2;
    auto path = global_plan(map, pois[0], pois[1]);
    check(!path.empty() && path.front() == pois[0] && path.back() == pois[1], "Global route");
    for (const auto& p : path) check(p != Point(3,1,0), "Path penetrates obstacle");
    const auto sample = sample_path(path, pois[0]);
    check(sample.remaining > 7 && sample.target[0] > 2 && sample.target[0] < 8, "Path lookahead");
    for (int y = 0; y < 4; ++y) map.occupancy_grid.at<uchar>(3,y,0) = 2;
    check(global_plan(map, pois[0], pois[1]).empty(), "Joined unreachable route endpoints");
    check(global_plan(map, {-0.1,0,0}, pois[1]).empty(), "Out-of-bounds route");
    check(reached({1.45,1,0}, pois[0]) && !reached({1,1,2}, pois[0]), "POI threshold");
    LegProgress leg;
    leg.update(10, 0);
    leg.update(8, 2);
    check(leg.percent == 20 && leg.estimate == 8, "Progress estimate");
}

void real_map(const std::filesystem::path& dir) {
    MapStore db(dir / "map.sqlite3");
    const auto map = load_navigation_map(db);
    std::ifstream in(dir / "pois.json");
    const auto pois = parse_pois(std::string(std::istreambuf_iterator<char>(in), {}));
    check(!pois.empty(), "Test map has no POIs");
    cv::Matx44d first;
    db.read(Scope::Frame, map.stamps.front(), {"pose"}).at("pose").to_mat().copyTo(first);
    auto p = Pose(first).translation();
    std::cout << dir << ":";
    for (const auto& goal : pois) {
        const auto leg = global_plan(map, p, goal);
        check(!leg.empty(), "No route to mapped POI");
        check(reached(leg.back(), goal), "Route endpoint differs from POI");
        std::cout << " " << leg.size();
        p = goal;
    }
    std::cout << " waypoints\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        local();
        control();
        global();
        for (int i = 1; i < argc; ++i) real_map(argv[i]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
