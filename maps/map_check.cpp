#include "maps/navigation_map.hpp"

#include <iostream>

int main(int argc, char** argv) {
    const bool navigation = argc == 3 && std::string(argv[1]) == "--navigation";
    if (!navigation && argc != 2) {
        std::cerr << "Usage: tinynav_map_check [--navigation] MAP_DIRECTORY_OR_DATABASE\n";
        return 2;
    }
    try {
        std::filesystem::path path(argv[argc - 1]);
        if (std::filesystem::is_directory(path)) path /= "map.sqlite3";
        const tinynav::maps::MapStore db(path);
        const auto s = db.verify();
        if (navigation) {
            const auto map = tinynav::maps::load_navigation_map(db);
            std::uint64_t id = 0;
            for (const auto stamp : map.stamps) {
                read_vlad(db, map, stamp);
                read_keyframe(db, map, stamp, ++id);
            }
        }
        std::cout << path << (navigation ? " navigation data" : "") << " OK: "
                  << s.frames << " frames, " << s.odometry << " odometry samples, "
                  << s.arrays << " arrays, " << s.bytes << " bytes\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Invalid map: " << e.what() << '\n';
        return 1;
    }
}
