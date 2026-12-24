#include "maps/map_store.hpp"

#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: tinynav_map_check MAP_DIRECTORY_OR_DATABASE\n";
        return 2;
    }
    try {
        std::filesystem::path path(argv[1]);
        if (std::filesystem::is_directory(path)) path /= "map.sqlite3";
        const tinynav::maps::MapStore db(path);
        const auto s = db.verify();
        std::cout << path << " OK: " << s.frames << " frames, " << s.odometry
                  << " odometry samples, " << s.arrays << " arrays, " << s.bytes << " bytes\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Invalid map: " << e.what() << '\n';
        return 1;
    }
}
