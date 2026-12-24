#!/usr/bin/env bash
# Convenience launcher for a local ROS 2 installation and the runtime/jetson presets.
set -e
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -z "${ROS_DISTRO:-}" && -f /opt/ros/humble/setup.bash ]]; then
    source /opt/ros/humble/setup.bash
fi
bin="${TINYNAV_BUILD_DIR:-$repo/build-runtime}/tinynav"
if [[ ! -x "$bin" ]]; then
    printf 'Missing %s. Build the runtime preset first.\n' "$bin" >&2
    exit 1
fi
if [[ -d "$repo/build-deps/gtsam-4.2/lib" ]]; then
    export LD_LIBRARY_PATH="$repo/build-deps/gtsam-4.2/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
original="$repo/../tinynav-main"
if [[ -d "$repo/../tinynav_db_cpp" ]]; then
    export TINYNAV_DB_PATH="${TINYNAV_DB_PATH:-$repo/../tinynav_db_cpp}"
fi
if [[ -d "$original/app/frontend/build/web" ]]; then
    export TINYNAV_SITE="${TINYNAV_SITE:-$original/app/frontend/build/web}"
fi
if [[ -d "$original/tinynav/models" ]]; then
    export TINYNAV_MODEL_DIR="${TINYNAV_MODEL_DIR:-$original/tinynav/models}"
fi
exec "$bin" "$@"
