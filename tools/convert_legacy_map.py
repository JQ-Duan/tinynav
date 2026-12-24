#!/usr/bin/env python3
"""Import a trusted TinyNav Python map into a new C++ map directory.

Use only on your own legacy maps. A NumPy-only allowlist limits the pickle
classes used by shelve and NPY, but is not a sandbox for untrusted inputs.
"""
import argparse
import dbm
import io
import json
from pathlib import Path
import pickle
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing

import numpy as np


SCHEMA = Path(__file__).resolve().parents[1] / "maps" / "schema.sql"
SHELVES = {
    "depths": "depth", "embeddings": "embedding", "features": "features",
    "semantic_embeddings": "semantic_embedding", "patch_tokens": "patch_tokens",
    "vlad_descriptors": "vlad_descriptor", "metadata": "metadata",
}


class ArrayUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # NumPy 2 changed the private package name in serialized arrays.
        core = getattr(np, "_core", None) or np.core
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray"):
            if name in ("_reconstruct", "scalar"):
                return getattr(core.multiarray, name)
        if module in ("numpy.core.numeric", "numpy._core.numeric") and name == "_frombuffer":
            return core.numeric._frombuffer
        raise pickle.UnpicklingError(f"Unsupported pickle class {module}.{name}")


def load_array(path):
    with path.open("rb") as stream:
        fmt = np.lib.format
        version = fmt.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = fmt.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, _, dtype = fmt.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY version in {path}")
        if not dtype.hasobject:
            stream.seek(0)
            return np.load(stream, allow_pickle=False)
        data = ArrayUnpickler(stream).load()
        if not isinstance(data, np.ndarray) or shape != () or data.shape != shape:
            raise ValueError(f"Expected a scalar object array in {path}")
        return data.item()


def timestamp(key):
    # Do not round a nanosecond timestamp through a floating-point type.
    if isinstance(key, bytes):
        key = key.decode("ascii")
    if isinstance(key, str) and str(int(key)) == key:
        key = int(key)
    if isinstance(key, (bool, np.bool_)) or not isinstance(key, (int, np.integer)):
        raise ValueError(f"Invalid nanosecond timestamp {key!r}")
    if not -(1 << 63) <= int(key) < (1 << 63):
        raise ValueError(f"Timestamp out of int64 range {key!r}")
    return int(key)


def insert(conn, scope, stamp, name, value):
    a = np.asarray(value)
    if not 1 <= len(name.encode()) <= 255 or "\0" in name:
        raise ValueError(f"Invalid field name {name!r}")
    if a.dtype.kind not in "biuf" or a.ndim > 32 or any(n > 2**31 - 1 for n in a.shape):
        raise ValueError(f"Unsupported array {name} with dtype {a.dtype} shape {a.shape}")
    dtype = a.dtype.newbyteorder("<")
    shape = ",".join(map(str, a.shape))
    data = a.astype(dtype, order="C", copy=False).tobytes()
    conn.execute("INSERT INTO arrays(scope,stamp_ns,name,dtype,shape,data) VALUES(?,?,?,?,?,?)",
                 (scope, stamp, name, dtype.str, shape, data))


def import_npy(conn, source):
    poses = load_array(source / "poses.npy")
    if not isinstance(poses, dict) or not poses:
        raise ValueError("Expected nonempty timestamp-indexed poses.npy")
    stamps = set()
    for key, pose in poses.items():
        stamp = timestamp(key)
        if np.shape(pose) != (4, 4):
            raise ValueError(f"Expected a 4x4 pose at {stamp}")
        insert(conn, "frame", stamp, "pose", pose)
        stamps.add(stamp)

    for path in sorted(source.glob("*.npy")):
        if path.stem == "poses":
            continue
        value = load_array(path)
        if path.stem == "mapping_continuous_odom":
            for key, sample in value.items():
                stamp = timestamp(key)
                if isinstance(sample, tuple):
                    pose, velocity = sample
                    insert(conn, "odom", stamp, "velocity", velocity)
                else:
                    pose = sample
                insert(conn, "odom", stamp, "pose", pose)
        elif path.stem == "tf_messages":
            for key, transforms in value.items():
                for edge, transform in transforms.items():
                    insert(conn, "map", 0, f"tf.{timestamp(key)}.{edge}", transform)
        elif value is None and path.stem in ("T_rgb_to_infra1", "rgb_camera_intrinsics"):
            print(f"Optional calibration absent: {path.name}", file=sys.stderr)
        else:
            insert(conn, "map", 0, path.stem, value)
    return stamps


def import_shelves(conn, source, stamps):
    consumed = set()
    for stem, field in SHELVES.items():
        base = source / stem
        # dbm.gnu, ndbm and dumb use different file naming conventions.
        parts = [base.with_suffix(s) for s in ("", ".db", ".dat", ".dir", ".pag", ".bak")]
        files = [part for part in parts if part.is_file()]
        if not files:
            if stem in ("semantic_embeddings", "patch_tokens"):
                continue
            raise ValueError(f"Missing map shelf {base}")
        with dbm.open(str(base), "r") as shelf:
            keys = sorted(shelf.keys())
            if stem == "metadata":
                for key in keys:
                    value = ArrayUnpickler(io.BytesIO(shelf[key])).load()
                    insert(conn, "map", 0, key.decode("utf-8"), value)
            else:
                available = {timestamp(key) for key in keys}
                if available - stamps or (stem != "semantic_embeddings" and available != stamps):
                    raise ValueError(f"{stem} timestamps differ from poses.npy")
                for key in keys:
                    value = ArrayUnpickler(io.BytesIO(shelf[key])).load()
                    if field == "features":
                        if not isinstance(value, dict) or not value:
                            raise ValueError(f"Invalid features at {key}")
                        for name, array in value.items():
                            insert(conn, "frame", timestamp(key), "features." + name, array)
                    else:
                        insert(conn, "frame", timestamp(key), field, value)
        consumed.update(files)
    return consumed


def validate_video(directory, stamps):
    if not directory.exists():
        return
    info = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    index = info["ts_to_idx"]
    if not isinstance(index, dict):
        raise ValueError(f"Invalid video metadata in {directory}")
    if not index and not (directory / "video.mp4").exists():
        return  # A capture without an RGB stream has an empty VideoDB.
    video = directory / "video.mp4"
    if not video.is_file() or not video.stat().st_size:
        raise ValueError(f"Empty video in {directory}")
    if ({timestamp(k) for k in index} != stamps or
            any(type(i) is not int for i in index.values()) or
            set(index.values()) != set(range(len(stamps)))):
        raise ValueError(f"Invalid video frame index in {directory}")


def convert(source, destination):
    source = Path(source).resolve(strict=True)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination = destination.resolve()
    if not source.is_dir() or source in destination.parents:
        raise ValueError("Use a source directory and a separate destination outside it")
    for path in source.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected symbolic link in map: {path}")
    if any(source.glob("map.sqlite3*")):
        raise ValueError("Source already contains a C++ database or SQLite sidecar")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "map"
        stage.mkdir()
        with closing(sqlite3.connect(stage / "map.sqlite3")) as conn:
            conn.executescript(SCHEMA.read_text(encoding="utf-8"))
            with conn:
                stamps = import_npy(conn, source)
                consumed = import_shelves(conn, source, stamps)
            if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite integrity check failed")
            count, size = conn.execute("SELECT count(*),sum(length(data)) FROM arrays").fetchone()
        for name in ("infra1_images_db", "rgb_images_db"):
            validate_video(source / name, stamps)
        for path in source.iterdir():
            if path in consumed or path.suffix == ".npy":
                continue
            if path.is_dir():
                shutil.copytree(path, stage / path.name)
            elif path.is_file():
                shutil.copy2(path, stage / path.name)
            else:
                raise ValueError(f"Unsupported sidecar {path}")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {destination}")
        stage.rename(destination)
    print(f"{destination}: {len(stamps)} keyframes, {count} arrays, {size} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        convert(args.source, args.destination)
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, AttributeError,
            EOFError, pickle.UnpicklingError, *dbm.error) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")


if __name__ == "__main__":
    main()
