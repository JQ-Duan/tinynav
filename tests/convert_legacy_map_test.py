"""Exercise the offline importer using temporary legacy shelves and NumPy files."""
import json
import os
from pathlib import Path
import pickle
import shelve
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert_legacy_map import convert


class ImportTest(unittest.TestCase):
    stamp = 1791054787359498704  # Not exactly representable as a double.

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "python"
        self.source.mkdir()
        self.output = self.source.parent / "cpp"
        self.pose = np.eye(4)
        self.pose[0, 3] = 0.123456789123
        self.depth = np.array([[1, 2, 3], [4, np.nan, -0.]], dtype=">f4", order="F")
        self.velocity = np.arange(3, dtype=np.float64)
        np.save(self.source / "poses.npy", {self.stamp: self.pose})
        np.save(self.source / "intrinsics.npy", np.eye(3))
        np.save(self.source / "baseline.npy", 0.06)
        np.save(self.source / "occupancy_meta.npy", np.array([1., 2., 3., 0.1], np.float32))
        np.save(self.source / "occupancy_grid.npy", np.zeros((5, 3, 2), np.uint8))
        np.save(self.source / "sdf_map.npy", np.ones((5, 3, 2), np.float32))
        np.save(self.source / "T_rgb_to_infra1.npy", None)
        np.save(self.source / "tf_messages.npy", {0: {"l->r": self.pose}})
        np.save(self.source / "mapping_continuous_odom.npy",
                {self.stamp + 1: (self.pose, self.velocity)})
        self.features = {"kpts": np.zeros((1, 2, 2), np.float32),
                         "mask": np.array([[[True], [False]]]),
                         "descps": np.ones((1, 2, 4), np.float32),
                         "scores": np.ones((1, 2), np.float32)}
        for name, value in (("features", self.features), ("depths", self.depth),
                            ("embeddings", np.ones(4, np.float32)),
                            ("vlad_descriptors", np.ones(4, np.float32))):
            with shelve.open(str(self.source / name)) as shelf:
                shelf[str(self.stamp)] = value
        with shelve.open(str(self.source / "metadata")) as shelf:
            shelf["vlad_centres"] = np.ones((1, 4), np.float32)
        self.video = self.source / "infra1_images_db"
        self.video.mkdir()
        (self.video / "meta.json").write_text(json.dumps({"ts_to_idx": {str(self.stamp): 0}}))
        (self.video / "video.mp4").write_bytes(b"unchanged")
        (self.source / "pois.json").write_text("{}")

    def test_round_trip(self):
        before = {p: p.read_bytes() for p in self.source.rglob("*") if p.is_file()}
        convert(self.source, self.output)
        if "TINYNAV_MAP_CHECK" in os.environ:
            subprocess.run([os.environ["TINYNAV_MAP_CHECK"], "--navigation", str(self.output)],
                           check=True)
        self.assertNotEqual(self.stamp, int(float(self.stamp)))
        with closing(sqlite3.connect(self.output / "map.sqlite3")) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone(), (1,))
            self.assertEqual(db.execute("PRAGMA application_id").fetchone(), (0x544e4156,))
            rows = {(s, t, n): (d, dims, data) for s, t, n, d, dims, data in
                    db.execute("SELECT scope,stamp_ns,name,dtype,shape,data FROM arrays")}
        self.assertEqual(rows["frame", self.stamp, "depth"],
                         ("<f4", "2,3", self.depth.astype("<f4").tobytes()))
        self.assertEqual(rows["frame", self.stamp, "pose"],
                         ("<f8", "4,4", self.pose.astype("<f8").tobytes()))
        for name, value in self.features.items():
            self.assertEqual(rows["frame", self.stamp, "features." + name],
                             (value.dtype.str, ",".join(map(str, value.shape)), value.tobytes()))
        self.assertEqual(rows["map", 0, "baseline"][1], "")
        self.assertNotIn(("map", 0, "T_rgb_to_infra1"), rows)
        self.assertEqual(rows["map", 0, "tf.0.l->r"], rows["frame", self.stamp, "pose"])
        self.assertEqual(rows["odom", self.stamp + 1, "velocity"][2], self.velocity.tobytes())
        self.assertEqual(rows["odom", self.stamp + 1, "pose"], rows["frame", self.stamp, "pose"])
        for item in ("pois.json", "infra1_images_db/meta.json", "infra1_images_db/video.mp4"):
            self.assertEqual((self.output / item).read_bytes(), before[self.source / item])
        self.assertEqual(before, {p: p.read_bytes() for p in self.source.rglob("*") if p.is_file()})

    def test_refuse_overwrite_or_nested_destination(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            convert(self.source, self.output)
        with self.assertRaises(ValueError):
            convert(self.source, self.source / "inside")

    def test_bad_timestamp(self):
        np.save(self.source / "poses.npy", {float(self.stamp): self.pose})
        with self.assertRaisesRegex(ValueError, "timestamp"):
            convert(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_stale_video_index(self):
        (self.video / "meta.json").write_text(json.dumps({"ts_to_idx": {str(self.stamp + 1): 0}}))
        with self.assertRaisesRegex(ValueError, "video frame index"):
            convert(self.source, self.output)
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def test_reject_unknown_pickle_class(self):
        with shelve.open(str(self.source / "features")) as shelf:
            shelf[str(self.stamp)] = Path("unexpected")
        with self.assertRaises(pickle.UnpicklingError):
            convert(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_inconsistent_timestamps(self):
        with shelve.open(str(self.source / "depths")) as shelf:
            shelf[str(self.stamp + 1)] = self.depth
        with self.assertRaisesRegex(ValueError, "depths timestamps"):
            convert(self.source, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
