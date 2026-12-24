"""Exercise the C++ service with temporary data and isolated, synthetic ROS messages."""
import base64
import http.client
import json
from pathlib import Path
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time


def test_server(root, port, commands):
    addr = ("127.0.0.1", port)

    def request(path, body=None, status=200, method=None, headers=None):
        client = http.client.HTTPConnection(*addr, timeout=4)
        try:
            method = method or ("POST" if body is not None else "GET")
            payload = json.dumps(body) if isinstance(body, dict) else body
            client.request(method, path, body=payload, headers=headers or {})
            response = client.getresponse()
            data = response.read()
            assert response.status == status, (method, path, status, response.status, data[:200])
            if response.getheader("Content-Type").startswith("application/json"):
                return json.loads(data)
            return data
        finally:
            client.close()

    def signal(line):
        commands.write(line + "\n")
        commands.flush()

    def wait_for(predicate, label):
        end = time.monotonic() + 4
        while not predicate():
            if time.monotonic() > end:
                raise AssertionError(label)
            time.sleep(.03)

    def wait_state(expected):
        file = root / "state"
        wait_for(lambda: file.exists() and file.read_text() == expected, expected)

    def stream(path, predicate=bool, binary=False):
        with socket.create_connection(addr, timeout=4) as sock, sock.makefile("rb") as reader:
            sock.sendall((f"GET /ws/{path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                          "Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
                          "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n").encode())
            assert reader.readline().startswith(b"HTTP/1.1 101"), path
            while reader.readline().strip():
                pass
            if path == "teleop":
                message = b'{"linear_x":0}'
                mask = b'\x99\x44\x88\x07'
                sock.sendall(bytes((129, len(message) | 128)) + mask +
                             bytes(b ^ mask[i % 4] for i, b in enumerate(message)))
            for _ in range(15):
                opcode, length = reader.read(2)
                assert opcode == (130 if binary else 129)
                if length >= 126:
                    length = int.from_bytes(reader.read(2 if length == 126 else 8), "big")
                data = reader.read(length)
                if not binary:
                    data = json.loads(data)
                if predicate(data):
                    return data
            raise AssertionError(path)

    assert request("/") == b"TinyNav"
    (root / "site/escape").symlink_to(root / "maps")
    request("/escape/test/map.sqlite3", status=404)
    request("/%2e%2e/maps", status=400)
    request("/map/preview/test%2Fother", status=400)
    request("/bag/start", {}, 403, headers={"Origin": "https://unrelated.invalid"})
    request("/map/build", "{", 400)
    assert request("/device/info")["deviceId"]
    assert request("/device/sysinfo")["mem_total_gb"] > 0
    assert request("/sensor/mode")["mode"]
    assert "/slam/depth" in request("/sensor/image-topics")["topics"]
    assert not request("/device/status")["motionEnabled"]
    assert stream("status")["online"]
    assert stream("teleop")["detail"] == "Motion commands disabled"
    assert stream("pose")["x"] == .5
    assert stream("nav-progress")["total"] == 2
    jpeg = stream("preview?topic=%2Fcamera%2Fcamera%2Finfra1%2Fimage_rect_raw&quality=high", binary=True)
    assert jpeg.startswith(b"\xff\xd8")
    request("/action/command", {"command": "stand"}, 403)
    request("/action/command", {"command": "invalid"}, 400)
    request("/nav/nodes/enable", {}, 409)
    request("/map/current", status=404)
    assert request("/files/maps")["files"][0]["name"] == "test"
    preview = request("/map/preview/test")
    assert preview["width"] == 3 and preview["height"] == 2
    png = request(preview["imageUrl"])
    assert png.startswith(b"\x89PNG") and struct.unpack(">II", png[16:24]) == (3, 2)
    assert request("/map/set-active/test", {})["active"] == "test"
    assert (root / "map").resolve() == root / "maps/test"
    assert request("/map/current")["resolution"] == 1
    assert request("/map/image") == png
    assert stream("map-update")["map"] == "test"
    poi = {"name": "实验室", "position": [0., 0., 7.]}
    snap = request("/map/preview/test/pois", poi)
    assert snap["position"] == [1., 1., 1.]
    current = request("/map/pois", poi)
    assert current["position"] == poi["position"]
    assert request("/map/pois")["pois"] == [snap, current]
    request("/map/preview/test/pois/0", method="DELETE")
    request("/poi/0", method="DELETE", status=404)
    request("/nav/nodes/enable", {})
    plan = stream("planning", lambda p: p["localized"] and p["obstacle_image"] and p["esdf_image"])
    assert plan["grid_info"]["width"] == 3 and plan["odom_pose"]["x"] == .5
    assert base64.b64decode(plan["obstacle_image"]).startswith(b"\x89PNG")
    request("/files/maps/test", method="DELETE", status=409)
    request("/nav/send-pois", {"poi_ids": [1]}, 403)
    request("/nav/send-pois", {"poi_ids": []})
    request("/nav/go-to-poi", {"poi_id": 1}, 403)
    request("/nav/manual-target", {"x": 1, "y": 2, "z": 0})
    stream("planning", lambda p: p["nav_target_pose"] == {"x": 1., "y": 2.})
    for cmd in ("pause", "resume", "cancel"):
        request("/nav/" + cmd, {}, 409)
    request("/nav/restart", {})
    assert request("/nav/status")["navNodesRunning"]
    request("/nav/nodes/disable", {})
    assert not request("/nav/status")["navNodesRunning"]
    request("/poi/1", method="DELETE")
    assert request("/map/pois")["pois"] == []
    request("/map/build", {}, 400)
    wait_state("idle")
    signal("navigation")
    wait_state("navigation")
    assert request("/nav/status")["navNodesRunning"] and not request("/nav/status")["navActive"]
    signal("navigation")
    wait_state("idle")
    assert not request("/nav/status")["navNodesRunning"]
    (root / "rosbags/empty").mkdir()
    assert not request("/files/bags")["files"]
    for mode, expected in (("silent", "messages"), ("missing_imu", "/imu"),
                           ("missing_depth", "/depth/image_rect_raw")):
        signal("source " + mode)
        time.sleep(.1)
        request("/bag/start", {})
        time.sleep(.7)
        assert not request("/files/bags")["files"]
        stopped = request("/bag/stop", {}, 422)
        status = request("/bag/status")
        assert not status["bagFileReady"] and expected in status["bagError"], (mode, status)
        assert stopped["detail"] == status["bagError"]
        assert expected in request("/map/build", {}, 400)["detail"]
        files = request("/files/bags")["files"]
        if mode == "silent":
            assert not files
        else:
            assert len(files) == 1 and not files[0]["ready"] and expected in files[0]["error"]
            request("/files/bags/" + files[0]["name"], method="DELETE")
    signal("source all")
    time.sleep(.1)
    signal("realsense_bag_record")
    wait_state("realsense_bag_record")
    assert not request("/files/bags")["files"]
    assert not request("/bag/status")["bagFileReady"]
    request("/bag/start", {}, 409)
    assert request("/bag/status")["status"] == "recording"
    time.sleep(2)
    signal("realsense_bag_record")
    wait_state("idle")
    assert request("/device/status")["bagFileReady"]
    listed = request("/files/bags")["files"]
    assert len(listed) == 1 and listed[0]["ready"]
    name = listed[0]["name"]
    bag = root / "rosbags" / name
    report = json.loads((bag / "imu_quality.json").read_text())
    assert report["samples"] > 0, report
    with sqlite3.connect(next(bag.glob("*.db3"))) as db:
        assert db.execute("SELECT count(*) FROM messages").fetchone()[0] > report["samples"]
    request("/map/build", {"bag_name": "../bad"}, 400)
    (bag / "metadata.yaml").rename(bag / "metadata.hidden")
    assert not request("/device/status")["bagFileReady"]
    assert "metadata" in request("/map/build", {}, 400)["detail"]
    (bag / "metadata.hidden").rename(bag / "metadata.yaml")
    assert request("/device/status")["bagFileReady"]
    new = request("/map/build", {"bag_name": name})["map_name"]
    request("/bag/start", {}, 409)
    assert request("/device/status")["mapStatus"] == "building"
    time.sleep(.6)
    assert (root / "map").resolve() == root / "maps" / new
    assert request("/device/status")["mapStatus"] == "success"
    (bag / "simulate_failure").touch()
    request("/map/build", {})
    time.sleep(.6)
    failed = request("/device/status")
    assert failed["mapStatus"] == "failed" and failed["mapError"] == "Simulated failure"
    assert (root / "map").resolve() == root / "maps" / new
    assert failed["rawState"] == "idle"
    (bag / "simulate_failure").unlink()
    signal("rosbag_build_map")
    wait_state("rosbag_build_map")
    wait_state("idle")
    assert request("/device/status")["mapStatus"] == "success"
    retry = (root / "map").resolve().name
    assert retry != new
    request("/files/maps/" + new, method="DELETE")
    request("/files/maps/" + retry, method="DELETE")
    request("/files/bags/" + name, method="DELETE")
    assert request("/files/bags")["files"] == []
    assert len(list((root / "trash").iterdir())) == 5
    assert not (root / "map").is_symlink()
    stalled = socket.create_connection(addr, timeout=4)
    stalled.sendall(b"GET /device/status HTTP/1.1\r\n")
    time.sleep(.15)
    return stalled


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tempdir:
        server = subprocess.Popen([sys.argv[1], tempdir], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)
        try:
            for line in server.stdout:
                if line.startswith("PORT "):
                    stalled = test_server(Path(tempdir), int(line.split()[1]), server.stdin)
                    break
            else:
                raise AssertionError("Server failed to start")
        finally:
            server.stdin.close()
            try:
                assert server.wait(timeout=4) == 0
                if "stalled" in globals():
                    stalled.close()
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
                raise
