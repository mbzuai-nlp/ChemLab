"""Client, broker and wire format against a stand-in renderer in this process: python -m unittest discover tests (numpy only).

The stand-in keeps the real server's rules (one connection at a time, SETUP without a reply, POSES answered with IMAGES of the same
step).  These tests say nothing about Unreal Engine itself.
"""
import os
import socket
import struct
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import clrb_protocol as P  # noqa: E402
from broker import Broker  # noqa: E402
from ue5_client import FrameError, Ue5Frames, check_packet  # noqa: E402


class StandIn:
    """red = x of the first body in mm (mod 256), green = number of bodies, blue = fx of the camera; depth = 1000 + step"""

    def __init__(self, wrong_step=False):
        self.wrong_step, self.setups, self.renders, self.conns = wrong_step, 0, 0, 0
        self.ls = socket.create_server(("127.0.0.1", 0), backlog=1)
        self.port = self.ls.getsockname()[1]
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                c, _ = self.ls.accept()
            except OSError:
                return
            self.conns += 1
            rx, setup = P.Receiver(c), None
            try:
                while True:
                    m = rx.recv()
                    if m.type == P.SETUP:
                        setup, self.setups = m.meta, self.setups + 1
                    elif m.type == P.CTRL:
                        break
                    elif m.type == P.POSES:
                        x = struct.unpack("<f", bytes(m.body)[:4])[0]
                        rgb, dep = [], []
                        for cam in setup["cams"]:
                            g = setup["cameras"][cam]
                            n = g["width"] * g["height"]
                            rgb.append(bytes([round(x * 1000) % 256, len(setup["bodies"]), round(g["K"][0][0])]) * n)
                            dep.append(np.full(n, 1000 + m.step, "<u2").tobytes())
                        blobs = rgb + (dep if setup["depth"] else [])
                        self.renders += 1
                        step = m.step + self.wrong_step
                        P.send_msg(c, P.IMAGES, step, {"step": step, "cams": setup["cams"], "format": "raw", "sizes": [len(b) for b in blobs],
                                                       "depth_format": "raw16" if setup["depth"] else None}, b"".join(blobs))
            except (OSError, ConnectionError, ValueError):
                pass
            finally:
                c.close()


def packet(x=0.05, n=2, step=7, fx=8.0):
    K = [[fx, 0, 8.0], [0, fx, 6.0], [0, 0, 1]]
    cam = {"K": K, "T_world2c": np.eye(4).tolist(), "width": 16, "height": 12}
    return {"step_id": step, "t_sim_s": 0.0, "frame": "world", "joints": {}, "cameras": {"room": dict(cam), "wrist": dict(cam)},
            "bodies": [{"name": "b%d" % i, "usd_path": "/b%d" % i, "pose": [x if i == 0 else 0.0, 0, 0, 0, 0, 0, 1]} for i in range(n)]}


class Link(unittest.TestCase):
    def test_colour_depth_and_setup(self):
        r = StandIn()
        f = Ue5Frames(port=r.port, timeout_s=10)
        out = f.render(packet(0.05, 2, step=3))
        self.assertEqual(out["room"]["rgb"].shape, (12, 16, 3))
        self.assertEqual(out["room"]["rgb"][0, 0].tolist(), [50, 2, 8])
        self.assertEqual(int(out["wrist"]["depth"][5, 5]), 1003)
        f.render(packet(0.06, 2, step=4))
        self.assertEqual(r.setups, 1)                       # the same cameras and bodies: no new SETUP
        out = f.render(packet(0.06, 2, step=5, fx=9.0))     # another lens
        self.assertEqual((r.setups, int(out["room"]["rgb"][0, 0, 2])), (2, 9))
        f.close()

    def test_wrong_step_is_refused(self):
        f = Ue5Frames(port=StandIn(wrong_step=True).port, timeout_s=10)
        self.assertRaises(FrameError, f.render, packet())

    def test_no_renderer(self):
        s = socket.create_server(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.assertRaises(FrameError, Ue5Frames(port=port, timeout_s=2).render, packet())

    def test_bad_packets(self):
        p = packet()
        p["bodies"][0]["pose"] = [0, 0, 0, 1, 1, 0, 0]
        self.assertRaises(ValueError, check_packet, p)
        p = packet()
        p["bodies"].append(p["bodies"][0])
        self.assertRaises(ValueError, check_packet, p)

    def test_many_clients_share_one_renderer(self):
        r = StandIn()
        b = Broker(0, ("127.0.0.1", r.port))
        threading.Thread(target=b.serve_forever, daemon=True).start()
        out, errors = {}, []

        def client(k):
            try:
                f = Ue5Frames(port=b.port, timeout_s=20)
                out[k] = [f.render(packet((10 * k + j) / 1000.0, 2 + k, step=j))["room"]["rgb"][0, 0, :2].tolist() for j in range(5)]
                f.close()
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

        th = [threading.Thread(target=client, args=(k,)) for k in range(6)]
        for t in th:
            t.start()
        for t in th:
            t.join(30)
        b.close()
        self.assertEqual(errors, [])
        self.assertEqual(out, {k: [[10 * k + j, 2 + k] for j in range(5)] for k in range(6)})
        self.assertEqual((r.conns, r.renders), (1, 30))


if __name__ == "__main__":
    unittest.main()
