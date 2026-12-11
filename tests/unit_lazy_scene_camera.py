"""Unit test for lazy scene-camera subscription in reachability.LiveTopicOverlay."""
from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

import fixture  # noqa: F401
import numpy as np


def _stub_ros():
    mods = {}
    for name, attrs in (
        ("rclpy", {}),
        ("rclpy.callback_groups", {"ReentrantCallbackGroup": lambda: object()}),
        ("rclpy.qos", {"DurabilityPolicy": types.SimpleNamespace(TRANSIENT_LOCAL="tl"),
                       "QoSProfile": lambda **kw: kw}),
        ("sensor_msgs", {}),
        ("sensor_msgs.msg", {"CameraInfo": object, "Image": object}),
        ("std_msgs", {}),
        ("std_msgs.msg", {"String": object}),
        ("tf2_msgs", {}),
        ("tf2_msgs.msg", {"TFMessage": object}),
    ):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        mods[name] = m
    return mods


class _FakePub:
    def __init__(self):
        self.viewers = 0

    def get_subscription_count(self):
        return self.viewers

    def publish(self, msg):
        pass


class _FakeNode:
    def __init__(self):
        self.pub = _FakePub()
        self.active_subs = []
        self.destroyed = []
        self.timers = []

    def create_publisher(self, msg_cls, topic, qos):
        return self.pub

    def create_subscription(self, msg_cls, topic, cb, qos, callback_group=None):
        sub = types.SimpleNamespace(topic=topic, cb=cb)
        self.active_subs.append(sub)
        return sub

    def destroy_subscription(self, sub):
        self.active_subs.remove(sub)
        self.destroyed.append(sub.topic)

    def create_timer(self, period, cb, callback_group=None):
        t = types.SimpleNamespace(period=period, cb=cb)
        self.timers.append(t)
        return t

    def destroy_timer(self, t):
        if t in self.timers:
            self.timers.remove(t)


class TestLazySceneCameraSub(unittest.TestCase):
    def test_scene_camera_not_subscribed_until_viewer_and_destroyed_when_idle(self):
        from rammp_drinking import reachability

        node = _FakeNode()
        with mock.patch.dict(sys.modules, _stub_ros()):
            ov = reachability.LiveTopicOverlay(node)

        topics = [s.topic for s in node.active_subs]
        self.assertIn("/tf_static", topics)
        self.assertIn("/arm/robot_description", topics)
        self.assertFalse(any("scene_camera" in t for t in topics), topics)

        node.pub.viewers = 1
        ov._tick()
        topics = [s.topic for s in node.active_subs]
        self.assertIn("/scene_camera/color/image_raw", topics)
        self.assertIn("/scene_camera/color/camera_info", topics)

        ov._rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        node.pub.viewers = 0
        ov._tick()
        topics = [s.topic for s in node.active_subs]
        self.assertFalse(any("scene_camera" in t for t in topics), topics)
        self.assertIn("/scene_camera/color/image_raw", node.destroyed)
        self.assertIn("/scene_camera/color/camera_info", node.destroyed)
        self.assertIsNone(ov._rgb)

        ov.close()
        self.assertEqual(node.active_subs, [])


if __name__ == "__main__":
    unittest.main()
