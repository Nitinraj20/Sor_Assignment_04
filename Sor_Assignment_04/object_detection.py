#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np
import threading
from collections import deque
from ultralytics import YOLO
import time

STOP_DISTANCE = 0.70
EMERGENCY_DISTANCE = 0.35
SLOWDOWN_DISTANCE = 2.0
MIN_APPROACH_SPEED = 0.08
APPROACH_SPEED = 0.15
SEARCH_TURN_SPEED = 0.5
ALIGN_KP = 0.002
DEPTH_HISTORY = 5
CLOSE_FRAMES_REQUIRED = 4
EMERGENCY_FRAMES_REQUIRED = 3


class ObjectHuntNode(Node):
    def __init__(self):
        super().__init__('object_hunt_node')

        self.model = YOLO('yolov8s.pt')
        self.get_logger().info(f"YOLO device: {self.model.device}")

        self.create_subscription(Image, '/camera/image', self.rgb_callback, 10)
        self.create_subscription(Image, '/camera/depth_image', self.depth_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.bridge = CvBridge()

        self.rgb_frame = None
        self.depth_frame = None
        self.lock = threading.Lock()

        self.target_object = None
        self.state = "WAIT"
        self.running = True
        self.dist_history = deque(maxlen=DEPTH_HISTORY)
        self.miss_count = 0
        self.target_locked = False
        self.close_count = 0
        self.emergency_count = 0
        self.last_good_dist = None
        self.bad_read_streak = 0
        self._pending_first_dist = None
        self.last_dist_time = None
        self.locked_box_center = None

        threading.Thread(target=self._spin, daemon=True).start()
        threading.Thread(target=self._input_loop, daemon=True).start()
        threading.Thread(target=self._mission_loop, daemon=True).start()

    def _spin(self):
        while rclpy.ok() and self.running:
            rclpy.spin_once(self, timeout_sec=0.05)

    def rgb_callback(self, msg):
        with self.lock:
            self.rgb_frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

    def depth_callback(self, msg):
        with self.lock:
            self.depth_frame = self.bridge.imgmsg_to_cv2(msg, 'passthrough')

    def _input_loop(self):
        while self.running:
            if self.state in ("WAIT", "DONE"):
                print("\nEnter target object (e.g. bottle, chair, person): ", end='', flush=True)
                target = input().strip().lower()
                if target:
                    self.target_object = target
                    self.dist_history.clear()
                    self.close_count = 0
                    self.emergency_count = 0
                    self.last_good_dist = None
                    self.bad_read_streak = 0
                    self._pending_first_dist = None
                    self.locked_box_center = None
                    self.state = "SEARCH"
                    self.get_logger().info(f"Searching for: {target}")

    def _estimate_distance(self, depth, x1, y1, x2, y2):
        if depth is None:
            return None

        try:
            box_w = x2 - x1
            box_h = y2 - y1

            rx1 = x1 + box_w // 4
            rx2 = x2 - box_w // 4
            ry1 = y1 + box_h // 4
            ry2 = y2 - box_h // 4

            region = depth[ry1:ry2, rx1:rx2]

            if region.size == 0:
                return None

            valid = region[np.isfinite(region)]
            valid = valid[(valid > 0.05) & (valid < 20.0)]

            if len(valid) < 20:
                self.bad_read_streak += 1
                if self.bad_read_streak >= 5:
                    self.last_good_dist = None
                    self._pending_first_dist = None
                    self.dist_history.clear()
                return None

            frame_dist = float(np.median(valid))
            now = time.time()

            if self.last_good_dist is None:
                if self._pending_first_dist is None:
                    self._pending_first_dist = frame_dist
                    return None
                else:
                    if abs(frame_dist - self._pending_first_dist) < 1.5:
                        self.last_good_dist = frame_dist
                        self.last_dist_time = now
                        self._pending_first_dist = None
                        self.bad_read_streak = 0
                    else:
                        self._pending_first_dist = frame_dist
                        return None
            else:
                elapsed = max(now - (self.last_dist_time or now), 0.01)
                max_plausible_change = (APPROACH_SPEED + 0.1) * elapsed + 0.3

                if abs(frame_dist - self.last_good_dist) > max_plausible_change:
                    self.bad_read_streak += 1
                    if self.bad_read_streak >= 8:
                        self.last_good_dist = frame_dist
                        self.last_dist_time = now
                        self.dist_history.clear()
                        self.bad_read_streak = 0
                    return float(np.median(self.dist_history)) if self.dist_history else self.last_good_dist
                else:
                    self.bad_read_streak = 0
                    alpha = 0.3
                    self.last_good_dist = alpha * frame_dist + (1.0 - alpha) * self.last_good_dist
                    self.last_dist_time = now

            self.dist_history.append(self.last_good_dist)
            return float(np.median(self.dist_history))

        except Exception as e:
            self.get_logger().warn(f"Distance estimation error: {e}")
            return None

    def _mission_loop(self):
        cv2.namedWindow("Object Hunt", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Object Hunt", 800, 600)

        while rclpy.ok() and self.running:

            with self.lock:
                frame = self.rgb_frame.copy() if self.rgb_frame is not None else None
                depth = self.depth_frame.copy() if self.depth_frame is not None else None

            if frame is None:
                cv2.waitKey(30)
                continue

            cmd = Twist()

            h, w, _ = frame.shape
            center_x = w // 2
            distance = None

            if self.state == "WAIT":
                self.cmd_pub.publish(Twist())
                self._draw_dashboard(frame, distance)
                cv2.imshow("Object Hunt", frame)

                if cv2.waitKey(30) & 0xFF == ord('q'):
                    self.running = False
                    break

                continue

            results = self.model(frame, verbose=False, imgsz=320, conf=0.15)

            target_box = None
            candidates = []

            for r in results:
                for box in r.boxes:

                    cls_name = self.model.names[int(box.cls[0])]
                    conf = float(box.conf[0])

                    if cls_name != self.target_object:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    candidates.append((x1, y1, x2, y2, cx, cy))

            if candidates:
                if self.locked_box_center is None:
                    lcx, lcy = center_x, h // 2
                else:
                    lcx, lcy = self.locked_box_center

                best_error = float("inf")
                for (cx1, cy1, cx2, cy2, ccx, ccy) in candidates:
                    err = (ccx - lcx) ** 2 + (ccy - lcy) ** 2
                    if err < best_error:
                        best_error = err
                        target_box = (cx1, cy1, cx2, cy2, ccx)

                if target_box is not None:
                    self.locked_box_center = (target_box[4], (target_box[1] + target_box[3]) // 2)

            if target_box is None:
                self.state = "SEARCH"
                cmd.angular.z = SEARCH_TURN_SPEED
                self.locked_box_center = None
            else:
                self.state = "APPROACH"

                x1, y1, x2, y2, cx = target_box
                cy = (y1 + y2) // 2

                distance = self._estimate_distance(depth, x1, y1, x2, y2)

                error = cx - center_x
                cmd.angular.z = -error * ALIGN_KP

                if distance is not None and distance < SLOWDOWN_DISTANCE:
                    cmd.linear.x = MIN_APPROACH_SPEED
                else:
                    cmd.linear.x = APPROACH_SPEED

                if distance is not None:
                    close_now = distance <= STOP_DISTANCE
                else:
                    close_now = False

                if close_now:
                    self.close_count += 1
                else:
                    self.close_count = 0

                if self.close_count >= CLOSE_FRAMES_REQUIRED:
                    self.state = "DONE"
                    self.cmd_pub.publish(Twist())
                    self.target_object = None
                    self.state = "WAIT"

            self.cmd_pub.publish(cmd)

            self._draw_dashboard(frame, distance)
            cv2.imshow("Object Hunt", frame)

            if cv2.waitKey(30) & 0xFF == ord('q'):
                self.running = False
                break

        cv2.destroyAllWindows()

    def _draw_dashboard(self, frame, distance):
        target_str = self.target_object.upper() if self.target_object else "NONE"
        distance_str = f"{distance:.2f} m" if distance is not None else "N/A"

        lines = [
            f"TARGET   : {target_str}",
            f"STATE    : {self.state}",
            f"DISTANCE : {distance_str}",
        ]

        for i, line in enumerate(lines):
            cv2.putText(frame, line, (10, 25 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

    def stop(self):
        self.running = False


def main():
    rclpy.init()
    node = ObjectHuntNode()
    try:
        while rclpy.ok() and node.running:
            pass
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()