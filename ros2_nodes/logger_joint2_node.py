#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
import csv
import os
import time

class Joint2Logger(Node):
    def __init__(self):
        super().__init__('joint2_logger')

        self.q_true = None
        self.q_meas = None
        self.q_est = None
        self.R = None
        self.Q = None

        # ملف التخزين
        self.path = os.path.expanduser("~/hybrid_kf_lstm_exp/data/live_log_joint2.csv")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.f = open(self.path, "w", newline="")
        self.w = csv.writer(self.f)

        self.w.writerow([
            "t",
            "q_true",
            "q_meas",
            "q_est",
            "Q_pred",
            "R_pred"
        ])

        # Subscribers
        self.create_subscription(JointState, '/joint_states', self.cb_true, 10)
        self.create_subscription(JointState, '/joint_states_noisy', self.cb_meas, 10)
        self.create_subscription(JointState, '/kf_estimates/joint2', self.cb_est, 10)
        self.create_subscription(Float64, '/qr_estimates/joint2/Q', self.cb_Q, 10)
        self.create_subscription(Float64, '/qr_estimates/joint2/R', self.cb_R, 10)

        self.timer = self.create_timer(0.01, self.log)

        self.get_logger().info("Logger started -> writing live_log_joint2.csv")

        self.t0 = time.time()

    def get_joint2(self, msg):
        if 'joint2' not in msg.name:
            return None
        idx = msg.name.index('joint2')
        return msg.position[idx]

    def cb_true(self, msg):
        self.q_true = self.get_joint2(msg)

    def cb_meas(self, msg):
        self.q_meas = self.get_joint2(msg)

    def cb_est(self, msg):
        if len(msg.position) > 0:
            self.q_est = msg.position[0]

    def cb_Q(self, msg):
        self.Q = float(msg.data)

    def cb_R(self, msg):
        self.R = float(msg.data)

    def log(self):
        if None in [self.q_true, self.q_meas, self.q_est, self.Q, self.R]:
            return

        t = time.time() - self.t0

        self.w.writerow([
            t,
            self.q_true,
            self.q_meas,
            self.q_est,
            self.Q,
            self.R
        ])

def main(args=None):
    rclpy.init(args=args)
    node = Joint2Logger()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

