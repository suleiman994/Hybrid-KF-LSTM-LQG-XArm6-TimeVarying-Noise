#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

import numpy as np
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

class AdaptiveKfJoint2Node(Node):
    def __init__(self):
        super().__init__('adaptive_kf_joint2')

        # -------- سكيل للـ Q و R (إنت عدلهم إذا بدك) --------
        self.scale_Q = 3.0
        self.scale_R = 0.5
        # ------------------------------------------------------

        self.x = np.zeros((2,1), dtype=float)
        self.P = np.eye(2, dtype=float) * 0.1

        self.last_time = None

        self.sigma_Q = 1e-3
        self.sigma_R = 1e-3

        self.sub_meas = self.create_subscription(
            JointState, '/joint_states_noisy', self.cb_meas, 20)

        self.sub_Q = self.create_subscription(
            Float64, '/qr_estimates/joint2/Q', self.cb_Q, 10)
        self.sub_R = self.create_subscription(
            Float64, '/qr_estimates/joint2/R', self.cb_R, 10)

        self.pub_est = self.create_publisher(
            JointState, '/kf_estimates/joint2', 10)

        self.get_logger().info('Adaptive KF node for joint2 started.')

    def get_joint2(self, msg: JointState):
        try:
            idx = msg.name.index('joint2')
        except ValueError:
            self.get_logger().warn_once('joint2 not found in JointState.name!')
            return None
        return msg.position[idx]

    def cb_Q(self, msg: Float64):
        self.sigma_Q = max(float(msg.data), 1e-8)

    def cb_R(self, msg: Float64):
        self.sigma_R = max(float(msg.data), 1e-8)

    def cb_meas(self, msg: JointState):
        q_meas = self.get_joint2(msg)
        if q_meas is None:
            return
        q_meas = float(q_meas)

        t_now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last_time is None:
            dt = 0.01
        else:
            dt = max(t_now - self.last_time, 1e-4)
        self.last_time = t_now

        A = np.array([[1.0, dt],
                      [0.0, 1.0]], dtype=float)

        H = np.array([[1.0, 0.0]], dtype=float)

        # --------- سكيل Q و R ---------
        Qk = np.diag([self.scale_Q * self.sigma_Q,
                      self.scale_Q * self.sigma_Q])

        Rk = np.array([[self.scale_R * self.sigma_R]], dtype=float)
        # --------------------------------

        # ----- Predict -----
        self.x = A @ self.x
        self.P = A @ self.P @ A.T + Qk

        # ----- Update -----
        z = np.array([[q_meas]])
        y = z - H @ self.x
        S = H @ self.P @ H.T + Rk
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (np.eye(2) - K @ H) @ self.P

        est_msg = JointState()
        est_msg.header = msg.header
        est_msg.name = ['joint2']
        est_msg.position = [float(self.x[0,0])]
        est_msg.velocity = [float(self.x[1,0])]
        self.pub_est.publish(est_msg)


def main(args=None):
    rclpy.init(args=args)
    node = AdaptiveKfJoint2Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

