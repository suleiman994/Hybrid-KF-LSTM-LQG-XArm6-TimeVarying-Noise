#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState


class LQGStaticJoint2(Node):
    def __init__(self):
        super().__init__('lqg_static_joint2')

        # ===== Load LQR Gain K =====
        self.K = np.load("/home/user/hybrid_kf_lstm_exp/ros2_nodes/K_joint2.npy")
        self.K = np.array(self.K, dtype=float).reshape(1,2)

        # ===== Reference inputs =====
        self.q_ref  = 0.0
        self.dq_ref = 0.0

        # ===== Subscribe to STATIC KF estimate =====
        self.sub_est = self.create_subscription(
            JointState,
            '/kf_static/joint2',
            self.cb_kf,
            50
        )

        # ===== Subscribe to reference =====
        self.sub_q_ref = self.create_subscription(
            Float64,
            '/q_ref/joint2',
            self.cb_q_ref,
            20
        )

        self.sub_dq_ref = self.create_subscription(
            Float64,
            '/dq_ref/joint2',
            self.cb_dq_ref,
            20
        )

        # ===== Publisher: control command =====
        self.pub_u = self.create_publisher(
            Float64,
            '/joint2_effort_controller/command',
            50
        )

        self.get_logger().info("STATIC LQG Joint2 (tracking mode) STARTED ✓")

    # -----------------------------------------
    # Reference callbacks
    # -----------------------------------------
    def cb_q_ref(self, msg):
        self.q_ref = float(msg.data)

    def cb_dq_ref(self, msg):
        self.dq_ref = float(msg.data)

    # -----------------------------------------
    # KF Callback → Compute control
    # -----------------------------------------
    def cb_kf(self, msg):
        try:
            q_est  = float(msg.position[0])
            dq_est = float(msg.velocity[0])
        except:
            return

        # ---- Tracking Error ----
        e_q  = q_est  - self.q_ref
        e_dq = dq_est - self.dq_ref

        x_err = np.array([[e_q],
                          [e_dq]], dtype=float)

        # ---- LQG Control ----
        u = - self.K @ x_err
        u = float(u)

        # ---- Clamp the command ----
        u = np.clip(u, -3.0, +3.0)

        # ---- Publish control ----
        msg_u = Float64()
        msg_u.data = float(u)
        self.pub_u.publish(msg_u)


def main():
    rclpy.init()
    node = LQGStaticJoint2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

