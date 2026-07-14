#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState


class LQGJoint2(Node):
    def __init__(self):
        super().__init__('lqg_joint2')

        # Load LQR K (shape 1x2)
        self.K = np.load("/home/user/hybrid_kf_lstm_exp/ros2_nodes/K_joint2.npy")
        self.K = np.array(self.K).reshape(1, 2)

        # Reference inputs
        self.q_ref_raw = 0.0
        self.dq_ref_raw = 0.0

        # KF adaptive state
        self.sub_est = self.create_subscription(
            JointState,
            '/kf_estimates/joint2',
            self.cb_est,
            50
        )

        # Reference
        self.sub_q_ref = self.create_subscription(
            Float64,
            '/q_ref/joint2',
            self.cb_q_ref,
            50
        )

        self.sub_dq_ref = self.create_subscription(
            Float64,
            '/dq_ref/joint2',
            self.cb_dq_ref,
            50
        )

        # Output corrected reference
        self.pub_q_corr = self.create_publisher(
            Float64,
            '/q_ref_corrected/joint2',
            50
        )

        self.get_logger().info("Adaptive LQG (reference correction mode) STARTED ✓")

    def cb_q_ref(self, msg):
        self.q_ref_raw = float(msg.data)

    def cb_dq_ref(self, msg):
        self.dq_ref_raw = float(msg.data)

    def cb_est(self, msg: JointState):
        q_est = float(msg.position[0])
        dq_est = float(msg.velocity[0])

        # Error relative to raw reference
        e_q = q_est - self.q_ref_raw
        e_dq = dq_est - self.dq_ref_raw

        x_err = np.array([[e_q], [e_dq]])

        # Compute correction Δq = -K*x_err
        delta = - self.K @ x_err
        delta = float(delta)

        # Saturate correction
        delta = float(np.clip(delta, -0.3, 0.3))

        # Corrected reference
        q_corr = self.q_ref_raw + delta

        msg_out = Float64()
        msg_out.data = q_corr
        self.pub_q_corr.publish(msg_out)


def main(args=None):
    rclpy.init(args=args)
    node = LQGJoint2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

