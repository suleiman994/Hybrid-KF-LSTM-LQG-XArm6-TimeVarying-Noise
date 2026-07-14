#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import JointState

class TimeVaryingNoiseNode(Node):
    def __init__(self):
        super().__init__('tv_noise_joint2')

        self.sub = self.create_subscription(
            JointState, '/joint_states', self.cb, 20)

        self.pub = self.create_publisher(
            JointState, '/joint_states_noisy', 10)

        # === 20 مستوى نويز قوية (لإثبات الفرق بين static و adaptive KF) ===
        self.Q_levels = np.array([
            0.0001, 0.0002, 0.0005,
            0.002, 0.005, 0.01,
            0.02, 0.05, 0.005, 0.0008,
            0.02, 0.03, 0.001, 0.0005,
            0.04, 0.05, 0.002, 0.0002,
            0.03, 0.01
        ])

        self.R_levels = np.array([
            0.001, 0.005, 0.02,
            0.03, 0.01, 0.05,
            0.02, 0.07, 0.008, 0.002,
            0.06, 0.08, 0.015, 0.003,
            0.09, 0.1, 0.005, 0.004,
            0.02, 0.03
        ])

        # طول كل مرحلة نويز
        self.segment_len = 200
        self.counter = 0

        self.get_logger().info(" Time-Varying Noise Injector started.")

    def cb(self, msg: JointState):
        # نتأكد إن joint2 موجود
        if 'joint2' not in msg.name:
            return

        idx = msg.name.index('joint2')
        q  = msg.position[idx]
        qd = msg.velocity[idx]

        # --- determine current segment ---
        seg_id = min(int(self.counter / self.segment_len),
                     len(self.Q_levels) - 1)

        sigma_Q = self.Q_levels[seg_id]
        sigma_R = self.R_levels[seg_id]

        self.counter += 1

        # --- inject noise ---
        q_noisy  = q  + np.random.normal(0, sigma_Q)
        qd_noisy = qd + np.random.normal(0, sigma_R)

        # publish noisy state
        out = JointState()
        out.header = msg.header
        out.name = ['joint2']
        out.position = [float(q_noisy)]
        out.velocity = [float(qd_noisy)]

        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = TimeVaryingNoiseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

