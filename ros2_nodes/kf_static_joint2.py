#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import JointState

class KFStaticJoint2(Node):
    def __init__(self):
        super().__init__("kf_static_joint2")

        self.last_time = None

        # مصفوفات الحالة (راح نحدث A حسب dt)
        self.A = np.eye(2)
        self.H = np.array([[1.0, 0.0]], dtype=float)

        self.x = np.zeros((2,1), dtype=float)
        self.P = np.eye(2) * 0.01

        # ثابت Q,R (نفسها اللي في اللوجر)
        self.Q = np.eye(2) * 0.1
        self.R = np.array([[0.1]], dtype=float)

        self.sub_meas = self.create_subscription(
            JointState,
            "/joint_states_noisy",
            self.cb_meas,
            50
        )

        self.pub_est = self.create_publisher(
            JointState,
            "/kf_static/joint2",
            50
        )

        self.get_logger().info("STATIC KF for joint2 STARTED ✓")

    def cb_meas(self, msg: JointState):
        if "joint2" not in msg.name:
            return

        i = msg.name.index("joint2")
        z = np.array([[float(msg.position[i])]])

        # احسب dt مثل adaptive
        t_now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last_time is None:
            dt = 0.01
        else:
            dt = max(t_now - self.last_time, 1e-4)
        self.last_time = t_now

        self.A = np.array([[1.0, dt],
                           [0.0, 1.0]], dtype=float)

        # ----- predict -----
        x_p = self.A @ self.x
        P_p = self.A @ self.P @ self.A.T + self.Q

        # ----- update -----
        y = z - self.H @ x_p
        S = self.H @ P_p @ self.H.T + self.R
        K = P_p @ self.H.T @ np.linalg.inv(S)

        self.x = x_p + K @ y
        self.P = (np.eye(2) - K @ self.H) @ P_p

        out = JointState()
        out.name = ["joint2"]
        out.position = [float(self.x[0,0])]
        out.velocity = [float(self.x[1,0])]
        self.pub_est.publish(out)

def main():
    rclpy.init()
    node = KFStaticJoint2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()

