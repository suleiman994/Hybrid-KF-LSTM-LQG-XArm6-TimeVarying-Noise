#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

class QTrueJoint2(Node):
    def __init__(self):
        super().__init__('q_true_joint2')

        # Sub from Gazebo
        self.sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.cb_js,
            20
        )

        # Pubs for logger
        self.pub_q = self.create_publisher(Float64, '/q_true/joint2', 20)
        self.pub_dq = self.create_publisher(Float64, '/dq_true/joint2', 20)

        self.get_logger().info("Ground Truth Node for joint2 started.")

    def cb_js(self, msg):
        # Find index of joint2
        if 'joint2' not in msg.name:
            return

        idx = msg.name.index('joint2')
        q = msg.position[idx]
        dq = msg.velocity[idx]

        # Publish q_true
        out_q = Float64()
        out_q.data = q
        self.pub_q.publish(out_q)

        # Publish dq_true
        out_dq = Float64()
        out_dq.data = dq
        self.pub_dq.publish(out_dq)

def main():
    rclpy.init()
    node = QTrueJoint2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

