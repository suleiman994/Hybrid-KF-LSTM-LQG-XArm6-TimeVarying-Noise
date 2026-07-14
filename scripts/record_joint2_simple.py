#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import csv, os, time, argparse

class Joint2Recorder(Node):
    def __init__(self, out_path, hz):
        super().__init__('joint2_simple_recorder')
        self.out_path = out_path
        self.dt = 1.0 / hz
        self.last_t = 0.0
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        self.file = open(out_path, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['time', 'q', 'qd'])
        self.sub = self.create_subscription(JointState, '/joint_states', self.cb, 10)
        self.get_logger().info(f"Recording joint2 to {out_path}")

    def cb(self, msg):
        now = time.time()
        if now - self.last_t < self.dt:
            return
        self.last_t = now
        try:
            idx = msg.name.index('joint2')
        except ValueError:
            return
        q = msg.position[idx]
        qd = msg.velocity[idx] if len(msg.velocity) > idx else 0.0
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.writer.writerow([f"{t:.6f}", f"{q:.8f}", f"{qd:.8f}"])
        self.file.flush()

    def destroy_node(self):
        self.file.close()
        super().destroy_node()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', '-o', required=True, help='Output CSV file')
    parser.add_argument('--hz', '-z', type=float, default=200.0, help='Sampling rate')
    args = parser.parse_args()

    rclpy.init()
    node = Joint2Recorder(args.out, args.hz)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Stopped recording (Ctrl+C).")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

