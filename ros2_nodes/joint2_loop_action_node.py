#!/usr/bin/env python3
import rclpy, time
from rclpy.node import Node
from rclpy.action import ActionClient
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

class Joint2Loop(Node):
    def __init__(self):
        super().__init__('joint2_loop_action')

        # IMPORTANT: اسم الكنترولر الصحيح عندك
        controller_ns = '/xarm6_traj_controller/follow_joint_trajectory'

        self.cli = ActionClient(self, FollowJointTrajectory, controller_ns)

        self.joint_names = [
            'joint1','joint2','joint3','joint4','joint5','joint6'
        ]

        # Range للجوينت (محترم وآمن)
        self.q_min =  0.0      # rad
        self.q_max =  -2.0      # rad
        self.period = 10.0     # seconds per half-cycle (ذهاب أو إياب)

        self.get_logger().info('Waiting for trajectory controller...')
        self.cli.wait_for_server()
        self.get_logger().info('Controller connected.')

        # كل period نبدّل الاتجاه ونرسل Trajectory جديدة
        self.direction = 1
        self.timer = self.create_timer(self.period, self.send_traj)

        # أرسل أول مسار فورًا
        self.send_traj()

    def send_traj(self):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = self.joint_names

        points = []
        steps = 100   # 100 نقطة → smooth trajectory

        for k in range(steps):
            ratio = (k + 1) / steps

            # direction: +1 = min→max ، -1 = max→min
            if self.direction > 0:
                q2 = self.q_min + ratio * (self.q_max - self.q_min)
            else:
                q2 = self.q_max + ratio * (self.q_min - self.q_max)

            pt = JointTrajectoryPoint()
            pt.positions = [0.0, q2, 0.0, 0.0, 0.0, 0.0]

            t = ratio * self.period
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t % 1) * 1e9)

            points.append(pt)

        goal.trajectory.points = points

        self.cli.send_goal_async(goal)
        self.direction *= -1   # اعكس الاتجاه

def main():
    rclpy.init()
    node = Joint2Loop()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

