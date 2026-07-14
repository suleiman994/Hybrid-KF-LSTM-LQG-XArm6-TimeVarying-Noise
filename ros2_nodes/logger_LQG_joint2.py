#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import csv, os, math
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState

class LQGLogger(Node):
    def __init__(self):
        super().__init__('logger_joint2')

        self.out_path = os.path.expanduser(
            '~/hybrid_kf_lstm_exp/data/live_lqg_joint2.csv'
        )
        self.start_time = self.get_clock().now().nanoseconds * 1e-9

        self.Q_static = 0.1
        self.R_static = 0.1

        self.state = {
            'q_true': None,
            'q_meas': None,
            'q_est_static': None,
            'dq_est_static': None,
            'q_est_adapt': None,
            'dq_est_adapt': None,
            'u': None,
            'Q_pred': None,
            'R_pred': None,
            'q_ref': 0.0,
        }

        self._init_csv()

        self.create_subscription(Float64, '/q_true/joint2', self.cb_q_true, 20)
        self.create_subscription(JointState, '/joint_states_noisy', self.cb_meas, 20)
        self.create_subscription(JointState, '/kf_static/joint2', self.cb_kf_static, 20)
        self.create_subscription(JointState, '/kf_estimates/joint2', self.cb_kf_adapt, 20)
        self.create_subscription(Float64, '/joint2_effort_controller/command', self.cb_u, 20)
        self.create_subscription(Float64, '/qr_estimates/joint2/Q', self.cb_Q, 20)
        self.create_subscription(Float64, '/qr_estimates/joint2/R', self.cb_R, 20)
        self.create_subscription(Float64, '/q_ref/joint2', self.cb_q_ref, 10)

        self.create_timer(0.01, self.timer_cb)

        self.get_logger().info(f"Logger started → {self.out_path}")

    def _init_csv(self):
        new = (not os.path.exists(self.out_path)) or os.path.getsize(self.out_path) == 0
        if new:
            with open(self.out_path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow([
                    't','q_true','q_meas',
                    'q_est_static','dq_est_static',
                    'q_est_adapt','dq_est_adapt',
                    'u',
                    'Q_pred','R_pred',
                    'Q_static','R_static',
                    'NEES_static','NIS_static',
                    'NEES_adapt','NIS_adapt',
                    'q_ref'
                ])

    def cb_q_true(self,msg): self.state['q_true']=float(msg.data)
    def cb_q_ref(self,msg):  self.state['q_ref']=float(msg.data)

    def cb_meas(self,msg):
        if 'joint2' in msg.name:
            i = msg.name.index('joint2')
            self.state['q_meas']=float(msg.position[i])

    def cb_kf_static(self,msg):
        self.state['q_est_static']=float(msg.position[0])
        self.state['dq_est_static']=float(msg.velocity[0])

    def cb_kf_adapt(self,msg):
        self.state['q_est_adapt']=float(msg.position[0])
        self.state['dq_est_adapt']=float(msg.velocity[0])

    def cb_u(self,msg): self.state['u']=float(msg.data)
    def cb_Q(self,msg): self.state['Q_pred']=float(msg.data)
    def cb_R(self,msg): self.state['R_pred']=float(msg.data)

    def timer_cb(self):
        s=self.state
        req=['q_true','q_meas','q_est_adapt','Q_pred','R_pred']
        if any(s[k] is None for k in req): return

        t_rel=(self.get_clock().now().nanoseconds*1e-9)-self.start_time

        # Adaptive NIS/NEES
        NIS_a = (s['q_meas']-s['q_est_adapt'])**2 / max(s['R_pred'],1e-9)
        NEES_a= (s['q_true']-s['q_est_adapt'])**2 / max(s['Q_pred'],1e-9)

        # Static NIS/NEES
        if s['q_est_static'] is not None:
            NIS_s = (s['q_meas']-s['q_est_static'])**2 / self.R_static
            NEES_s= (s['q_true']-s['q_est_static'])**2 / self.Q_static
        else:
            NIS_s=math.nan; NEES_s=math.nan

        row=[
            f"{t_rel:.6f}",
            s['q_true'],s['q_meas'],
            s['q_est_static'],s['dq_est_static'],
            s['q_est_adapt'],s['dq_est_adapt'],
            s['u'],
            s['Q_pred'],s['R_pred'],
            self.Q_static,self.R_static,
            NEES_s,NIS_s,
            NEES_a,NIS_a,
            s['q_ref']
        ]

        with open(self.out_path,'a',newline='') as f:
            csv.writer(f).writerow(row)

def main():
    rclpy.init()
    node=LQGLogger()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__=='__main__':
    main()

