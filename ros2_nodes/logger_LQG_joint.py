#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import csv, os, math, time
import numpy as np

from std_msgs.msg import Float64
from sensor_msgs.msg import JointState

class LQGLogger(Node):
    def __init__(self):
        super().__init__('logger_joint2')

        # === ملف الخرج ===
        self.out_path = os.path.expanduser('~/hybrid_kf_lstm_exp/data/live_lqg_joint2.csv')
        self.start_time = self.get_clock().now().nanoseconds * 1e-9

        # نكتب الهيدر مرة واحدة
        self._init_csv()

        # آخر القيم المستلمة
        self.state = {
            'q_true':      None,
            'q_meas':      None,
            'q_est_static':None,
            'dq_est_static':None,
            'q_est_adapt': None,
            'dq_est_adapt':None,
            'u_static':    None,
            'u_adapt':     None,
            'Q_pred':      None,
            'R_pred':      None,
            'q_ref':       0.0,
        }

        # --- Subscriptions ---

        # q_true & dq_true من النود اللي عملناه
        self.sub_q_true = self.create_subscription(
            Float64, '/q_true/joint2', self.cb_q_true, 20)

        # القياس noisy من joint_states_noisy (نأخذ joint2 فقط)
        self.sub_meas = self.create_subscription(
            JointState, '/joint_states_noisy', self.cb_meas, 20)

        # KF ثابت
        self.sub_kf_static = self.create_subscription(
            JointState, '/kf_static/joint2', self.cb_kf_static, 20)

        # KF متكيف
        self.sub_kf_adapt = self.create_subscription(
            JointState, '/kf_estimates/joint2', self.cb_kf_adapt, 20)

        # أوامر التحكم (نفس التوبيك، لكن بنحطه مرة كـ static ومرة كـ adapt حسب التجربة)
        self.sub_u = self.create_subscription(
            Float64, '/joint2_effort_controller/command', self.cb_u, 20)

        # Q,R من LSTM
        self.sub_Q = self.create_subscription(
            Float64, '/qr_estimates/joint2/Q', self.cb_Q, 20)
        self.sub_R = self.create_subscription(
            Float64, '/qr_estimates/joint2/R', self.cb_R, 20)

        # تايمر يكتب سطر كل 10ms تقريباً
        self.timer = self.create_timer(0.01, self.timer_cb)

        self.get_logger().info(f"📡 Logger started. Writing to {self.out_path}")

    # ---------- Callbacks ----------

    def cb_q_true(self, msg: Float64):
        self.state['q_true'] = msg.data

    def cb_meas(self, msg: JointState):
        if 'joint2' not in msg.name:
            return
        idx = msg.name.index('joint2')
        self.state['q_meas'] = msg.position[idx]

    def cb_kf_static(self, msg: JointState):
        self.state['q_est_static']  = msg.position[0]
        self.state['dq_est_static'] = msg.velocity[0]

    def cb_kf_adapt(self, msg: JointState):
        self.state['q_est_adapt']  = msg.position[0]
        self.state['dq_est_adapt'] = msg.velocity[0]

    def cb_u(self, msg: Float64):
        # حسب التجربة: إذا انت مشغّل static → اعتبره u_static
        # وإذا مشغّل adaptive → اعتبره u_adapt
        # هنا بنحط نفس القيمة في الاثنين، وانت بالتحليل بتختار التجربة.
        self.state['u_static'] = msg.data
        self.state['u_adapt']  = msg.data

    def cb_Q(self, msg: Float64):
        self.state['Q_pred'] = msg.data

    def cb_R(self, msg: Float64):
        self.state['R_pred'] = msg.data

    # ---------- CSV helpers ----------

    def _init_csv(self):
        # نكتب الهيدر إذا الملف مش موجود أو حجمه صفر
        need_header = (not os.path.exists(self.out_path)) or os.path.getsize(self.out_path) == 0
        if need_header:
            with open(self.out_path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow([
                    't',
                    'q_true',
                    'q_meas',
                    'q_est_static',
                    'dq_est_static',
                    'q_est_adapt',
                    'dq_est_adapt',
                    'u_static',
                    'u_adapt',
                    'Q_pred',
                    'R_pred',
                    'NEES_static',
                    'NIS_static',
                    'NEES_adapt',
                    'NIS_adapt',
                    'q_ref',
                ])

    def timer_cb(self):
        # لازم على الأقل q_true و q_meas و q_est_adapt و Q,R يكونوا موجودين عشان الحساب
        s = self.state
        needed = ['q_true', 'q_meas', 'q_est_adapt', 'Q_pred', 'R_pred']
        if any(s[k] is None for k in needed):
            return

        t_now = self.get_clock().now().nanoseconds * 1e-9
        t_rel = t_now - self.start_time

        q_true = s['q_true']
        q_meas = s['q_meas']

        q_est_static  = s['q_est_static']  if s['q_est_static']  is not None else math.nan
        dq_est_static = s['dq_est_static'] if s['dq_est_static'] is not None else math.nan
        q_est_adapt   = s['q_est_adapt']
        dq_est_adapt  = s['dq_est_adapt']  if s['dq_est_adapt']  is not None else math.nan
        u_static      = s['u_static']      if s['u_static']      is not None else math.nan
        u_adapt       = s['u_adapt']       if s['u_adapt']       is not None else math.nan
        Q_pred        = s['Q_pred']
        R_pred        = s['R_pred']
        q_ref         = s['q_ref']

        # حساب NIS/NEES تقريبي (1D)
        NIS_adapt  = (q_meas - q_est_adapt)**2 / max(R_pred, 1e-9)
        NEES_adapt = (q_true - q_est_adapt)**2 / max(Q_pred, 1e-9)

        if not math.isnan(q_est_static):
            # نفترض Q,R ثابتين (مثلاً نفس المتوسط)
            Qs = Q_pred
            Rs = R_pred
            NIS_static  = (q_meas - q_est_static)**2 / max(Rs, 1e-9)
            NEES_static = (q_true - q_est_static)**2 / max(Qs, 1e-9)
        else:
            NIS_static  = math.nan
            NEES_static = math.nan

        row = [
            f"{t_rel:.6f}",
            q_true,
            q_meas,
            q_est_static,
            dq_est_static,
            q_est_adapt,
            dq_est_adapt,
            u_static,
            u_adapt,
            Q_pred,
            R_pred,
            NEES_static,
            NIS_static,
            NEES_adapt,
            NIS_adapt,
            q_ref,
        ]

        with open(self.out_path, 'a', newline='') as f:
            w = csv.writer(f)
            w.writerow(row)

def main():
    rclpy.init()
    node = LQGLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

