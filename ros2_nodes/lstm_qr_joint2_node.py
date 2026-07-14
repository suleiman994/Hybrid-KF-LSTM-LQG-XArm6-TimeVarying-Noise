#!/usr/bin/env python3
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

# ============ نفس موديل LSTM كما في التدريب ============
class LSTM_QR(nn.Module):
    def __init__(self, in_dim=4, hid=128, layers=2, out_dim=2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hid, layers, batch_first=True)
        self.fc   = nn.Sequential(
            nn.Linear(hid, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim)
        )

    def forward(self, x):
        o, _ = self.lstm(x)
        o = o[:, -1, :]
        return self.fc(o)

class LstmQrJoint2Node(Node):
    def __init__(self):
        super().__init__('lstm_qr_joint2')

        # مسار الموديل المدرب
        ckpt_path = os.path.expanduser(
            '~/hybrid_kf_lstm_exp/models/lstm_joint2_qr_plus_innov.pt'
        )
        ckpt = torch.load(ckpt_path, map_location='cpu')

        self.model = LSTM_QR()
        self.model.load_state_dict(ckpt['state_dict'])
        self.model.eval()

        self.x_mean = ckpt['x_mean']
        self.x_std  = ckpt['x_std'] + 1e-8

        # window = 50 كما في التدريب
        self.window = 50
        self.buffer = deque(maxlen=self.window)

        # آخر قياسات من /joint_states و /joint_states_noisy
        self.last_truth = None   # q_true(joint2)
        self.last_meas  = None   # q_meas(joint2)

        # Subscriptions
        self.sub_truth = self.create_subscription(
            JointState, '/joint_states', self.cb_truth, 20)
        self.sub_meas = self.create_subscription(
            JointState, '/joint_states_noisy', self.cb_meas, 20)

        # Publishers
        self.pub_Q = self.create_publisher(Float64, '/qr_estimates/joint2/Q', 10)
        self.pub_R = self.create_publisher(Float64, '/qr_estimates/joint2/R', 10)

        self.get_logger().info('LSTM Q/R node for joint2 started.')

    def get_joint2(self, msg: JointState):
        # نجيب index تاع joint2
        try:
            idx = msg.name.index('joint2')
        except ValueError:
            # لو الاسم غير، اطبعه مرة وخلاص
            self.get_logger().warn_once('joint2 not found in JointState.name!')
            return None
        return msg.position[idx]

    def cb_truth(self, msg: JointState):
        q = self.get_joint2(msg)
        if q is not None:
            self.last_truth = q

    def cb_meas(self, msg: JointState):
        q = self.get_joint2(msg)
        if q is None:
            return
        self.last_meas = q

        # لازم يكون عندنا truth عشان نعمل innovation
        if self.last_truth is None:
            return

        q_true = float(self.last_truth)
        q_meas = float(self.last_meas)

        # تقريب بسيط لـ q_noisy_Q لأنه أونلاين ما عنا قناة منفصلة:
        # نحطه ≈ q_true (هاي مقبولة كبداية)
        q_noisy_Q = q_true

        innov = q_meas - q_true

        feat = np.array([q_true, q_noisy_Q, q_meas, innov], dtype=np.float32)
        self.buffer.append(feat)

        if len(self.buffer) < self.window:
            return  # لسه ما كملنا 50 نقطة

        X = np.stack(self.buffer, axis=0).reshape(1, self.window, 4)
        Xn = (X - self.x_mean) / self.x_std

        with torch.no_grad():
            inp = torch.tensor(Xn, dtype=torch.float32)
            pred = self.model(inp).numpy().squeeze()  # shape (2,)

        sigma_Q = float(pred[0])
        sigma_R = float(pred[1])

        # نضمن إنها مش صفر/سالب
        sigma_Q = max(sigma_Q, 1e-6)
        sigma_R = max(sigma_R, 1e-6)

        msg_Q = Float64()
        msg_Q.data = sigma_Q
        msg_R = Float64()
        msg_R.data = sigma_R

        self.pub_Q.publish(msg_Q)
        self.pub_R.publish(msg_R)

def main(args=None):
    rclpy.init(args=args)
    node = LstmQrJoint2Node()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

