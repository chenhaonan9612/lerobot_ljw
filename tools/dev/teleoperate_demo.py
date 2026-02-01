import os
import sys
import time
import numpy as np
from typing import List, Dict, Optional
import rclpy
from rclpy.node import Node
from rclpy.client import Client
import json
import threading
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState



ARM_JOINTNAMES = [  #Jointstate 的类型
    "right_arm_joint1",
    "right_arm_joint2",
    "right_arm_joint3",
    "right_arm_joint4",
    "right_arm_joint5",
    "right_arm_joint6",
    "right_arm_joint7",
]




class StressTestNode(Node):
    def __init__(self):
        super().__init__('stress_test_node')
        self.back = False

        self.dex = 0
        self.msg = JointState()
        self.msg.name = ARM_JOINTNAMES  # ✅ 只赋值一次

        self.right_posepublisher_ = self.create_publisher( #发布右臂位姿，用于实时控制目标位姿
            PoseStamped,
            '/right_arm/teleoperate_pose',
            100
        )

        self.left_pose_publisher_ = self.create_publisher( #发布左臂位姿，用于实时控制目标位姿
            PoseStamped,
            '/left_arm/teleoperate_pose',
            100
        )

        self.right_joint_state_publisher_ = self.create_publisher( #发布右臂目标关节角度，用于实时控制目标位姿（vla）
            PoseStamped,
            '/right_arm/teleoperate_joint_states',
            100
        )

        self.left_joint_state_publisher_ = self.create_publisher( #发布左臂目标关节角度，用于实时控制目标位姿（vla）
            PoseStamped,
            '/left_arm/teleoperate_joint_states',
            100
        )


        self.timer = self.create_timer(
            1.0 / 30.0,
            self.timer_callback
        )

        timestamp = time.strftime("%Y%m%d_%H%M%S")

        #右臂
        self.cur_right_joint_file = open(f'cur_joint_states_{timestamp}.txt', 'w') #创建对应的存储文件，该文件为当前关节状态文件 
        self.ctrl_right_joint_file = open(f'control_joint_states_{timestamp}.txt', 'w') #创建对应的存储文件，该文件为目标关节状态文件 
        self.cur_right_pose_file = open(f'cur_pose_{timestamp}.txt', 'w') #创建对应的存储文件，该文件为当前位姿文件 
        self.ctrl_right_pose_file = open(f'control_pose_{timestamp}.txt', 'w') #创建对应的存储文件，该文件为控制位姿文件

        #左臂
        self.cur_left_joint_file = open(f'cur_joint_states_{timestamp}.txt', 'w') #创建对应的存储文件，该文件为当前关节状态文件 
        self.ctrl_left_joint_file = open(f'control_joint_states_{timestamp}.txt', 'w') #创建对应的存储文件，该文件为目标关节状态文件 
        self.cur_left_pose_file = open(f'cur_pose_{timestamp}.txt', 'w') #创建对应的存储文件，该文件为当前位姿文件 
        self.ctrl_left_pose_file = open(f'control_pose_{timestamp}.txt', 'w') #创建对应的存储文件，该文件为控制位姿文件

        # ---------- 创建订阅 ----------
        self.create_subscription( #订阅读取当前关节状态 30hz
            JointState,
            '/right_arm/teleoperation/cur_joint_states',
            self.cur_joint_cb,
            10
        )

        self.create_subscription( #订阅读取目标关节状态 30hz
            JointState,
            '/right_arm/teleoperation/control_joint_states',
            self.ctrl_joint_cb,
            10
        )

        self.create_subscription( #订阅读取当前位姿 30hz
            PoseStamped,
            '/right_arm/teleoperation/cur_pose',
            self.cur_pose_cb,
            10
        )

        self.create_subscription( #订阅读取目标位姿 30hz
            PoseStamped,
            '/right_arm/teleoperation/control_pose',
            self.ctrl_pose_cb,
            10
        )

        self.create_subscription( #订阅读取当前关节状态 30hz
            JointState,
            '/left_arm/teleoperation/cur_joint_states',
            self.cur_joint_cb,
            10
        )

        self.create_subscription( #订阅读取目标关节状态 30hz
            JointState,
            '/left_arm/teleoperation/control_joint_states',
            self.ctrl_joint_cb,
            10
        )

        self.create_subscription( #订阅读取当前位姿 30hz
            PoseStamped,
            '/left_arm/teleoperation/cur_pose',
            self.cur_pose_cb,
            10
        )

        self.create_subscription( #订阅读取目标位姿 30hz
            PoseStamped,
            '/left_arm/teleoperation/control_pose',
            self.ctrl_pose_cb,
            10
        )


        self.get_logger().info('Teleoperation logger started.')
    
    # ---------- callbacks ----------

    def cur_right_joint_cb(self, msg: JointState):    #把读取的当前关节状态写入对应的存储文件
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        line = f"{t:.6f} " + " ".join(f"{p:.6f}" for p in msg.position) + "\n"
        self.cur_right_joint_file.write(line)

    def ctrl_right_joint_cb(self, msg: JointState):    #把读取的目标关节状态写入对应的存储文件
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        line = f"{t:.6f} " + " ".join(f"{p:.6f}" for p in msg.position) + "\n"
        self.ctrl_right_joint_file.write(line)

    def cur_right_pose_cb(self, msg: PoseStamped):    #把读取的当前位姿写入对应的存储文件
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.position
        q = msg.pose.orientation
        line = f"{t:.6f} {p.x:.6f} {p.y:.6f} {p.z:.6f} " \
               f"{q.x:.6f} {q.y:.6f} {q.z:.6f} {q.w:.6f}\n"
        self.cur_right_pose_file.write(line)

    def ctrl_right_pose_cb(self, msg: PoseStamped):    #把读取的目标位姿写入对应的存储文件
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.position
        q = msg.pose.orientation
        line = f"{t:.6f} {p.x:.6f} {p.y:.6f} {p.z:.6f} " \
               f"{q.x:.6f} {q.y:.6f} {q.z:.6f} {q.w:.6f}\n"
        self.ctrl_right_pose_file.write(line)

    def cur_left_joint_cb(self, msg: JointState):    #把读取的当前关节状态写入对应的存储文件
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        line = f"{t:.6f} " + " ".join(f"{p:.6f}" for p in msg.position) + "\n"
        self.cur_left_joint_file.write(line)

    def ctrl_left_joint_cb(self, msg: JointState):    #把读取的目标关节状态写入对应的存储文件
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        line = f"{t:.6f} " + " ".join(f"{p:.6f}" for p in msg.position) + "\n"
        self.ctrl_left_joint_file.write(line)

    def cur_left_pose_cb(self, msg: PoseStamped):    #把读取的当前位姿写入对应的存储文件
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.position
        q = msg.pose.orientation
        line = f"{t:.6f} {p.x:.6f} {p.y:.6f} {p.z:.6f} " \
               f"{q.x:.6f} {q.y:.6f} {q.z:.6f} {q.w:.6f}\n"
        self.cur_left_pose_file.write(line)

    def ctrl_left_pose_cb(self, msg: PoseStamped):    #把读取的目标位姿写入对应的存储文件
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.position
        q = msg.pose.orientation
        line = f"{t:.6f} {p.x:.6f} {p.y:.6f} {p.z:.6f} " \
               f"{q.x:.6f} {q.y:.6f} {q.z:.6f} {q.w:.6f}\n"
        self.ctrl_left_pose_file.write(line)

    # def timer_callback(self):
    #     msg = PoseStamped()

    #     if self.dex >= len(self.target_pose):
    #         self.dex = len(self.target_pose) - 1
    #         self.back = True

    #     if self.dex <0 and self.back:
    #         self.dex = 0
    #         self.back = False
    #     msg.header.stamp = self.get_clock().now().to_msg()
    #     msg.header.frame_id = 'base_link'

    #     p = self.target_pose[self.dex]

    #     msg.pose.position.x = p[0]
    #     msg.pose.position.y = p[1]
    #     msg.pose.position.z = p[2]

    #     msg.pose.orientation.x = p[3]
    #     msg.pose.orientation.y = p[4]
    #     msg.pose.orientation.z = p[5]
    #     msg.pose.orientation.w = p[6]

    #     if self.back:
    #         self.dex -= 1
    #     if not self.back:
    #         self.dex += 1
    #     self.publisher_.publish(msg)

    def timer_callback(self,p):   #每30Hz发送一次目标位姿消息给运控，用于实时控制。 p为数组
        msg = PoseStamped() 

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'   #目标位置的基坐标，目前设定且只支持base_link，

        msg.pose.position.x = p[0]  # x坐标 
        msg.pose.position.y = p[1]  # y坐标
        msg.pose.position.z = p[2]  # z坐标

        # 四元数
        msg.pose.orientation.x = p[3]  # x坐标
        msg.pose.orientation.y = p[4]  # y坐标
        msg.pose.orientation.z = p[5]  # z坐标
        msg.pose.orientation.w = p[6]  # w坐标

        self.right_posepublisher_.publish(msg)  #右臂发送
        

    def rpy_to_quaternion(roll, pitch, yaw): #rpy转四元数
        """
        roll, pitch, yaw: radians
        return: [x, y, z, w]
         """

        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)

        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy

        return np.array([x, y, z, w])

    #vla控制，发布实时的目标角度
    def timer_target_joint_callback(self,q):    #q为关节角度，长度为7
        """
        q: list or np.array, len = 7
        """
        assert len(q) == 7

        self.msg.header.stamp = self.get_clock().now().to_msg()
        self.msg.position = q

        # 可选（如果不用可以不填）
        # self.msg.velocity = [0.0] * 7
        # self.msg.effort   = [0.0] * 7

        self.pub.publish(self.msg)


   # ---------- 节点关闭时 ----------
    def destroy_node(self):
        self.get_logger().info('Closing log files.')
        self.cur_right_joint_file.close() #保存文件
        self.ctrl_right_joint_file.close()
        self.cur_right_pose_file.close()
        self.ctrl_right_pose_file.close()
        super().destroy_node()

if __name__ == '__main__':
    rclpy.init()
    node = StressTestNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
