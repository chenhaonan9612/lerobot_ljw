# ros2 运行在当前项目中，在部署环境时需要执行的命令

source /opt/ros/jazzy/setup.bash #在机器人上执行
source /opt/ros/humble/setup.bash
source /opt/tq/robot_msg/install/setup.bash
source /opt/tq/ros2.env

下面两行只需要在ros2_sercice时才需要
#colcon build --packages-select robot_msg #在有更新的时候 build
#source ros2/install/setup.bash

# MiracleRobot 网络

ip 地址： 192.168.22.125
网络： miracle_test

# ros2 网络配置

export ROS_DOMAIN_ID=188
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

# gamepad 录制 MiracleRobot 数据

python examples/gamepad_to_miracle/record.py --arm right_arm --control-mode pose --repo-id test/miracle_test --data-dir ./data/ --use-cameras --num-episodes 1

# 训练

见 train.md

# 计算经过 DataProcessPipeline 后的数据的 norm_stats

python tools/dataset/compute_norm_stats.py \
 --cfg.repo-id tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --cfg.root /home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --cfg.action-horizon 50 \
 --cfg.action-start-dim 7 \
 --cfg.state-end-dim 7 \
 --cfg.use-relative-action
--cfg.output-dir /home/lijiawei/VLA_PROJECTS/lerobotpiper/norm_states/pi05/tianqirobotic/Pick_Water_V1_Labled_filtered_static

# policy server

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 python -m lerobot.async_inference.policy_server \
 --host=0.0.0.0 \
 --port=8013 \
 --fps=30

# robot client

python -m lerobot.async_inference.robot_client \
 --robot.type=piper_follower_plugin \
 --robot.cameras="{ wrist: {type: opencv, index_or_path: /dev/video8, width: 640, height: 480, fps: 30},front: {type: intelrealsense, serial_number_or_name: 418222063022, width: 640, height: 480, fps: 30}}" \
 --task="Pick the IcePeak on the third shelf" \
 --server_address=111.2.199.31:2313 \
 --skip_policy_setup=True \
 --policy_type=pi05 \
 --pretrained_name_or_path=/home/lijiawei/VLA_PROJECTS/lerobotpiper/outputs/pi05_piper_v3.0_10tasks_lora_vision/checkpoints/025000/pretrained_model \
 --policy_device=cuda \
 --actions_per_chunk=50 \
 --chunk_size_threshold=0.0 \
 --aggregate_fn_name=old_only \
 --debug_visualize_queue_size=False \
 --teleop.type=piper_gamepad \
 --teleop.control_mode=pose \
 --teleop.use_gripper=True \
 --home_position="[0.0,0.0,0.0,0.0,0.0,0.0,0.0]" \
 --rerun=False \
 --fps=30
