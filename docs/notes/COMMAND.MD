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

# 训练 pi05

CUDA_VISIBLE_DEVICES=4,5,6,7 \
accelerate launch \
 --multi_gpu \
 --num_processes=8 \
 $(which lerobot-train) \
 --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \
 --policy.type=pi05 \
 --output_dir=./outputs/pi05_piper \
 --resume=true \
 --checkpoint_path=/home/lijiawei/VLA_PROJECTS/lerobotpiper/outputs/pi05_piper/checkpoints/last \
 --config_path=/home/lijiawei/VLA_PROJECTS/lerobotpiper/outputs/pi05_piper/checkpoints/last/pretrained_model/train_config.json \
 --job_name=pi05_piper_pick_water \
 --policy.repo_id=lerobot/pi05_base \
 --policy.train_expert_only=true \
 --policy.freeze_vision_encoder=true \
 --policy.pretrained_path=lerobot/pi05_base \
 --policy.compile_model=false \
 --policy.gradient_checkpointing=true \
 --wandb.enable=true \
 --wandb.project=lerobot \
 --policy.dtype=bfloat16 \
 --steps=25000 \
 --policy.device=cuda \
 --batch_size=8 \
 --save_freq=4000 \
 --use_pretrained_processor=false

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 \
accelerate launch \
 --num_processes=7 \
 $(which lerobot-train) \
 --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --policy.type=pi0 \
 --output_dir=./outputs/pi05_piper_filtered_static_no_interpolation \
 --job_name=pi05_piper_pick_water_filtered_static_no_interpolation \
 --resume=false \
 --policy.repo_id=lerobot/pi0_base \
 --policy.train_expert_only=false \
 --policy.freeze_vision_encoder=false \
 --policy.pretrained_path=lerobot/pi0_base \
 --policy.compile_model=false \
 --policy.gradient_checkpointing=true \
 --policy.use_lora=true \
 --wandb.enable=true \
 --wandb.project=lerobot \
 --steps=20000 \
 --policy.device=cuda \
 --batch_size=6 \
 --save_freq=3000 \
 --use_pretrained_processor=false

# 计算经过 DataProcessPipeline 后的数据的 norm_stats

python src/lerobot/scripts/compute_norm_stats_v3.py \
 --cfg.repo-id tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --cfg.root /home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --cfg.action-horizon 50 \
 --cfg.action-start-dim 7 \
 --cfg.state-end-dim 7 \
 --cfg.use-relative-action
--cfg.output-dir /home/lijiawei/VLA_PROJECTS/lerobotpiper/norm_states/pi05/tianqirobotic/Pick_Water_V1_Labled_filtered_static

# policy server

CUDA_VISIBLE_DEVICES=7 python -m lerobot.async_inference.policy_server \
 --host=0.0.0.0 \
 --port=8013 \
 --fps=30

# robot client

wrist: {type: intelrealsense, serial_number_or_name: 418222063022, width: 640, height: 480, fps: 30}}

python -m lerobot.async_inference.robot_client \
 --robot.type=piper_follower \
 --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video9, width: 640, height: 480, fps: 30},wrist: {type: opencv, index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}" \
 --task="Pick a bottle of CocaCola." \
 --server_address=111.2.199.31:2313 \
 --policy_type=pi05 \
 --pretrained_name_or_path=/home/lijiawei/VLA_PROJECTS/lerobotpiper/outputs/pi05_piper_dimen/checkpoints/025000/pretrained_model \
 --policy_device=cuda \
 --actions_per_chunk=50 \
 --chunk_size_threshold=0.0 \
 --aggregate_fn_name=old_only \
 --debug_visualize_queue_size=True \
 --deadband_threshold=0.002
