# ros2 运行在当前项目中，在部署环境时需要执行的命令

cd ros2/
source /opt/ros/jazzy/setup.bash
colcon build --packages-select robot_msg
source install/setup.bash

# gamepad 录制 MiracleRobot 数据

python examples/gamepad_to_miracle/record.py --arm right_arm --control-mode pose --repo-id test/miracle_test --data-dir ./data/ --num-episodes 1

# 训练 pi05

CUDA_VISIBLE_DEVICES=0,1,2,3 \
accelerate launch \
 --multi_gpu \
 --num_processes=4 \
 $(which lerobot-train) \
 --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \
 --policy.type=pi05 \
 --output_dir=./outputs/pi05_training_pick_bottle \
 --job_name=pi05_training_pick_bottle \
 --policy.repo_id=lerobot/pi05_base \
 --policy.train_expert_only=true \
 --policy.freeze_vision_encoder=true \
 --policy.pretrained_path=lerobot/pi05_base \
 --policy.compile_model=false \
 --policy.gradient_checkpointing=true \
 --wandb.enable=true \
 --policy.dtype=bfloat16 \
 --steps=20000 \
 --policy.device=cuda \
 --batch_size=8 \
 --save_freq=4000

python src/lerobot/scripts/compute_norm_stats_without_image.py.py\
 --policy.type=pi05 \
 --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \
 --policy.repo_id=lerobot/pi05_base \
 --policy.pretrained_path=lerobot/pi05_base \
 --policy.gradient_checkpointing=true \
 --policy.dtype=bfloat16 \
 --policy.device=cuda \
 --batch_size=32
