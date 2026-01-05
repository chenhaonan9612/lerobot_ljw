# 训练 pi05

python src/lerobot/scripts/lerobot_train.py\
 --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \
 --policy.type=pi05 \
 --output_dir=./outputs/pi05_training_pick_bottle \
 --job_name=pi05_training_pick_bottle \
 --policy.repo_id=lerobot/pi05_base \
 --policy.pretrained_path=lerobot/pi05_base \
 --policy.compile_model=true \
 --policy.gradient_checkpointing=true \
 --wandb.enable=true \
 --policy.dtype=bfloat16 \
 --steps=20000 \
 --policy.device=cuda \
 --batch_size=32 \
 --save_freq=4000

python src/lerobot/scripts/compute_norm_stats.py\
 --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \
 --policy.type=pi05 \
 --policy.repo_id=lerobot/pi05_base \
 --policy.pretrained_path=lerobot/pi05_base \
 --policy.compile_model=true \
 --policy.gradient_checkpointing=true \
 --policy.dtype=bfloat16 \
 --policy.device=cuda \
 --batch_size=32
