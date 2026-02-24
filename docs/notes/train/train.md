# 总结

目前可以训练vision_encoder的方案：
deepspeed ZERO-2+lora(可以训练vision_encoder)

目前不能训练vision_encoder的方案：
ddp(不能训练vision_encoder)
ddp+lora(会OOM)
deepspeed ZERO-2+nolora(会OOM)

不支持的方案:
fsdp不支持pi0，pi05

# DDP训练

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 \
accelerate launch \
 $(which lerobot-train) \
 --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --policy.type=pi05 \
 --output_dir=./outputs/pi05_piper_filtered_static_no_interpolation \
 --job_name=pi05_piper_pick_water_filtered_static_no_interpolation \
 --resume=false \
 --policy.repo_id=lerobot/pi05_base \
 --policy.train_expert_only=false \
 --policy.freeze_vision_encoder=true \
 --policy.pretrained_path=lerobot/pi05_base \
 --policy.compile_model=false \
 --policy.use_lora=true \
 --wandb.enable=true \
 --wandb.project=lerobot \
 --steps=25000 \
 --policy.device=cuda \
 --batch_size=2 \
 --save_freq=5000 \
 --use_pretrained_processor=false

accelerate_ddp_config.yaml

# deepspeed ZERO-2训练

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 \
accelerate launch \
 $(which lerobot-train) \
 --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --policy.type=pi05 \
 --output_dir=./outputs/pi05_piper_filtered_static_no_interpolation \
 --job_name=pi05_piper_pick_water_filtered_static_no_interpolation \
 --resume=false \
 --policy.repo_id=lerobot/pi05_base \
 --policy.train_expert_only=false \
 --policy.freeze_vision_encoder=true \
 --policy.pretrained_path=lerobot/pi05_base \
 --policy.compile_model=false \
 --policy.gradient_checkpointing=true \
 --policy.use_lora=true \
 --wandb.enable=true \
 --wandb.project=lerobot \
 --steps=30000 \
 --policy.device=cuda \
 --batch_size=8 \
 --save_freq=1 \
 --use_pretrained_processor=false
