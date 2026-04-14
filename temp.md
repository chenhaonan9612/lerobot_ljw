# 异步+RTC

python -m lerobot.async_inference.robot_client \
 --robot.type=piper_follower \
 --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video8, width: 640, height: 480, fps: 30},wrist: {type: intelrealsense, serial_number_or_name: 418222063022, width: 640, height: 480, fps: 30}}" \
 --task="Pick a bottle of Nongfu Pure Water" \
 --server_address=111.2.199.31:2313 \
 --policy_type=pi05 \
 --pretrained_name_or_path=/home/lijiawei/VLA_PROJECTS/lerobotpiper/outputs/pi05_piper_filtered_static_no_interpolation_lora_vision/checkpoints/030000/pretrained_model \
 --policy_device=cuda \
 --actions_per_chunk=50 \
 --chunk_size_threshold=0.9 \
 --aggregate_fn_name=latest_only \
 --debug_visualize_queue_size=True \
 --teleop.gamepad_type=piper \
 --teleop.control_mode=pose \
 --teleop.use_gripper=True \
 --home_position="[0.0,0.0,0.0,0.0,0.0,0.0,0.0]" \
 --rerun=True

# RTC

python examples/rtc/rtc_rpc_client.py \
 --robot.type=piper_follower \
 --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video8, width: 640, height: 480, fps: 30},wrist: {type: intelrealsense, serial_number_or_name: 418222063022, width: 640, height: 480, fps: 30}}" \
 --task="Pick a bottle of Nongfu Pure Water" \
 --server_address=111.2.199.31:2313 \
 --policy_type=pi05 \
 --pretrained_name_or_path=/home/lijiawei/VLA_PROJECTS/lerobotpiper/outputs/pi05_piper_filtered_static_no_interpolation_lora_vision/checkpoints/030000/pretrained_model \
 --policy_device=cuda \
 --actions_per_chunk=50 \
 --rtc_enabled=true \
 --fps=20 \
 --action_queue_size_to_get_new_actions=34 \
 --duration=120

# 异步

python -m lerobot.async_inference.robot_client \
 --robot.type=piper_follower \
 --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video8, width: 640, height: 480, fps: 30},wrist: {type: intelrealsense, serial_number_or_name: 418222063022, width: 640, height: 480, fps: 30}}" \
 --task="Pick a bottle of Nongfu Pure Water" \
 --server_address=111.2.199.31:2313 \
 --policy_type=pi05 \
 --pretrained_name_or_path=/home/lijiawei/VLA_PROJECTS/lerobotpiper/outputs/pi05_piper_filtered_static_no_interpolation_lora_vision/c heckpoints/030000/pretrained_model \
 --policy_device=cuda \
 --actions_per_chunk=50 \
 --chunk_size_threshold=0.9 \
 --aggregate_fn_name=latest_only \
 --debug_visualize_queue_size=True \
 --teleop.gamepad_type=piper \
 --teleop.control_mode=pose \
 --teleop.use_gripper=True \
 --home_position="[0.0,0.0,0.0,0.0,0.0,0.0,0.0]" \
 --rerun=False

# 同步 Pick the Nongfu on the third shelf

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

python -m lerobot.async_inference.robot_client \
 --robot.type=piper_follower \
 --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video8, width: 640, height: 480, fps: 30},wrist: {type: intelrealsense, serial_number_or_name: 418222063022, width: 640, height: 480, fps: 30}}" \
 --task="Pick a bottle of Nongfu Pure Water" \
 --server_address=111.2.199.31:2313 \
 --skip_policy_setup=True \
 --policy_device=cuda \
 --actions_per_chunk=10 \
 --chunk_size_threshold=0.0 \
 --aggregate_fn_name=old_only \
 --debug_visualize_queue_size=True \
 --teleop.gamepad_type=piper \
 --teleop.control_mode=pose \
 --teleop.use_gripper=True \
 --home_position="[0.0,0.0,0.0,0.0,0.0,0.0,0.0]" \
 --rerun=True

--deadband_threshold=0.001 \
