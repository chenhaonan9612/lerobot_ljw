录制完数据后

# 1、过滤静止帧,并将observation.state中的关节角提取到action中

1、执行
python tools/dataset/filter_static_with_state_action.py \
 --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle \
 --output-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filter_static \
 --repo-id tianqirobotic/Pick_Water_Miracle_filter_static \
 --threshold 1e-5

# 2、标注数据

2、提取完后，可以在提取之后的数据集上用数据标注工具标注数据，标注完成后，导出新的数据集

# 3、转换数据集

3、执行
python tools/dataset/convert_dataset_with_processors.py \
 --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filter_static_v1 \
 --output-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filter_static_v1_dimen_hand_state \
 --repo-id tianqirobotic/Pick_Water_Miracle_filter_static_v1_dimen_hand_state \
 --config /home/ljw/projects/lerobotpiper/tools/dataset/configs/multi_step_example.py

# 4、转换数据集版本到v2.1

执行
python tools/dataset/convert_dataset_v30_to_v21.py \
 --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filter_static_v1_dimen_hand_state \
 --output-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filter_static_v1_dimen_hand_state_v21

# TODO

需要验证在lerobot框架中训练的模型是否能使用，已经在服务器上训练好了piper的pi0模型

# 待优化的点

1、数据采集时，需要每次将采集完的瓶子放回去
2、需要采集把瓶子放到桌面上的数据
3、需要插值，将训练的动作数据，幅度变大一点，已经写好的Processor ActionInterpolationProcessorStep,在第三步执行
