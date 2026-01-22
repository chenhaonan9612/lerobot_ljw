import pyrealsense2 as rs
import numpy as np
from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig
config = RealSenseCameraConfig(serial_number_or_name="323622273001")
camera = RealSenseCamera(config)

# camera.connect(warmup=True)

# a=camera.read()
# print(a.shape)
# 创建 pipeline
pipeline = rs.pipeline()
config = rs.config()

# 启用设备
config.enable_device('323622273001')
config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)

# 启动
print('Starting pipeline...')
profile = pipeline.start(config)
print('Pipeline started')

import time
time.sleep(2)  # 等待相机预热

# 尝试读取帧
print('Waiting for frames...')
for i in range(5):
    ret, frames = pipeline.try_wait_for_frames(timeout_ms=5000)
    print(f'Attempt {i+1}: ret={ret}')
    if ret:
        color_frame = frames.get_color_frame()
        if color_frame:
            data = np.asanyarray(color_frame.get_data())
            print(f'  Frame shape: {data.shape}')
            break
    time.sleep(0.5)

pipeline.stop()
print('Done')