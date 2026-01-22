#!/usr/bin/env python
"""
RealSense 相机实时显示脚本

使用方法:
    python test_realsense_display.py
    python test_realsense_display.py --serial 323622273001
    python test_realsense_display.py --width 1280 --height 720 --fps 30
    python test_realsense_display.py --show-depth  # 同时显示深度图
"""

import argparse
import time

import cv2
import numpy as np
import pyrealsense2 as rs


def list_realsense_devices():
    """列出所有连接的 RealSense 设备"""
    ctx = rs.context()
    devices = ctx.query_devices()
    print(f"找到 {len(devices)} 个 RealSense 设备:")
    for i, dev in enumerate(devices):
        serial = dev.get_info(rs.camera_info.serial_number)
        name = dev.get_info(rs.camera_info.name)
        print(f"  [{i}] {name} (序列号: {serial})")
    return devices


def get_supported_modes(serial_number: str):
    """获取设备支持的分辨率和帧率"""
    ctx = rs.context()
    devices = ctx.query_devices()

    for dev in devices:
        if dev.get_info(rs.camera_info.serial_number) == serial_number:
            print(f"\n设备 {serial_number} 支持的 Color 流配置:")
            sensors = dev.query_sensors()
            for sensor in sensors:
                profiles = sensor.get_stream_profiles()
                color_profiles = [p for p in profiles if p.stream_type() == rs.stream.color]

                # 去重并排序
                modes = set()
                for p in color_profiles:
                    vp = p.as_video_stream_profile()
                    modes.add((vp.width(), vp.height(), vp.fps()))

                for w, h, fps in sorted(modes, reverse=True)[:10]:
                    print(f"  {w}x{h} @ {fps}fps")
            return


def reset_device(serial_number: str):
    """重置设备"""
    ctx = rs.context()
    devices = ctx.query_devices()

    for dev in devices:
        if dev.get_info(rs.camera_info.serial_number) == serial_number:
            print(f"正在重置设备 {serial_number}...")
            dev.hardware_reset()
            print("等待设备重新连接...")
            time.sleep(5)
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="RealSense 相机实时显示")
    parser.add_argument("--serial", type=str, default=None, help="相机序列号 (默认使用第一个设备)")
    parser.add_argument("--width", type=int, default=640, help="图像宽度 (默认 640)")
    parser.add_argument("--height", type=int, default=480, help="图像高度 (默认 480)")
    parser.add_argument("--fps", type=int, default=30, help="帧率 (默认 30)")
    parser.add_argument("--show-depth", action="store_true", help="同时显示深度图")
    parser.add_argument("--list", action="store_true", help="列出所有设备并退出")
    parser.add_argument("--modes", action="store_true", help="显示设备支持的模式")
    parser.add_argument("--reset", action="store_true", help="重置设备后再连接")
    args = parser.parse_args()

    # 列出设备
    devices = list_realsense_devices()

    if args.list:
        return

    if len(devices) == 0:
        print("错误: 未找到 RealSense 设备")
        return

    # 确定使用的序列号
    if args.serial:
        serial_number = args.serial
    else:
        serial_number = devices[0].get_info(rs.camera_info.serial_number)
        print(f"\n使用默认设备: {serial_number}")

    # 显示支持的模式
    if args.modes:
        get_supported_modes(serial_number)
        return

    # 重置设备
    if args.reset:
        reset_device(serial_number)

    # 创建 pipeline
    pipeline = rs.pipeline()
    config = rs.config()

    # 配置设备
    config.enable_device(serial_number)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)

    if args.show_depth:
        config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)

    print(f"\n正在启动相机 (分辨率: {args.width}x{args.height}, 帧率: {args.fps}fps)...")

    try:
        profile = pipeline.start(config)
        print("相机启动成功!")

        # 获取设备信息
        device = profile.get_device()
        device_name = device.get_info(rs.camera_info.name)
        print(f"设备名称: {device_name}")

        # 如果显示深度图，创建对齐对象
        align = None
        if args.show_depth:
            align = rs.align(rs.stream.color)

        # 预热
        print("预热中...")
        time.sleep(2)

        print("\n按 'q' 退出, 's' 保存截图, 'r' 重置设备")

        frame_count = 0
        start_time = time.time()

        while True:
            # 等待帧
            ret, frames = pipeline.try_wait_for_frames(timeout_ms=5000)

            if not ret:
                print("警告: 获取帧超时，尝试重置设备...")
                pipeline.stop()
                reset_device(serial_number)
                profile = pipeline.start(config)
                time.sleep(2)
                continue

            # 对齐帧 (如果需要深度图)
            if align:
                frames = align.process(frames)

            # 获取彩色帧
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())

            # 计算 FPS
            frame_count += 1
            elapsed = time.time() - start_time
            if elapsed > 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                start_time = time.time()
            else:
                fps = 0

            # 在图像上显示 FPS
            cv2.putText(color_image, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 显示彩色图像
            cv2.imshow("RealSense Color", color_image)

            # 显示深度图 (如果启用)
            if args.show_depth:
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    depth_image = np.asanyarray(depth_frame.get_data())
                    # 将深度图转换为彩色图以便可视化
                    depth_colormap = cv2.applyColorMap(
                        cv2.convertScaleAbs(depth_image, alpha=0.03),
                        cv2.COLORMAP_JET
                    )
                    cv2.imshow("RealSense Depth", depth_colormap)

            # 处理按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("退出...")
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"realsense_capture_{timestamp}.png"
                cv2.imwrite(filename, color_image)
                print(f"截图已保存: {filename}")
            elif key == ord('r'):
                print("重置设备...")
                pipeline.stop()
                reset_device(serial_number)
                profile = pipeline.start(config)
                time.sleep(2)
                print("设备已重置")

    except RuntimeError as e:
        print(f"错误: {e}")
        print("\n可能的解决方案:")
        print("1. 检查相机是否正确连接")
        print("2. 尝试使用 --reset 参数重置设备")
        print("3. 使用 --modes 参数查看支持的分辨率")
        print("4. 尝试不同的分辨率: --width 1280 --height 720")

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("相机已关闭")


if __name__ == "__main__":
    main()
