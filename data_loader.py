import cv2
import os
from typing import Iterator, Tuple
import numpy as np


STREAM_SOURCE_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")


def is_stream_source(video_path: str) -> bool:
    return isinstance(video_path, str) and video_path.lower().startswith(STREAM_SOURCE_PREFIXES)


class VideoFileStreamer:
    """
    视频文件流式读取器，支持迭代式读取视频帧
    """
    
    def __init__(self, video_path: str):
        """
        初始化视频文件流式读取器
        
        Args:
            video_path: 视频文件的绝对路径
        """
        if not is_stream_source(video_path) and not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        # 读取视频属性
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.duration = self.frame_count / self.fps if self.fps > 0 else 0
        
        # 获取视频尺寸
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 重置到第一帧
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    def get_video_info(self) -> dict:
        """
        获取视频信息
        
        Returns:
            包含视频信息的字典
        """
        return {
            'video_path': self.video_path,
            'duration': self.duration,
            'fps': self.fps,
            'frame_count': self.frame_count,
            'width': self.width,
            'height': self.height
        }
    
    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        """
        迭代器接口，顺次读取视频帧
        
        Yields:
            (frame_index, frame): 帧索引和帧图像的元组
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_index = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            yield frame_index, frame
            frame_index += 1
    
    def get_frame_by_index(self, frame_index: int) -> np.ndarray:
        """
        根据帧索引获取指定帧
        
        Args:
            frame_index: 帧索引
            
        Returns:
            帧图像
        """
        if frame_index < 0 or frame_index >= self.frame_count:
            raise IndexError(f"帧索引超出范围: {frame_index} (总帧数: {self.frame_count})")
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = self.cap.read()
        
        if not ret:
            raise RuntimeError(f"无法读取第 {frame_index} 帧")
        
        return frame
    
    def get_frame_by_time(self, time_seconds: float) -> np.ndarray:
        """
        根据时间戳获取指定帧
        
        Args:
            time_seconds: 时间戳（秒）
            
        Returns:
            帧图像
        """
        if time_seconds < 0 or time_seconds >= self.duration:
            raise IndexError(f"时间戳超出范围: {time_seconds}秒 (总时长: {self.duration}秒)")
        
        frame_index = int(time_seconds * self.fps)
        return self.get_frame_by_index(frame_index)
    
    def release(self):
        """
        释放视频资源
        """
        if self.cap.isOpened():
            self.cap.release()
    
    def __del__(self):
        """
        析构函数，自动释放资源
        """
        self.release()
    
    def __enter__(self):
        """
        上下文管理器入口
        """
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        上下文管理器退出
        """
        self.release()
        return False


if __name__ == "__main__":
    # 示例用法
    video_path = "sample_data/jiangxi_netcapture_20260615.mp4"
    
    # 使用上下文管理器
    with VideoFileStreamer(video_path) as streamer:
        # 获取视频信息
        info = streamer.get_video_info()
        print("视频信息:")
        print(f"  文件路径: {info['video_path']}")
        print(f"  时长: {info['duration']:.2f} 秒")
        print(f"  帧率: {info['fps']:.2f} FPS")
        print(f"  总帧数: {info['frame_count']}")
        print(f"  分辨率: {info['width']}x{info['height']}")
        print()
        
        # 使用迭代器读取前5帧
        print("读取前5帧:")
        for i, (frame_idx, frame) in enumerate(streamer):
            if i >= 5:
                break
            print(f"  帧 {frame_idx}: 尺寸 {frame.shape}")
        
        print()
        
        # 根据索引获取特定帧
        print("获取第100帧:")
        frame_100 = streamer.get_frame_by_index(100)
        print(f"  第100帧尺寸: {frame_100.shape}")
        
        print()
        
        # 根据时间获取帧
        print("获取第5秒的帧:")
        frame_at_5s = streamer.get_frame_by_time(5.0)
        print(f"  第5秒帧尺寸: {frame_at_5s.shape}")
