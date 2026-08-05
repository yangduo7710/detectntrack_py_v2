import os
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional


class DetectModel:
    """
    YOLOv26n 目标检测模型封装类
    """
    
    def __init__(self, weights_path: str, conf_threshold: float = 0.5, iou_threshold: float = 0.45,
                 imgsz: Optional[int] = None, device=None, classes: Optional[List[int]] = None,
                 max_det: Optional[int] = None, verbose: bool = False):
        """
        初始化检测模型
        
        Args:
            weights_path: YOLO模型权重文件路径 (.pt)
            conf_threshold: 置信度阈值
            iou_threshold: IoU阈值
            imgsz: YOLO推理输入尺寸
            device: YOLO推理设备
            classes: YOLO类别过滤
            max_det: 单帧最大检测数量
            verbose: 是否输出推理日志
        """
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"检测模型权重文件不存在: {weights_path}")
        
        self.weights_path = weights_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device
        self.classes = classes
        self.max_det = max_det
        self.verbose = verbose
        
        try:
            from ultralytics import YOLO
            self.model = YOLO(weights_path)
        except ImportError:
            raise ImportError("需要安装 ultralytics 库: pip install ultralytics")
    
    def infer(
        self,
        frame: np.ndarray,
        conf_threshold: Optional[float] = None,
    ) -> List[Dict]:
        """
        对输入图像帧进行目标检测推理
        
        Args:
            frame: 输入图像帧 (BGR格式)
            conf_threshold: 本次推理使用的置信度阈值；为空时使用模型默认配置
            
        Returns:
            检测结果列表，每个元素包含:
            - 'bbox': [x1, y1, x2, y2] 检测框坐标
            - 'conf': 置信度
            - 'cls': 类别索引
            - 'name': 类别名称
        """
        infer_kwargs = {
            'conf': self.conf_threshold if conf_threshold is None else float(conf_threshold),
            'iou': self.iou_threshold,
            'verbose': self.verbose
        }
        if self.imgsz is not None:
            infer_kwargs['imgsz'] = self.imgsz
        if self.device is not None:
            infer_kwargs['device'] = self.device
        if self.classes is not None:
            infer_kwargs['classes'] = self.classes
        if self.max_det is not None:
            infer_kwargs['max_det'] = self.max_det

        results = self.model(frame, **infer_kwargs)
        
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                cls = int(box.cls[0].item())
                name = result.names[cls]
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'conf': conf,
                    'cls': cls,
                    'name': name
                })
        
        return detections


class TrackModel:
    """
    NanoTrack 目标跟踪模型封装类
    """
    
    def __init__(self, weights_path: str, config_path: Optional[str] = None, repo_path: Optional[str] = None):
        """
        初始化跟踪模型
        
        Args:
            weights_path: NanoTrack模型权重文件路径 (.pth)
            config_path: NanoTrack配置文件路径 (.yaml)
            repo_path: NanoTrack源码根目录
        """
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"跟踪模型权重文件不存在: {weights_path}")
        if config_path is not None and not os.path.exists(config_path):
            raise FileNotFoundError(f"跟踪模型配置文件不存在: {config_path}")
        if repo_path is not None and not os.path.isdir(repo_path):
            raise FileNotFoundError(f"NanoTrack源码目录不存在: {repo_path}")
        
        self.weights_path = weights_path
        self.config_path = config_path
        self.repo_path = repo_path
        self.tracker = None
        self.tracker_api = None
        self._initialize_tracker()
    
    def _initialize_tracker(self):
        """
        初始化NanoTrack跟踪器
        """
        try:
            import torch
            import sys

            if self.repo_path is not None and self.repo_path not in sys.path:
                sys.path.insert(0, self.repo_path)

            if self.config_path is not None:
                from nanotrack.core.config import cfg
                from nanotrack.models.model_builder import ModelBuilder
                from nanotrack.tracker.tracker_builder import build_tracker
                from nanotrack.utils.model_load import load_pretrain

                cfg.merge_from_file(self.config_path)
                cfg.CUDA = torch.cuda.is_available() and cfg.CUDA
                self.device = torch.device('cuda' if cfg.CUDA else 'cpu')

                model = ModelBuilder()
                model = load_pretrain(model, self.weights_path)
                model.eval().to(self.device)
                self.tracker = build_tracker(model)
                self.tracker_api = 'official'
            else:
                try:
                    from nanotrack import NanoTrack
                except ImportError:
                    from nanotrack.nanotrack import NanoTrack
                
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                self.tracker = NanoTrack(weight_path=self.weights_path, device=self.device)
                self.tracker.init()
                self.tracker_api = 'wrapper'
            
        except ImportError as e:
            raise ImportError(f"需要安装 nanotrack 相关依赖: {e}")
    
    def init(self, frame: np.ndarray, bbox: List[float]):
        """
        初始化跟踪目标
        
        Args:
            frame: 初始帧 (BGR格式)
            bbox: 初始检测框 [x1, y1, x2, y2]
        """
        if self.tracker is None:
            self._initialize_tracker()
        
        if self.tracker_api == 'official':
            x1, y1, x2, y2 = bbox
            self.tracker.init(frame, [x1, y1, x2 - x1, y2 - y1])
        else:
            self.tracker.init_track(frame, bbox)
    
    def infer(self, frame: np.ndarray) -> Optional[Dict]:
        """
        对输入图像帧进行目标跟踪推理
        
        Args:
            frame: 输入图像帧 (BGR格式)
            
        Returns:
            跟踪结果字典，包含:
            - 'bbox': [x1, y1, x2, y2] 跟踪框坐标
            - 'conf': 置信度
            - 'success': 是否跟踪成功
            或 None 如果跟踪失败
        """
        if self.tracker is None:
            raise RuntimeError("跟踪器未初始化，请先调用 init() 方法")
        
        try:
            if self.tracker_api == 'official':
                outputs = self.tracker.track(frame)
                bbox_xywh = outputs.get('bbox')
                conf = outputs.get('best_score', 1.0)
                if bbox_xywh is None:
                    return None

                x, y, w, h = bbox_xywh
                bbox = [x, y, x + w, y + h]
            else:
                bbox, conf = self.tracker.track(frame)
            
            if bbox is None:
                return None
            
            return {
                'bbox': bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox),
                'conf': float(conf),
                'success': True
            }
        
        except Exception as e:
            return None


class DetectAndTrackPipeline:
    """
    检测-跟踪联合管线
    """
    
    def __init__(self, detect_weights: str, track_weights: str, 
                 conf_threshold: float = 0.5, iou_threshold: float = 0.45):
        """
        初始化检测-跟踪管线
        
        Args:
            detect_weights: YOLO模型权重文件路径
            track_weights: NanoTrack模型权重文件路径
            conf_threshold: 检测置信度阈值
            iou_threshold: 检测IoU阈值
        """
        self.detect_model = DetectModel(detect_weights, conf_threshold, iou_threshold)
        self.track_model = TrackModel(track_weights)
        self.track_initialized = False
        self.current_track_bbox = None
    
    def process_frame(self, frame: np.ndarray, force_detect: bool = False) -> Dict:
        """
        处理单帧图像
        
        Args:
            frame: 输入图像帧 (BGR格式)
            force_detect: 是否强制重新检测（用于目标丢失时重新检测）
            
        Returns:
            处理结果字典，包含:
            - 'detections': 检测结果列表
            - 'track_result': 跟踪结果（如果已初始化）
        """
        result = {
            'detections': [],
            'track_result': None
        }
        
        if force_detect or not self.track_initialized:
            detections = self.detect_model.infer(frame)
            result['detections'] = detections
            
            if detections:
                self.current_track_bbox = detections[0]['bbox']
                self.track_model.init(frame, self.current_track_bbox)
                self.track_initialized = True
                
                result['track_result'] = {
                    'bbox': self.current_track_bbox,
                    'conf': detections[0]['conf'],
                    'success': True
                }
        
        else:
            track_result = self.track_model.infer(frame)
            result['track_result'] = track_result
            
            if track_result is None or not track_result['success']:
                self.track_initialized = False
        
        return result
    
    def reset(self):
        """
        重置跟踪状态
        """
        self.track_initialized = False
        self.current_track_bbox = None
