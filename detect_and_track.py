import cv2
import numpy as np
from typing import Any, List, Tuple, Dict, Optional, Sequence
from collections import deque

from data_loader import VideoFileStreamer


def xywh_to_xyxy(bbox_xywh: Sequence[Any]) -> list:
    if bbox_xywh is None or len(bbox_xywh) != 4:
        raise ValueError("bbox must contain four numbers: x y w h")

    x, y, w, h = [float(value) for value in bbox_xywh]
    if w <= 0 or h <= 0:
        raise ValueError("bbox width and height must be positive")
    return [x, y, x + w, y + h]


def _shape_hw(frame_shape: Sequence[int]) -> Tuple[int, int]:
    if len(frame_shape) < 2:
        raise ValueError("frame shape must contain height and width")
    return int(frame_shape[0]), int(frame_shape[1])


def _bbox_metrics(frame_shape: Sequence[int], bbox: Sequence[Any]) -> Optional[Dict[str, float]]:
    if bbox is None or len(bbox) != 4:
        return None

    h, w = _shape_hw(frame_shape)
    x1, y1, x2, y2 = [float(value) for value in bbox]
    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 0 or box_h <= 0:
        return None

    clipped_x1 = max(0.0, min(float(w), x1))
    clipped_y1 = max(0.0, min(float(h), y1))
    clipped_x2 = max(0.0, min(float(w), x2))
    clipped_y2 = max(0.0, min(float(h), y2))
    visible_w = max(0.0, clipped_x2 - clipped_x1)
    visible_h = max(0.0, clipped_y2 - clipped_y1)

    area = box_w * box_h
    visible_ratio = (visible_w * visible_h) / area if area > 0 else 0.0
    aspect_ratio = max(box_w / box_h, box_h / box_w)

    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "width": box_w,
        "height": box_h,
        "area": area,
        "visible_ratio": visible_ratio,
        "aspect_ratio": aspect_ratio,
        "frame_width": float(w),
        "frame_height": float(h),
    }


def _bbox_iou(bbox1: Sequence[Any], bbox2: Sequence[Any]) -> float:
    if bbox1 is None or bbox2 is None or len(bbox1) != 4 or len(bbox2) != 4:
        return 0.0

    ax1, ay1, ax2, ay2 = [float(value) for value in bbox1]
    bx1, by1, bx2, by2 = [float(value) for value in bbox2]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area2 = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area1 + area2 - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


class DetectNTracker:
    """
    目标检测与跟踪功能类
    结合检测模型和跟踪模型实现持续的目标跟踪
    """
    
    def __init__(self, detector, tracker, track_params: Optional[Dict] = None):
        """
        初始化检测与跟踪功能
        Args:
            detector: DetectModel对象，用于目标检测
            tracker: TrackModel对象，用于目标跟踪
        """
        self.detector = detector
        self.tracker = tracker
        self.track_params = track_params or {}
        
        # 状态控制：'detect'、'track' 或 'lost_recovery'
        self.status = 'detect'
        
        # 当前跟踪目标信息
        self.current_target_id = None
        self.current_target_bbox = None
        
        # 历史跟踪信息
        self.track_history = deque(maxlen=int(self.track_params.get('track_history_size', 10)))  # 保留最近10帧的跟踪结果
        
        # 卡尔曼滤波器用于轨迹预测
        self.kalman_filter = None
        self.kalman_history = deque(maxlen=int(self.track_params.get('kalman_history_size', 3)))  # 保留前3帧的位置用于卡尔曼滤波
        self.track_score_threshold = float(self.track_params.get('track_score_threshold', 0.8))
        self.template_weight = float(self.track_params.get('template_weight', 0.4))
        self.scale_weight = float(self.track_params.get('scale_weight', 0.3))
        self.kalman_weight = float(self.track_params.get('kalman_weight', 0.3))
        self.kalman_score_threshold = float(
            self.track_params.get('kalman_score_threshold', 0.0)
        )
        self.redect_range = int(self.track_params.get('redect_range', 320))
        self.lost_count = 0
        self.max_lost_count = int(self.track_params.get('max_lost_count', 3))
        self.max_local_redetect_frames = max(
            1,
            int(self.track_params.get('max_local_redetect_frames', 5)),
        )
        self.local_recovery_count = 0
        self.local_recovery_bbox = None
        self.redetect_scale_weight = float(self.track_params.get('redetect_scale_weight', 0.5))
        self.redetect_kalman_weight = float(self.track_params.get('redetect_kalman_weight', 0.5))
        self.redetect_min_consistency_score = float(
            self.track_params.get('redetect_min_consistency_score', 0.5)
        )
        self.redetect_min_center_score = float(
            self.track_params.get('redetect_min_center_score', 0.5)
        )
        self.local_detect_conf_threshold = float(
            self.track_params.get('local_detect_conf_threshold', 0.05)
        )
        # 接受重检的最低检测分（防 D≈0.16 背景假阳）；搜索仍可用更低 conf_threshold
        self.recovery_accept_conf = float(
            self.track_params.get('recovery_accept_conf', 0.25)
        )
        # 高检测分：错锚点时仍放行（图中 D≈0.8 真机被 low_center_score 误杀）
        self.recovery_high_conf = float(
            self.track_params.get('recovery_high_conf', 0.45)
        )
        self.last_re_detect_candidates = []
        self.tracker_conf_threshold = float(self.track_params.get('tracker_conf_threshold', 0.35))
        self.min_scale_similarity = float(self.track_params.get('min_scale_similarity', 0.45))
        self.min_center_score = float(self.track_params.get('min_center_score', 0.25))
        self.last_track_judge = None

        # track 态 YOLO 周期验证/纠偏（对抗 T 假高导致的软漂移锁背景）
        self.verify_enabled = bool(self.track_params.get('verify_enabled', True))
        self.verify_interval = max(1, int(self.track_params.get('verify_interval', 15)))
        self.verify_small_interval = max(
            1, int(self.track_params.get('verify_small_interval', 10))
        )
        self.verify_small_max_side = float(
            self.track_params.get('verify_small_max_side', 24.0)
        )
        self.verify_miss_frames = max(1, int(self.track_params.get('verify_miss_frames', 5)))
        self.verify_conf_threshold = float(
            self.track_params.get('verify_conf_threshold', 0.25)
        )
        self.verify_search_range = int(
            self.track_params.get('verify_search_range', self.redect_range)
        )
        self.verify_min_center_score = float(
            self.track_params.get('verify_min_center_score', 0.35)
        )
        # 命中只表示「附近有检测」；仅当与 track 框明显偏离才纠偏重 init
        self.verify_correct_on_hit = bool(
            self.track_params.get('verify_correct_on_hit', True)
        )
        self.verify_correct_iou = float(
            self.track_params.get('verify_correct_iou', 0.3)
        )
        # 纠偏最低检测分（默认=主验证阈）；loose 命中永不纠偏
        self.verify_correct_min_conf = float(
            self.track_params.get(
                'verify_correct_min_conf',
                float(self.track_params.get('verify_conf_threshold', 0.25)),
            )
        )
        # 纠偏要求与 track 有最小重叠，避免 IoU=0 仍重 init
        self.verify_correct_min_iou = float(
            self.track_params.get('verify_correct_min_iou', 0.02)
        )
        # 清 miss 的最低 IoU：弱重叠/零重叠不算「验住」，避免锁背景时反复清零
        self.verify_clear_min_iou = float(
            self.track_params.get(
                'verify_clear_min_iou',
                max(
                    0.05,
                    float(self.track_params.get('verify_correct_min_iou', 0.02)),
                ),
            )
        )
        # 主阈值未命中时，用更低 conf 再探一次，减少小目标 YOLO 漏检误踢
        self.verify_loose_conf_threshold = float(
            self.track_params.get(
                'verify_loose_conf_threshold',
                min(0.1, float(self.track_params.get('verify_conf_threshold', 0.25))),
            )
        )
        # miss 连击后加快 verify / 扩大搜索（灰区）
        self.verify_fast_interval = max(
            1, int(self.track_params.get('verify_fast_interval', 10))
        )
        self.verify_fast_small_interval = max(
            1, int(self.track_params.get('verify_fast_small_interval', 8))
        )
        self.verify_search_range_max = int(
            self.track_params.get('verify_search_range_max', 960)
        )
        # lost_recovery ROI 膨胀
        self.recovery_search_range_max = int(
            self.track_params.get('recovery_search_range_max', 1280)
        )
        self.recovery_range_step = max(
            0, int(self.track_params.get('recovery_range_step', 160))
        )
        self.frames_since_verify = 0
        self.verify_miss_count = 0
        self.last_track_verify = None
        self.last_recovery_search_range = None
        self.last_recovery_center_gate = None
        
        # 初始化卡尔曼滤波器
        self._init_kalman_filter()
    
    def _init_kalman_filter(self):
        """
        初始化卡尔曼滤波器
        """
        self.kalman_filter = cv2.KalmanFilter(4, 2)
        self.kalman_filter.measurementMatrix = np.array([[1, 0, 0, 0],
                                                          [0, 1, 0, 0]], np.float32)
        self.kalman_filter.transitionMatrix = np.array([[1, 0, 1, 0],
                                                         [0, 1, 0, 1],
                                                         [0, 0, 1, 0],
                                                         [0, 0, 0, 1]], np.float32)
        self.kalman_filter.processNoiseCov = np.array([[1, 0, 0, 0],
                                                        [0, 1, 0, 0],
                                                        [0, 0, 1, 0],
                                                        [0, 0, 0, 1]], np.float32) * 0.01
    
    def _update_kalman(self, bbox: List[float]):
        """
        更新卡尔曼滤波器
        Args:
            bbox: 检测框 [x1, y1, x2, y2]
        """
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        
        if len(self.kalman_history) == 0:
            self.kalman_filter.statePre = np.array([[cx], [cy], [0], [0]], np.float32)
            self.kalman_filter.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        else:
            measurement = np.array([[np.float32(cx)], [np.float32(cy)]])
            self.kalman_filter.correct(measurement)
        
        prediction = self.kalman_filter.predict()
        self.kalman_history.append({
            'cx': cx,
            'cy': cy,
            'pred_cx': float(prediction[0, 0]),
            'pred_cy': float(prediction[1, 0])
        })
    
    def _predict_kalman(self) -> Tuple[float, float]:
        """
        读取上一次可靠更新后缓存的下一帧预测位置
        Returns:
            预测的中心坐标 (cx, cy)
        """
        if len(self.kalman_history) == 0:
            return 0, 0

        prediction = self.kalman_history[-1]
        return float(prediction['pred_cx']), float(prediction['pred_cy'])
    
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        识别推理一帧影像，返回当前影像上所有识别目标的检测结果
        Args:
            frame: 输入图像帧
        Returns:
            检测结果列表，每个元素包含:
            - 'bbox': [x1, y1, x2, y2] 检测框坐标
            - 'conf': 置信度
            - 'cls': 类别索引
            - 'name': 类别名称
            - 'id': 排序ID（从左到右、从上到下）
        """
        detections = self.detector.infer(frame)
        
        # 按从左到右、从上到下排序
        detections = self._sort_detections_by_position(detections)
        
        # 添加排序ID
        for idx, det in enumerate(detections):
            det['id'] = idx
        
        self.status = 'detect'
        return detections
    
    def _sort_detections_by_position(self, detections: List[Dict]) -> List[Dict]:
        """
        按从左到右、从上到下排序检测框
        Args:
            detections: 检测结果列表
        Returns:
            排序后的检测结果列表
        """
        if not detections:
            return []
        
        # 计算每个检测框的中心点
        def get_center(item):
            bbox = item['bbox']
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            return (cy, cx)  # 先按y坐标，再按x坐标排序
        
        return sorted(detections, key=get_center)
    
    def track_target(self, frame: np.ndarray, target_id: Optional[int] = None,
                     target_bbox: Optional[List[float]] = None) -> Dict:
        """
        基于ID号或识别目标的像素坐标，选择当前帧中的某个目标，并进入跟踪模式
        Args:
            frame: 输入图像帧
            target_id: 目标ID（从detect函数返回的排序ID）
            target_bbox: 目标像素坐标 [x1, y1, x2, y2]
        Returns:
            跟踪结果字典:
            - 'bbox': 跟踪框坐标
            - 'conf': 置信度
            - 'success': 是否跟踪成功
        """
        if target_id is not None:
            # 通过ID选择目标 - 需要先检测再选择
            detections = self.detect(frame)
            if target_id < len(detections):
                selected = detections[target_id]
                target_bbox = selected['bbox']
            else:
                return {'bbox': None, 'conf': 0, 'success': False}
        
        elif target_bbox is not None:
            # 直接使用提供的bbox
            target_bbox = list(target_bbox)
        else:
            return {'bbox': None, 'conf': 0, 'success': False}
        
        # 初始化跟踪器
        self.tracker.init(frame, target_bbox)
        
        self.track_history.clear()
        self.kalman_history.clear()

        # 初始化卡尔曼滤波器，并缓存下一帧预测。
        self._init_kalman_filter()
        self._update_kalman(target_bbox)
        
        # 更新当前跟踪目标
        self.current_target_bbox = target_bbox
        self.current_target_id = target_id
        self.lost_count = 0
        self.local_recovery_count = 0
        self.local_recovery_bbox = None
        self.frames_since_verify = 0
        self.verify_miss_count = 0
        self.last_track_verify = None
        
        # 切换状态为跟踪模式
        self.status = 'track'
        
        return {
            'bbox': target_bbox,
            'conf': 1.0,
            'success': True
        }
    
    def scale_similarity(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        计算两个检测框的尺寸相似度
        Args:
            bbox1: 第一个检测框 [x1, y1, x2, y2]
            bbox2: 第二个检测框 [x1, y1, x2, y2]
        Returns:
            尺寸相似度分数 [0, 1]
        """
        w1 = bbox1[2] - bbox1[0]
        h1 = bbox1[3] - bbox1[1]
        w2 = bbox2[2] - bbox2[0]
        h2 = bbox2[3] - bbox2[1]
        
        if w1 == 0 or h1 == 0 or w2 == 0 or h2 == 0:
            return 0.0
        
        # 计算宽高比的相似度
        ratio1 = w1 / h1
        ratio2 = w2 / h2
        ratio_sim = 1.0 - abs(ratio1 - ratio2) / max(ratio1, ratio2)
        
        # 计算面积的相似度
        area1 = w1 * h1
        area2 = w2 * h2
        area_sim = 1.0 - abs(area1 - area2) / max(area1, area2)
        
        return (ratio_sim + area_sim) / 2.0

    def center_distance_score(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        计算两个框中心点距离分数，使用bbox2尺寸归一化
        """
        if bbox1 is None or bbox2 is None:
            return 0.0

        cx1 = (bbox1[0] + bbox1[2]) / 2
        cy1 = (bbox1[1] + bbox1[3]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        cy2 = (bbox2[1] + bbox2[3]) / 2
        ref_w = bbox2[2] - bbox2[0]
        ref_h = bbox2[3] - bbox2[1]
        ref_diag = np.sqrt(ref_w ** 2 + ref_h ** 2)

        if ref_diag <= 0:
            return 0.0

        dist = np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)
        norm_dist = dist / ref_diag
        return 1.0 / (1.0 + norm_dist)
    
    def kalman_consist(self, bbox: List[float]) -> float:
        """
        计算检测框与卡尔曼滤波轨迹的一致性
        Args:
            bbox: 检测框 [x1, y1, x2, y2]
        Returns:
            轨迹一致性分数 [0, 1]
        """
        if len(self.kalman_history) < 2:
            return 1.0
        
        # 获取卡尔曼预测的位置
        pred_cx, pred_cy = self._predict_kalman()
        
        # 计算当前检测框的中心
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        
        # 计算与预测位置的偏差
        dist = np.sqrt((cx - pred_cx) ** 2 + (cy - pred_cy) ** 2)
        
        # 获取历史框的平均尺寸
        if len(self.track_history) > 0:
            avg_w = np.mean([(h['bbox'][2] - h['bbox'][0]) for h in self.track_history])
            avg_h = np.mean([(h['bbox'][3] - h['bbox'][1]) for h in self.track_history])
            
            if avg_w > 0 and avg_h > 0:
                # 使用平均尺寸作为归一化因子
                norm_dist = dist / np.sqrt(avg_w ** 2 + avg_h ** 2)
                consistency = 1.0 / (1.0 + norm_dist)
            else:
                consistency = 0.5
        else:
            consistency = 0.5
        
        return consistency
    
    def track_judge(self, frame: np.ndarray, track_result: Dict) -> bool:
        """
        基于跟踪结果，评估跟踪一致性
        Args:
            frame: 当前帧
            track_result: track_target的跟踪结果
        Returns:
            True 如果跟踪一致性分数 >= 0.8，否则返回 False
        """
        self.last_track_judge = {
            'template_score': None,
            'scale_score': None,
            'kalman_score': None,
            'total_score': None,
            'accepted': False,
            'reject_reason': None
        }

        if not track_result or not track_result.get('success', False):
            self.last_track_judge['reject_reason'] = 'invalid_result'
            return False
        
        bbox = track_result.get('bbox')
        if bbox is None:
            self.last_track_judge['reject_reason'] = 'missing_bbox'
            return False
        
        # 1. 模板特征相似度（由tracker直接给出）
        template_sim = track_result.get('conf', 0.5)
        self.last_track_judge['template_score'] = float(template_sim)
        if template_sim < self.tracker_conf_threshold:
            self.last_track_judge['reject_reason'] = 'low_tracker_conf'
            return False
            
        # 2. 与上一帧尺寸相似度
        prev_bbox = self.current_target_bbox
        if prev_bbox is not None:
            scale_sim = self.scale_similarity(bbox, prev_bbox)
            self.last_track_judge['scale_score'] = float(scale_sim)
            if scale_sim < self.min_scale_similarity:
                self.last_track_judge['reject_reason'] = 'low_scale_similarity'
                return False

            center_score = self.center_distance_score(bbox, prev_bbox)
            if center_score < self.min_center_score:
                self.last_track_judge['reject_reason'] = 'large_center_jump'
                return False
        else:
            scale_sim = 1.0
            self.last_track_judge['scale_score'] = float(scale_sim)
        
        # 3. 与前3帧卡尔曼滤波轨迹匹配度
        kalman_score = self.kalman_consist(bbox)
        self.last_track_judge['kalman_score'] = float(kalman_score)
        if kalman_score < self.kalman_score_threshold:
            self.last_track_judge['reject_reason'] = 'kalman_inconsistency'
            return False
        
        # 线性加权（权重：0.4, 0.3, 0.3）
        consistency_score = (
            self.template_weight * template_sim
            + self.scale_weight * scale_sim
            + self.kalman_weight * kalman_score
        )
        
        accepted = bool(consistency_score >= self.track_score_threshold)
        self.last_track_judge['total_score'] = float(consistency_score)
        self.last_track_judge['accepted'] = accepted
        if not accepted:
            self.last_track_judge['reject_reason'] = 'low_total_score'

        return accepted

    def _accept_track_result(self, track_result: Dict):
        """
        只在track_judge通过后更新可靠跟踪状态
        """
        bbox = track_result['bbox']
        self.track_history.append({
            'bbox': bbox,
            'conf': track_result.get('conf', 0)
        })
        self._update_kalman(bbox)
        self.current_target_bbox = bbox

    def _verify_interval_for_bbox(self, bbox: Optional[List[float]]) -> int:
        """miss>=1 时用 fast_interval，加快凑满 miss_frames。"""
        small = False
        if bbox is not None:
            width = float(bbox[2] - bbox[0])
            height = float(bbox[3] - bbox[1])
            small = max(width, height) <= self.verify_small_max_side
        if self.verify_miss_count >= 1:
            return self.verify_fast_small_interval if small else self.verify_fast_interval
        return self.verify_small_interval if small else self.verify_interval

    def _verify_search_range_now(self) -> int:
        """miss 连击时扩大邻域搜索，上限 search_range_max。"""
        if self.verify_miss_count <= 0:
            return self.verify_search_range
        expanded = int(
            self.verify_search_range * (1.0 + 0.25 * float(self.verify_miss_count))
        )
        return min(self.verify_search_range_max, max(self.verify_search_range, expanded))

    def _search_window_at_center(
        self,
        cx: float,
        cy: float,
        search_range: int,
        frame_shape: Sequence[int],
    ) -> Tuple[int, int, int, int]:
        h, w = _shape_hw(frame_shape)
        half_size = search_range // 2
        x1 = max(0, int(cx) - half_size)
        y1 = max(0, int(cy) - half_size)
        x2 = min(w, int(cx) + half_size)
        y2 = min(h, int(cy) + half_size)
        return x1, y1, x2, y2

    def _search_window(
        self, bbox: List[float], search_range: int, frame_shape: Sequence[int]
    ) -> Tuple[int, int, int, int]:
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        return self._search_window_at_center(cx, cy, search_range, frame_shape)

    def _recovery_anchor_bbox(self, ref_bbox: List[float]) -> List[float]:
        """用 Kalman 预测中心平移参考框，作为局部重检搜索锚点。"""
        ref = list(ref_bbox)
        if len(self.kalman_history) == 0:
            return ref
        pred_cx, pred_cy = self._predict_kalman()
        if pred_cx == 0 and pred_cy == 0 and len(self.kalman_history) == 0:
            return ref
        w = ref[2] - ref[0]
        h = ref[3] - ref[1]
        return [
            pred_cx - w / 2.0,
            pred_cy - h / 2.0,
            pred_cx + w / 2.0,
            pred_cy + h / 2.0,
        ]

    def _recovery_range_for_attempt(self, attempt: int) -> int:
        attempt = max(1, int(attempt))
        expanded = self.redect_range + self.recovery_range_step * (attempt - 1)
        return min(self.recovery_search_range_max, max(self.redect_range, expanded))

    def _recovery_center_gate_for_attempt(self, attempt: int) -> float:
        attempt = max(1, int(attempt))
        return max(
            0.25,
            float(self.redetect_min_center_score) - 0.05 * float(attempt - 1),
        )

    def _apply_verified_bbox(self, frame: np.ndarray, bbox: List[float], conf: float) -> Dict:
        """用 YOLO 验证框纠偏并重初始化 NanoTrack。"""
        bbox = list(bbox)
        self.tracker.init(frame, bbox)
        self._init_kalman_filter()
        self.kalman_history.clear()
        self._update_kalman(bbox)
        self.current_target_bbox = bbox
        self.track_history.append({'bbox': bbox, 'conf': conf})
        self.status = 'track'
        return {'bbox': bbox, 'conf': conf, 'success': True, 'corrected_by_verify': True}

    def verify_track(
        self,
        frame: np.ndarray,
        track_bbox: List[float],
        conf_threshold: Optional[float] = None,
        search_range: Optional[int] = None,
    ) -> Dict:
        """
        track 态周期性 YOLO 验证：全图检测 + search_range 过滤。
        conf_threshold 可覆盖默认，用于主阈值未命中后的宽松复检。
        """
        conf_thr = (
            float(conf_threshold)
            if conf_threshold is not None
            else self.verify_conf_threshold
        )
        range_now = (
            int(search_range)
            if search_range is not None
            else self._verify_search_range_now()
        )
        x1, y1, x2, y2 = self._search_window(track_bbox, range_now, frame.shape)
        info = {
            'hit': False,
            'bbox': None,
            'conf': None,
            'center_score': None,
            'iou': None,
            'corrected': False,
            'needs_correct': False,
            'candidates': 0,
            'reject_reason': None,
            'search_range': range_now,
            'conf_threshold': conf_thr,
        }
        if x2 <= x1 or y2 <= y1:
            info['reject_reason'] = 'invalid_search_window'
            self.last_track_verify = info
            return info

        detections = self.detector.infer(
            frame,
            conf_threshold=conf_thr,
        )
        if not detections:
            info['reject_reason'] = 'no_detection'
            self.last_track_verify = info
            return info

        best = None
        best_center = -1.0
        for det in detections:
            det_bbox = list(det['bbox'])
            det_cx = (det_bbox[0] + det_bbox[2]) / 2.0
            det_cy = (det_bbox[1] + det_bbox[3]) / 2.0
            if not (x1 <= det_cx <= x2 and y1 <= det_cy <= y2):
                continue
            center_score = self.center_distance_score(det_bbox, track_bbox)
            info['candidates'] += 1
            if center_score < self.verify_min_center_score:
                continue
            rank = (center_score, float(det.get('conf', 0.0)))
            best_rank = (
                (best_center, float(best.get('conf', 0.0))) if best is not None else (-1.0, -1.0)
            )
            if rank > best_rank:
                best = det
                best_center = center_score

        if best is None:
            info['reject_reason'] = (
                'low_center_score' if info['candidates'] > 0 else 'no_in_range'
            )
            self.last_track_verify = info
            return info

        det_bbox = list(best['bbox'])
        iou = _bbox_iou(det_bbox, track_bbox)
        info['hit'] = True
        info['bbox'] = det_bbox
        info['conf'] = float(best.get('conf', 0.0))
        info['center_score'] = float(best_center)
        info['iou'] = float(iou)
        info['needs_correct'] = bool(iou < self.verify_correct_iou)
        self.last_track_verify = info
        return info

    def _is_solid_verify_hit(self, verify_info: Dict) -> bool:
        """正式验住（可纠偏）：主阈命中 + 足够重叠。loose 不算正式。"""
        if not verify_info.get('hit'):
            return False
        if verify_info.get('loose_pass'):
            return False
        conf = float(verify_info.get('conf') or 0.0)
        iou = float(verify_info.get('iou') or 0.0)
        if conf < self.verify_conf_threshold:
            return False
        if iou < self.verify_clear_min_iou:
            return False
        return True

    def _should_clear_verify_miss(self, verify_info: Dict) -> bool:
        """
        清 miss：必须与 track 有重叠。
        - 主阈 + 重叠 → 清
        - loose + 重叠 → 也清（真机常只有 D≈0.1 但 IoU 很高）
        - 任意阈 + IoU≈0 → 不清（锁背景弱检/错关联）
        禁止靠抬 conf_threshold 区分真假：日志里真机可到 0.10。
        """
        if not verify_info.get('hit'):
            return False
        iou = float(verify_info.get('iou') or 0.0)
        if iou < self.verify_clear_min_iou:
            return False
        if verify_info.get('loose_pass'):
            return True
        conf = float(verify_info.get('conf') or 0.0)
        return conf >= self.verify_conf_threshold

    def _apply_verify_hit(self, frame: np.ndarray, verify_info: Dict, result: Dict) -> None:
        needs_correct = bool(verify_info.get('needs_correct'))
        conf = float(verify_info.get('conf') or 0.0)
        iou = float(verify_info.get('iou') or 0.0)
        loose = bool(verify_info.get('loose_pass'))
        solid = self._is_solid_verify_hit(verify_info)
        clear_miss = self._should_clear_verify_miss(verify_info)
        verify_info['solid_hit'] = solid

        if clear_miss:
            self.verify_miss_count = 0
            if loose:
                verify_info['miss_action'] = 'clear_aligned_loose'
            else:
                verify_info['miss_action'] = 'clear'
        else:
            verify_info['miss_action'] = 'stall_loose' if loose else 'stall_low_iou'
        result['verify_miss_count'] = self.verify_miss_count

        can_correct = (
            solid
            and self.verify_correct_on_hit
            and needs_correct
            and verify_info.get('bbox') is not None
            and conf >= self.verify_correct_min_conf
            and iou >= self.verify_correct_min_iou
        )
        if can_correct:
            corrected = self._apply_verified_bbox(
                frame,
                verify_info['bbox'],
                conf,
            )
            verify_info['corrected'] = True
            result['track_verify'] = dict(verify_info)
            result['track_result'] = corrected
            interval = self._verify_interval_for_bbox(self.current_target_bbox)
            self.frames_since_verify = max(0, interval - 5)
        else:
            verify_info['corrected'] = False
            if needs_correct and not can_correct:
                if loose:
                    verify_info['correct_skip_reason'] = 'loose_pass'
                elif not solid and iou < self.verify_clear_min_iou:
                    verify_info['correct_skip_reason'] = 'low_iou'
                elif conf < self.verify_correct_min_conf:
                    verify_info['correct_skip_reason'] = 'low_conf'
                elif iou < self.verify_correct_min_iou:
                    verify_info['correct_skip_reason'] = 'low_iou'
            result['track_verify'] = dict(verify_info)

    def _maybe_verify_after_track(
        self, frame: np.ndarray, result: Dict
    ) -> Optional[Dict]:
        """
        跟踪判定通过后按间隔做 YOLO 验证。
        正式命中（主阈+足够 IoU）→ 清 miss，必要时纠偏；
        loose / 低 IoU → 冻结 miss（不清不加）；
        硬 miss → 累加，满 miss_frames 进 lost_recovery。
        """
        if not self.verify_enabled or self.current_target_bbox is None:
            return None

        self.frames_since_verify += 1
        interval = self._verify_interval_for_bbox(self.current_target_bbox)
        result['verify_interval'] = interval
        result['frames_since_verify'] = self.frames_since_verify
        result['verify_miss_count'] = self.verify_miss_count

        if self.frames_since_verify < interval:
            return None

        self.frames_since_verify = 0
        range_now = self._verify_search_range_now()
        verify_info = self.verify_track(
            frame,
            self.current_target_bbox,
            search_range=range_now,
        )
        result['track_verify'] = dict(verify_info)
        result['verify_search_range'] = range_now

        if not verify_info.get('hit') and self.verify_loose_conf_threshold < self.verify_conf_threshold:
            loose = self.verify_track(
                frame,
                self.current_target_bbox,
                conf_threshold=self.verify_loose_conf_threshold,
                search_range=range_now,
            )
            if loose.get('hit'):
                loose['loose_pass'] = True
                verify_info = loose
                result['track_verify'] = dict(verify_info)

        if verify_info.get('hit'):
            self._apply_verify_hit(frame, verify_info, result)
            return None

        self.verify_miss_count += 1
        result['verify_miss_count'] = self.verify_miss_count
        if self.verify_miss_count < self.verify_miss_frames:
            return None

        # 连续验证未命中：进入局部重检（门槛由 miss_frames 控制）
        miss_before = self.verify_miss_count
        self.verify_miss_count = 0
        result['verify_miss_count'] = miss_before
        if not self.start_local_recovery(self.current_target_bbox):
            return None
        re_detect_result, attempt_count = self.attempt_local_recovery(frame)
        result['re_detect_result'] = re_detect_result
        result['local_recovery_count'] = attempt_count
        result['local_recovery_candidates'] = [
            dict(candidate) for candidate in self.last_re_detect_candidates
        ]
        result['verify_trigger_recovery'] = True
        return re_detect_result
    
    def re_detect(
        self,
        frame: np.ndarray,
        last_bbox: List[float],
        redect_range=320,
        center_gate: Optional[float] = None,
        search_bbox: Optional[List[float]] = None,
    ) -> Optional[Dict]:
        """
        完整原图低阈值检测，只保留锚点附近 redect_range 内的候选，再做一致性评估。
        search_bbox 用于空间窗中心（可用 Kalman 锚点）；一致性仍相对 last_bbox。

        选框策略（防「锁背景」与「远距真机被拒」）：
        - conf < accept_conf：一律拒（低分背景假阳）
        - conf >= high_conf：高分真机放行，不卡 center/consistency（错锚点常见）
        - 中间档：仍要求 center_gate + consistency；排序优先 conf
        """
        self.last_re_detect_candidates = []
        anchor = list(search_bbox) if search_bbox is not None else list(last_bbox)
        gate = (
            float(center_gate)
            if center_gate is not None
            else float(self.redetect_min_center_score)
        )
        accept_conf = float(self.recovery_accept_conf)
        high_conf = float(self.recovery_high_conf)

        cx = (anchor[0] + anchor[2]) / 2.0
        cy = (anchor[1] + anchor[3]) / 2.0
        x1, y1, x2, y2 = self._search_window_at_center(
            cx, cy, int(redect_range), frame.shape
        )

        if x2 <= x1 or y2 <= y1:
            return None
        
        # 保持检测模型的完整场景输入分布，再用空间门控实现局部恢复。
        detections = self.detector.infer(
            frame,
            conf_threshold=self.local_detect_conf_threshold,
        )
        
        if not detections:
            return None
        
        best_rank = None
        best_detection = None
        
        for det in detections:
            det_bbox_global = list(det['bbox'])
            det_cx = (det_bbox_global[0] + det_bbox_global[2]) / 2.0
            det_cy = (det_bbox_global[1] + det_bbox_global[3]) / 2.0
            det_conf = float(det.get('conf', 0.0))
            is_high_conf = det_conf >= high_conf
            in_roi = x1 <= det_cx <= x2 and y1 <= det_cy <= y2
            # 高分真机可在全图救援（错锚点 ROI 常盖不住真目标）
            if not in_roi and not is_high_conf:
                continue
            
            scale_sim = self.scale_similarity(det_bbox_global, last_bbox)
            kalman_score = self.kalman_consist(det_bbox_global)
            # 相对冻结框与搜索锚点取较大值：锚点漂移时略宽松，仍抑制全图乱跳
            center_vs_last = self.center_distance_score(det_bbox_global, last_bbox)
            center_vs_anchor = self.center_distance_score(det_bbox_global, anchor)
            center_score = max(center_vs_last, center_vs_anchor)
            
            total_score = (
                self.redetect_scale_weight * scale_sim
                + self.redetect_kalman_weight * kalman_score
            )

            candidate = {
                'bbox': det_bbox_global,
                'conf': det_conf,
                'cls': det['cls'],
                'name': det['name'],
                'scale_score': scale_sim,
                'kalman_score': kalman_score,
                'consistency_score': total_score,
                'center_score': center_score,
                'accepted': False,
                'reject_reason': None,
                'search_range': int(redect_range),
                'center_gate': gate,
                'high_conf_bypass': is_high_conf,
            }

            if det_conf < accept_conf:
                candidate['reject_reason'] = 'low_detect_conf'
            elif is_high_conf:
                # 高分检测：信任 YOLO，不因错锚点的 center/consistency/ROI 误杀
                pass
            elif not in_roi:
                candidate['reject_reason'] = 'out_of_roi'
            elif center_score < gate:
                candidate['reject_reason'] = 'low_center_score'
            elif total_score < self.redetect_min_consistency_score:
                candidate['reject_reason'] = 'low_consistency'

            self.last_re_detect_candidates.append(candidate)

            if candidate['reject_reason'] is not None:
                continue

            # 排序：先高 conf，再 consistency（避免近锚点低分树斑压过高分真机）
            rank = (det_conf, total_score)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_detection = candidate
        
        if best_detection is not None:
            best_detection['accepted'] = True
            best_detection['reject_reason'] = None
            for candidate in self.last_re_detect_candidates:
                if candidate is not best_detection and candidate['reject_reason'] is None:
                    candidate['reject_reason'] = 'not_best'

            self.tracker.init(frame, best_detection['bbox'])
            
            self._init_kalman_filter()
            self.kalman_history.clear()
            self._update_kalman(best_detection['bbox'])
            
            self.current_target_bbox = best_detection['bbox']
            self.status = 'track'
            
            return best_detection
        return None

    def start_local_recovery(self, last_bbox: Optional[List[float]] = None) -> bool:
        """
        固定最后可靠框并进入跨帧局部恢复阶段。
        """
        if self.status == 'lost_recovery' and self.local_recovery_bbox is not None:
            return True

        recovery_bbox = last_bbox if last_bbox is not None else self.current_target_bbox
        if recovery_bbox is None:
            self.local_recovery_count = 0
            self.local_recovery_bbox = None
            self.status = 'detect'
            return False

        self.local_recovery_bbox = list(recovery_bbox)
        self.local_recovery_count = 0
        self.status = 'lost_recovery'
        return True

    def attempt_local_recovery(self, frame: np.ndarray) -> Tuple[Optional[Dict], int]:
        """
        在 Kalman 锚点附近执行一次局部 YOLO 重检；ROI/中心门随 attempt 放松。
        """
        if self.status != 'lost_recovery' or self.local_recovery_bbox is None:
            return None, 0

        self.local_recovery_count += 1
        attempt_count = self.local_recovery_count
        recovery_bbox = list(self.local_recovery_bbox)
        anchor_bbox = self._recovery_anchor_bbox(recovery_bbox)
        range_now = self._recovery_range_for_attempt(attempt_count)
        center_gate = self._recovery_center_gate_for_attempt(attempt_count)
        re_detect_result = self.re_detect(
            frame,
            recovery_bbox,
            redect_range=range_now,
            center_gate=center_gate,
            search_bbox=anchor_bbox,
        )
        self.last_recovery_search_range = range_now
        self.last_recovery_center_gate = center_gate

        if re_detect_result is not None:
            self.lost_count = 0
            self.local_recovery_count = 0
            self.local_recovery_bbox = None
            self.verify_miss_count = 0
            # 恢复成功后尽快再验证，缩短「又漂到背景」的盲区
            interval = self._verify_interval_for_bbox(self.current_target_bbox)
            self.frames_since_verify = max(0, interval - 5)
            self.status = 'track'
        elif attempt_count >= self.max_local_redetect_frames:
            self.lost_count = 0
            self.local_recovery_count = 0
            self.local_recovery_bbox = None
            self.status = 'detect'
        else:
            self.status = 'lost_recovery'

        return re_detect_result, attempt_count
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        处理单帧图像的完整流程
        Args:
            frame: 输入图像帧
        Returns:
            处理结果字典
        """
        result = {
            'status': self.status,
            'detections': [],
            'track_result': None,
            're_detect_result': None,
            'track_judge': None,
            'track_verify': None,
            'local_recovery_count': self.local_recovery_count,
            'local_recovery_max_frames': self.max_local_redetect_frames,
            'local_recovery_candidates': [],
            'local_detect_conf_threshold': self.local_detect_conf_threshold,
            'recovery_accept_conf': self.recovery_accept_conf,
            'verify_miss_count': self.verify_miss_count,
            'verify_miss_frames': self.verify_miss_frames,
            'frames_since_verify': self.frames_since_verify,
            'verify_search_range': None,
            'recovery_search_range': self.last_recovery_search_range,
            'recovery_center_gate': self.last_recovery_center_gate,
        }
        
        if self.status == 'detect':
            # 检测模式
            detections = self.detect(frame)
            result['detections'] = detections
            
        elif self.status == 'track':
            # 跟踪模式
            track_result = self.tracker.infer(frame)
            
            if track_result is None:
                track_result = {'bbox': None, 'conf': 0, 'success': False}
            
            result['track_result'] = track_result
            
            # 评估跟踪一致性
            track_accepted = self.track_judge(frame, track_result)
            result['track_judge'] = (
                dict(self.last_track_judge)
                if self.last_track_judge is not None
                else None
            )

            if track_accepted:
                self._accept_track_result(track_result)
                self.lost_count = 0
                self.local_recovery_count = 0
                self.local_recovery_bbox = None
                self.status = 'track'
                self._maybe_verify_after_track(frame, result)
            else:
                self.lost_count += 1
                result['lost_count'] = self.lost_count

                if self.lost_count < self.max_lost_count:
                    self.status = 'track'
                else:
                    # 连续多帧不可信后进入跨帧局部恢复，期间不执行全局 detect。
                    if self.start_local_recovery(self.current_target_bbox):
                        re_detect_result, attempt_count = self.attempt_local_recovery(frame)
                        result['re_detect_result'] = re_detect_result
                        result['local_recovery_count'] = attempt_count
                        result['local_recovery_candidates'] = [
                            dict(candidate) for candidate in self.last_re_detect_candidates
                        ]

        elif self.status == 'lost_recovery':
            re_detect_result, attempt_count = self.attempt_local_recovery(frame)
            result['re_detect_result'] = re_detect_result
            result['local_recovery_count'] = attempt_count
            result['local_recovery_candidates'] = [
                dict(candidate) for candidate in self.last_re_detect_candidates
            ]

        result['status'] = self.status
        result['verify_miss_count'] = self.verify_miss_count
        result['frames_since_verify'] = self.frames_since_verify
        result['recovery_search_range'] = self.last_recovery_search_range
        result['recovery_center_gate'] = self.last_recovery_center_gate
        
        return result
    
    def reset(self):
        """
        重置跟踪状态
        """
        self.status = 'detect'
        self.current_target_id = None
        self.current_target_bbox = None
        self.lost_count = 0
        self.local_recovery_count = 0
        self.local_recovery_bbox = None
        self.last_re_detect_candidates = []
        self.track_history.clear()
        self.kalman_history.clear()
        self.last_track_judge = None
        self.frames_since_verify = 0
        self.verify_miss_count = 0
        self.last_track_verify = None
        self.last_recovery_search_range = None
        self.last_recovery_center_gate = None
        self._init_kalman_filter()

class ObjectDetTracker:
    """
    目标检测与跟踪功能类
    结合检测模型和跟踪模型实现持续的目标跟踪
    """
    def __init__(self, streamer: VideoFileStreamer, detectntracker: DetectNTracker,
                 dettrack_rules:dict = {'center': [1920 // 2, 1080 // 2],
                                       'detect_conf': 0.8,
                                       'object_size': 24}):
        self.streamer = streamer
        self.detectntracker = detectntracker
        self.dettrack_rules = dettrack_rules # 自动转入跟踪模式的规则
        self.confirm_frames = max(1, int(self.dettrack_rules.get('confirm_frames', 1)))
        self.confirm_window = max(
            self.confirm_frames,
            int(self.dettrack_rules.get('confirm_window', self.confirm_frames)),
        )
        self.confirm_iou = max(0.0, min(1.0, float(self.dettrack_rules.get('confirm_iou', 0.2))))

        self.switch_to_track = False
        self.cur_track_bbox = None
        self._reset_track_confirmation()

    def _reset_track_confirmation(self):
        self.confirm_candidate = None
        self.confirm_count = 0
        self.confirm_history = deque(maxlen=self.confirm_window)
    
    def run(self):
        """
        运行帧处理流程，带有目标检测与跟踪功能的自动切换
        """
        self.switch_to_track = False
        self._reset_track_confirmation()
        self.detectntracker.reset()
        
        for frame_index, frame in self.streamer:
            if self.switch_to_track:
                # 自动指定需要跟踪的目标框
                target_bbox = self.cur_track_bbox['bbox'] if self.cur_track_bbox else None
                result = self.detectntracker.track_target(frame, target_bbox=target_bbox)
                self.switch_to_track = False
                
            else:
                result = self.detectntracker.process_frame(frame)

                # 识别分析当前帧的目标检测结果，如果目标符合要求，就转入到跟踪状态
                self.cur_track_bbox = self.track_judge(result['detections'])
                
                if self.detectntracker.status == 'detect' and self.cur_track_bbox:
                    self.detectntracker.track_target(
                        frame,
                        target_bbox=self.cur_track_bbox['bbox'],
                    )
                    self.switch_to_track = False
                    self.cur_track_bbox = None
                    result['status'] = self.detectntracker.status
            
            print(result)
    
    def _infer_bbox_to_center(self, bbox: np.ndarray) -> np.ndarray:
        """
        从检测框中提取中心坐标
        Args:
            bbox: 检测框的坐标数组
        Returns:
            中心坐标数组
        """
        if bbox is None:
            return None
        
        bbox_center = [bbox[0] + (bbox[2] - bbox[0]) / 2, bbox[1] + (bbox[3] - bbox[1]) / 2]
        bc_to_imc_dist = np.linalg.norm(np.array(bbox_center) - np.array(self.dettrack_rules['center']))
        return bc_to_imc_dist

    def _infer_bbox_scale(self, bbox: np.ndarray) -> np.ndarray:
        """
        从检测框中提取缩放比例
        Args:
            bbox: 检测框的坐标数组
        Returns:
            缩放比例数组
        """
        if bbox is None:
            return None
        
        x1, y1, x2, y2 = bbox
        return np.linalg.norm(np.array([x2 - x1, y2 - y1]))

    def _apply_track_confirmation(self, candidate: Optional[Dict]):
        if self.confirm_frames <= 1:
            return candidate or False

        if candidate is None:
            self.confirm_history.append(False)
            self.confirm_count = sum(self.confirm_history)
            if not any(self.confirm_history):
                self._reset_track_confirmation()
            return False

        if self.confirm_candidate is not None and (
            _bbox_iou(candidate['bbox'], self.confirm_candidate['bbox']) < self.confirm_iou
        ):
            self._reset_track_confirmation()

        self.confirm_candidate = candidate
        self.confirm_history.append(True)
        self.confirm_count = sum(self.confirm_history)
        if self.confirm_count >= self.confirm_frames:
            selected = candidate
            self._reset_track_confirmation()
            return selected
        return False
    
    def track_judge(self, detect_results: List[Dict]) -> bool:
        """
        评估跟踪一致性
        Args:
            frame: 输入图像帧
            detect_results: 跟踪结果字典列表
        Returns:
            是否继续跟踪
        """
        if len(detect_results) > 0:
            # 挨个检查符合条件的检测框，然后找出距离和中心最近、似然度最高的检测框
            best_detection = None
            best_conf = 0
            bbox_scale = float('inf')
            b2c_dist = float('inf')

            for _detect in detect_results:
                _cur_detect_cdist = self._infer_bbox_to_center(_detect['bbox'])
                _cur_detect_scale = self._infer_bbox_scale(_detect['bbox'])

                if _detect['conf'] > self.dettrack_rules['detect_conf'] \
                    and (_cur_detect_scale < bbox_scale or _cur_detect_cdist < b2c_dist or _detect['conf'] > best_conf):
                    best_conf = _detect['conf']
                    bbox_scale = _cur_detect_scale
                    b2c_dist = _cur_detect_cdist
                    best_detection = _detect

            return self._apply_track_confirmation(best_detection)
        else:
            return self._apply_track_confirmation(None)


class TrackExitGuard:
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        params = params or {}
        self.enabled = bool(params.get("enabled", True))
        self.edge_exit_max_frames = int(params.get("edge_exit_max_frames", 5))
        self.edge_margin = float(params.get("edge_margin", 2))
        self.min_visible_ratio = float(params.get("min_visible_ratio", 0.6))
        self.abnormal_exit_max_frames = int(params.get("abnormal_exit_max_frames", 3))
        self.max_aspect_ratio = float(params.get("max_aspect_ratio", 6.0))
        self.max_area_change_ratio = float(params.get("max_area_change_ratio", 3.0))
        self.min_box_area = float(params.get("min_box_area", 16.0))

        self.edge_frames = 0
        self.abnormal_frames = 0
        self.prev_area = None

    def reset(self) -> None:
        self.edge_frames = 0
        self.abnormal_frames = 0
        self.prev_area = None

    def _is_edge_box(self, metrics: Dict[str, float]) -> bool:
        fw = metrics["frame_width"]
        fh = metrics["frame_height"]
        return (
            metrics["x1"] <= self.edge_margin
            or metrics["y1"] <= self.edge_margin
            or metrics["x2"] >= fw - self.edge_margin
            or metrics["y2"] >= fh - self.edge_margin
            or metrics["visible_ratio"] < self.min_visible_ratio
        )

    def _is_abnormal_box(self, metrics: Dict[str, float]) -> bool:
        if metrics["area"] < self.min_box_area:
            return True
        if metrics["aspect_ratio"] > self.max_aspect_ratio:
            return True
        if self.prev_area is not None and self.prev_area > 0:
            area_ratio = max(metrics["area"] / self.prev_area, self.prev_area / metrics["area"])
            if area_ratio > self.max_area_change_ratio:
                return True
        return False

    def update(self, frame_shape: Sequence[int], track_result: Dict[str, Any]) -> Optional[str]:
        if not self.enabled:
            return None
        if not track_result or not track_result.get("success", False):
            self.reset()
            return None

        metrics = _bbox_metrics(frame_shape, track_result.get("bbox"))
        if metrics is None:
            self.reset()
            return None

        if self._is_edge_box(metrics):
            self.edge_frames += 1
        else:
            self.edge_frames = 0

        if self._is_abnormal_box(metrics):
            self.abnormal_frames += 1
        else:
            self.abnormal_frames = 0

        self.prev_area = metrics["area"]

        if self.edge_exit_max_frames > 0 and self.edge_frames >= self.edge_exit_max_frames:
            return "edge"
        if self.abnormal_exit_max_frames > 0 and self.abnormal_frames >= self.abnormal_exit_max_frames:
            return "abnormal"
        return None


class GuardedObjectDetTracker(ObjectDetTracker):
    def __init__(
        self,
        streamer,
        detectntracker,
        dettrack_rules: Dict[str, Any],
        guard_params: Optional[Dict[str, Any]] = None,
        start_mode: str = "auto",
        initial_bbox_xyxy: Optional[Sequence[Any]] = None,
    ):
        super().__init__(streamer, detectntracker, dettrack_rules=dettrack_rules)
        self.guard = TrackExitGuard(guard_params)
        self.start_mode = start_mode
        self.initial_bbox_xyxy = list(initial_bbox_xyxy) if initial_bbox_xyxy is not None else None
        self._initial_bbox_used = False

    def reset_runtime_state(self) -> None:
        self.switch_to_track = False
        self.cur_track_bbox = None
        self._reset_track_confirmation()
        self.detectntracker.reset()
        self.guard.reset()
        self._initial_bbox_used = False

    def _process_original_step(self, frame):
        if self.switch_to_track:
            target_bbox = self.cur_track_bbox["bbox"] if self.cur_track_bbox else None
            result = self.detectntracker.track_target(frame, target_bbox=target_bbox)
            self.switch_to_track = False
        else:
            result = self.detectntracker.process_frame(frame)
            self.cur_track_bbox = self.track_judge(result["detections"])

            if self.detectntracker.status == "detect" and self.cur_track_bbox:
                self.detectntracker.track_target(
                    frame,
                    target_bbox=self.cur_track_bbox["bbox"],
                )
                self.switch_to_track = False
                self.cur_track_bbox = None
                result["status"] = self.detectntracker.status

        return result

    def step(self, frame):
        last_reliable_bbox = (
            list(self.detectntracker.current_target_bbox)
            if self.detectntracker.current_target_bbox is not None
            else None
        )

        if self.start_mode == "bbox" and not self._initial_bbox_used:
            if self.initial_bbox_xyxy is None:
                raise ValueError("start.mode is bbox, but no bbox was provided")
            result = self.detectntracker.track_target(frame, target_bbox=self.initial_bbox_xyxy)
            self.switch_to_track = False
            self.cur_track_bbox = None
            self._initial_bbox_used = True
        else:
            result = self._process_original_step(frame)

        track_result = result.get("track_result")
        if (
            track_result
            and track_result.get("success", False)
            and self.detectntracker.status == "track"
            and result.get("re_detect_result") is None
        ):
            reason = self.guard.update(frame.shape, track_result)
            if reason is not None:
                result["guard_exit_reason"] = reason
                result["guard_edge_frames"] = self.guard.edge_frames
                result["guard_abnormal_frames"] = self.guard.abnormal_frames
                last_bbox = last_reliable_bbox or self.detectntracker.current_target_bbox
                re_detect_result = None
                attempt_count = 0
                if last_bbox is not None:
                    self.detectntracker.current_target_bbox = list(last_bbox)
                if self.detectntracker.start_local_recovery(last_bbox):
                    re_detect_result, attempt_count = self.detectntracker.attempt_local_recovery(frame)
                result["re_detect_result"] = re_detect_result
                result["local_recovery_count"] = attempt_count
                result["local_recovery_max_frames"] = self.detectntracker.max_local_redetect_frames
                result["local_recovery_candidates"] = [
                    dict(candidate)
                    for candidate in self.detectntracker.last_re_detect_candidates
                ]
                result["local_detect_conf_threshold"] = (
                    self.detectntracker.local_detect_conf_threshold
                )
                self.switch_to_track = False
                self.cur_track_bbox = None
                self.guard.reset()
        elif self.detectntracker.status in ("detect", "lost_recovery"):
            self.guard.reset()

        result["status"] = self.detectntracker.status
        return result

    def run(self):
        self.reset_runtime_state()
        for frame_index, frame in self.streamer:
            print(self.step(frame))
