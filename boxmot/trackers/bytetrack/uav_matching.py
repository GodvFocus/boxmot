"""UAV-ByteTrack 论文启发的关联与重复检测过滤。"""

from typing import Optional

import numpy as np

from boxmot.trackers.bytetrack.sa_siou import sa_siou_similarity
from boxmot.utils.matching import iou_distance


def reliability(tracks, frame_id):
    """估算轨迹在当前帧的可靠度。"""
    age = np.asarray([frame_id - t.start_frame + 1 for t in tracks])
    gap = np.asarray([max(1, frame_id - t.frame_id) for t in tracks])
    return np.where(age < 7, 0.95 ** (7 - age), 0.95 ** (gap - 1))


def shape_similarity(tracks, detections, frame_id):
    """按检测与轨迹可靠度缩放宽高一致性。"""
    tw = np.maximum(np.asarray([t.xyxy[2:] - t.xyxy[:2] for t in tracks]), 1e-6)
    dw = np.maximum(np.asarray([d.xyxy[2:] - d.xyxy[:2] for d in detections]), 1e-6)
    diff = ((tw[:, None, :] - dw[None, :, :]) ** 2 / (tw[:, None, :] * dw[None, :, :])).sum(axis=2)
    return np.exp(-diff) * reliability(tracks, frame_id)[:, None] * np.asarray([d.conf for d in detections])[None, :]


def mdrm_cost(
    tracks,
    detections,
    frame_id: int,
    *,
    history_threshold: Optional[float] = None,
    use_pixel: bool = True,
    use_xywh: bool = True,
    motion_xyah: bool = False,
) -> np.ndarray:
    """在原 MDRM 上按轨迹增加历史分数缺口，无历史时保持原代价。"""
    if not tracks or not detections:
        return np.empty((len(tracks), len(detections)))
    if use_pixel:
        geometry = sa_siou_similarity(
            [track.xyxy for track in tracks],
            [detection.xyxy for detection in detections],
        )
    else:
        geometry = 1.0 - iou_distance(tracks, detections)
    det_scores = np.asarray([d.conf for d in detections])
    conf = reliability(tracks, frame_id)[:, None] * det_scores[None, :]
    # P2 只替换运动距离的参考状态，几何、形状、历史惩罚及分配仍沿用原流程。
    # 独立 XYAH 状态由 STrack 维护，不回写主跟踪器的 PAKF 状态。
    if motion_xyah:
        measurements = np.asarray([d.xyah for d in detections])
    else:
        measurements = np.asarray([
            d.xywh if use_xywh else d.xyah for d in detections
        ])
    motion = np.empty(geometry.shape, dtype=np.float64)
    for i, track in enumerate(tracks):
        if motion_xyah:
            if (
                track.mdrm_gating_mean is None
                or track.mdrm_gating_covariance is None
                or track.mdrm_gating_filter is None
            ):
                raise RuntimeError("MDRM XYAH gating 状态尚未初始化")
            dist = track.mdrm_gating_filter.gating_distance(
                track.mdrm_gating_mean,
                track.mdrm_gating_covariance,
                measurements,
            )
        else:
            dist = track.kalman_filter.gating_distance(
                track.mean, track.covariance, measurements
            )
        logits = 9.4877 - np.minimum(dist, 9.4877)
        weights = np.exp(logits - logits.max())
        motion[i] = weights / weights.sum()
    shape = shape_similarity(tracks, detections, frame_id)
    wc, wm, ws = 0.2, 0.4, 0.4
    similarity = (
        geometry + wc * conf * geometry + wm * motion + ws * shape
    ) / (1 + wc + wm + ws)
    cost = 1 - similarity
    if history_threshold is not None:
        # 当前检测尚未参与均值，避免候选在分配前改变自身的接纳条件。
        history = np.asarray([
            t.mean_match_conf if t.match_count else history_threshold for t in tracks
        ])
        cost += np.maximum(0.0, history_threshold - history)[:, None]
    cost[geometry < 0.3] = 1e5
    return cost


def suppress_duplicates(tracks, detections, frame_id):
    """过滤与所有重叠轨迹均高度相似的未匹配检测。"""
    if not tracks or not detections:
        return list(detections), 0
    overlap = 1.0 - iou_distance(tracks, detections) > 0.5
    shape = shape_similarity(tracks, detections, frame_id)
    suppress = overlap.any(axis=0) & np.all(~overlap | (shape > 0.7), axis=0)
    return [d for d, drop in zip(detections, suppress) if not drop], int(suppress.sum())
