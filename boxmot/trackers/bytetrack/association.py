"""ByteTrack 的联合关联 A：空间一致性和在线可靠度。"""

from typing import Sequence, TYPE_CHECKING

import numpy as np

from boxmot.utils.matching import iou_distance

if TYPE_CHECKING:
    from boxmot.trackers.bytetrack.bytetrack import STrack


def _log_spatial(tracks: Sequence["STrack"], detections: Sequence["STrack"]) -> np.ndarray:
    # 先投影轨迹，当前检测分数只在检测端使用。
    means, covariances = zip(*(
        t.kalman_filter.project(t.mean, t.covariance) for t in tracks
    ))
    cov = np.asarray(covariances)
    measured = np.asarray([d.xyah for d in detections])
    residual = measured[None, :, :] - np.asarray(means)[:, None, :]
    dx, dy, da, dh = np.moveaxis(residual, 2, 0)
    xx, yy, aa, hh = (cov[:, k, k, None] for k in range(4))
    ah = cov[:, 2, 3, None]
    center = dx**2 / np.maximum(xx, 1e-10) + dy**2 / np.maximum(yy, 1e-10)
    # S 的尺寸观测可能引入宽高比和高度的交叉协方差。
    shape = (hh * da**2 + aa * dh**2 - 2 * ah * da * dh) / np.maximum(
        aa * hh - ah * ah, 1e-12
    )
    return -np.log1p(center) - 0.5 * np.log1p(np.maximum(shape, 0.0))


def association_cost(
    tracks: Sequence["STrack"],
    detections: Sequence["STrack"],
    frame: int,
    track_thresh: float,
    similarity_floor: float,
) -> np.ndarray:
    """计算 O8 的 1 − 收益，三个关联阶段均以 1 为 LAP 代价上限。"""
    if not tracks or not detections:
        return np.empty((len(tracks), len(detections)))

    n = np.asarray([t.match_count for t in tracks])
    last = np.asarray([t.conf for t in tracks])
    history = np.asarray([t.mean_match_conf if t.match_count else t.conf for t in tracks])
    gap = np.asarray([frame - t.frame_id for t in tracks])
    scores = np.asarray([d.conf for d in detections])

    # 末次观测额外计一票，成熟轨迹受单次低分影响较小。
    maturity = n / (n + 1.0)
    reliability = maturity * history + (1.0 - maturity) * last
    log_floor = np.log(similarity_floor)
    track = 4.0 * np.log(np.maximum(reliability, 1e-9) / track_thresh)
    track -= 0.75 * log_floor * maturity
    track -= np.log(np.maximum(gap, 1))
    detection = 2.0 * np.log(np.maximum(scores, 1e-9) / track_thresh)

    # 行、列项只改变端点接纳收益，固定端点时不重复调整配对排序。
    gain = _log_spatial(tracks, detections) + track[:, None] + detection[None, :] - log_floor
    return np.where(iou_distance(tracks, detections) < 0.99, 1.0 - gain, 1e5)
