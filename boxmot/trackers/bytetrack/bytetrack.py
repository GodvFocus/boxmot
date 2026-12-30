# Mikel Broström 🔥 BoxMOT 🧾 AGPL-3.0 license

from collections import deque
from typing import Optional

import numpy as np

from boxmot.motion.cmc import get_cmc_method
from boxmot.motion.kalman_filters.aabb.xyah_kf import KalmanFilterXYAH
from boxmot.trackers.basetracker import BaseTracker
from boxmot.trackers.bytetrack.association import association_cost
from boxmot.trackers.bytetrack.basetrack import BaseTrack, TrackState
from boxmot.trackers.bytetrack.lifecycle_side import LifecycleSide
from boxmot.trackers.bytetrack.memory import MemoryFilter, size_noise
from boxmot.trackers.bytetrack.pakf import PAKalmanFilterXYWH
from boxmot.trackers.bytetrack.sa_siou import sa_siou_distance
from boxmot.trackers.bytetrack.uav_matching import mdrm_cost
from boxmot.utils.matching import fuse_score, iou_distance, linear_assignment
from boxmot.utils.ops import tlwh2xyah, xywh2tlwh, xywh2xyxy, xyxy2tlwh, xyxy2xywh


def _bound_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """按 Bound 实验的整数 LTWH 口径修正输出，返回图像内的 XYXY。"""
    # 先分别取整左上角和宽高，避免独立取整右下角改变原评估口径。
    ltwh = xyxy2tlwh(boxes).round()
    upper = np.array([width, height])
    lo = np.clip(ltwh[:, :2] - 2, 0, upper - 1)
    hi = np.clip(ltwh[:, :2] + ltwh[:, 2:], lo + 1, upper)
    return np.column_stack((lo, hi))


class STrack(BaseTrack):
    def __init__(
        self,
        det,
        max_obs,
        use_xywh: bool = True,
        mdrm_motion_xyah: bool = False,
        scale_measurement_noise: bool = True,
    ):
        # wait activate
        self.xywh = xyxy2xywh(det[0:4])  # (x1, y1, x2, y2) --> (xc, yc, w, h)
        self.tlwh = xywh2tlwh(self.xywh)  # (xc, yc, w, h) --> (t, l, w, h)
        self.xyah = tlwh2xyah(self.tlwh)  # (t, l, w, h) --> (xc, yc, a, h)
        self.use_xywh = bool(use_xywh)
        self.mdrm_motion_xyah = bool(mdrm_motion_xyah)
        self.scale_measurement_noise = scale_measurement_noise
        self.conf = det[4]
        self.cls = det[5]
        self.class_votes: Optional[dict[int, float]] = None
        self.det_ind = det[6]
        self.max_obs = max_obs
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        # 仅供 MDRM motion gating 的独立原生 XYAH 状态；不参与输出或主预测。
        self.mdrm_gating_filter = None
        self.mdrm_gating_mean, self.mdrm_gating_covariance = None, None
        self.is_activated = False
        self.tracklet_len = 0
        self.history_observations = deque([], maxlen=self.max_obs)
        self.previous_iou = None
        self.match_count = 0
        self.mean_match_conf = 0.0

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            # 丢失轨迹停止尺度或高度外推，保持原生 XYAH 的生命周期行为。
            if self.use_xywh:
                mean_state[6:8] = 0
            else:
                mean_state[7] = 0
        if self.use_xywh:
            self.mean, self.covariance = self.kalman_filter.predict(
                mean_state, self.covariance, self.previous_iou
            )
        else:
            self.mean, self.covariance = self.kalman_filter.predict(
                mean_state, self.covariance
            )

    @staticmethod
    def multi_predict(stracks):
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    if st.use_xywh:
                        multi_mean[i, 6:8] = 0
                    else:
                        multi_mean[i, 7] = 0
            kalman_filter = stracks[0].kalman_filter
            if stracks[0].use_xywh:
                multi_mean, multi_covariance = kalman_filter.multi_predict(
                    multi_mean, multi_covariance, [st.previous_iou for st in stracks]
                )
            else:
                multi_mean, multi_covariance = kalman_filter.multi_predict(
                    multi_mean, multi_covariance
                )
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                stracks[i].mean = mean
                stracks[i].covariance = cov
                track = stracks[i]
                if track.mdrm_motion_xyah and track.mdrm_gating_mean is not None:
                    gating_mean = track.mdrm_gating_mean.copy()
                    if track.state != TrackState.Tracked:
                        # 与原生 XYAH 生命周期一致，失配时停止高度外推。
                        gating_mean[7] = 0
                    (
                        track.mdrm_gating_mean,
                        track.mdrm_gating_covariance,
                    ) = track.mdrm_gating_filter.predict(
                        gating_mean, track.mdrm_gating_covariance
                    )

    @staticmethod
    def multi_gmc(stracks: list["STrack"], warp: np.ndarray) -> None:
        """中心随相机平移，速度和 S 的短时位移只应用线性部分。"""
        if not stracks:
            return

        rotation = np.asarray(warp[:2, :2], dtype=np.float64)
        translation = np.asarray(warp[:2, 2], dtype=np.float64)
        state_transform = np.eye(8, dtype=np.float64)
        state_transform[:2, :2] = rotation
        state_transform[4:6, 4:6] = rotation

        # 独立的 MDRM 参考始终是八维，主状态可额外包含两维位移。
        transform = state_transform
        if stracks[0].mean.size == 10:
            transform = np.eye(10, dtype=np.float64)
            transform[:8, :8] = state_transform
            transform[8:, 8:] = rotation

        for track in stracks:
            mean = track.mean.copy()
            mean[:2] = rotation @ mean[:2] + translation
            mean[4:6] = rotation @ mean[4:6]
            if mean.size == 10:
                mean[8:] = rotation @ mean[8:]
            track.mean = mean
            track.covariance = transform @ track.covariance @ transform.T
            if track.mdrm_motion_xyah and track.mdrm_gating_mean is not None:
                gating_mean = track.mdrm_gating_mean.copy()
                gating_mean[:2] = rotation @ gating_mean[:2] + translation
                gating_mean[4:6] = rotation @ gating_mean[4:6]
                track.mdrm_gating_mean = gating_mean
                track.mdrm_gating_covariance = (
                    state_transform
                    @ track.mdrm_gating_covariance
                    @ state_transform.T
                )

    def activate(self, kalman_filter, frame_id, *, association_a: bool = False):
        """仅为启用 A 的新轨迹分配类别历史，候选检测不持有票数。"""
        self.class_votes = {int(self.cls): float(self.conf)} if association_a else None
        self.kalman_filter = kalman_filter
        self.id = self.next_id()
        measurement = self.xywh if self.use_xywh else self.xyah
        self.mean, self.covariance = self.kalman_filter.initiate(measurement)
        if self.mdrm_motion_xyah:
            self.mdrm_gating_filter = KalmanFilterXYAH()
            self.mdrm_gating_mean, self.mdrm_gating_covariance = (
                self.mdrm_gating_filter.initiate(self.xyah)
            )

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        # self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def _record_match(self, new_track: "STrack") -> None:
        """分配完成后记一次票。类别随 ID 保留，置信度均值按连续段累计。"""
        if self.class_votes is not None:
            label = int(new_track.cls)
            self.class_votes[label] = self.class_votes.get(label, 0.0) + float(new_track.conf)
        raw_iou = 1.0 - iou_distance([self], [new_track])[0, 0]
        self.previous_iou = float(np.clip(raw_iou, 0.0, 1.0))
        n = self.match_count
        self.mean_match_conf = (self.mean_match_conf * n + float(new_track.conf)) / (n + 1)
        self.match_count = n + 1

    def re_activate(self, new_track, frame_id, new_id=False):
        # 丢失期间的断点将历史分段，重激活观测是新段的首次匹配。
        self.match_count = 0
        if new_id and self.class_votes is not None:
            self.class_votes.clear()
        self._record_match(new_track)
        measurement = new_track.xywh if self.use_xywh else new_track.xyah
        confidence = new_track.conf if self.scale_measurement_noise else 0.0
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, measurement, confidence
        )
        if self.mdrm_motion_xyah:
            self.mdrm_gating_mean, self.mdrm_gating_covariance = (
                self.mdrm_gating_filter.update(
                    self.mdrm_gating_mean,
                    self.mdrm_gating_covariance,
                    new_track.xyah,
                    new_track.conf,
                )
            )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.id = self.next_id()
        self.conf = new_track.conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind

    def update(self, new_track: "STrack", frame_id: int, *, half_update: bool = False, extra_size_noise: Optional[np.ndarray] = None) -> None:
        """由关联轮次选择是否减半修正，保留真实检测分数和匹配历史。"""
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.history_observations.append(self.xyxy)

        self._record_match(new_track)
        measurement = new_track.xywh if self.use_xywh else new_track.xyah
        confidence = new_track.conf if self.scale_measurement_noise else 0.0
        if extra_size_noise is None:
            mean, covariance = self.kalman_filter.update(
                self.mean, self.covariance, measurement, confidence
            )
        else:
            mean, covariance = self.kalman_filter.update_size(
                self.mean, self.covariance, measurement, confidence, extra_size_noise
            )
        if half_update:
            # 对 K/2 展开 Joseph 公式，需补回先验与后验协方差之差的四分之一。
            mean = mean + 0.5 * (self.mean - mean)
            covariance = covariance + 0.25 * (self.covariance - covariance)
        self.mean, self.covariance = mean, covariance
        if self.mdrm_motion_xyah:
            # gating 参考使用原生 XYAH 的完整更新，避免 PAKF 的 Half/S1 反馈进入距离。
            self.mdrm_gating_mean, self.mdrm_gating_covariance = (
                self.mdrm_gating_filter.update(
                    self.mdrm_gating_mean,
                    self.mdrm_gating_covariance,
                    new_track.xyah,
                    new_track.conf,
                )
            )
        self.state = TrackState.Tracked
        self.is_activated = True

        self.conf = new_track.conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind

    @property
    def xyxy(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        if self.mean is None:
            ret = self.xywh.copy()  # (xc, yc, w, h)
        else:
            ret = self.mean[:4].copy()
            if not self.use_xywh:
                # 原生 XYAH 状态中的第三项是宽高比，输出前还原成宽度。
                ret[2] *= ret[3]
        ret = xywh2xyxy(ret)
        return ret


class ByteTrack(BaseTracker):
    """
    Initialize the ByteTrack tracker with various parameters.

    Parameters:
    - det_thresh：显式 S/A 配置按 track_thresh + 0.1 建轨，历史配置沿用 track_thresh。
    - max_age (int): Maximum age (in frames) of a track before it is considered lost.
    - max_obs (int): Maximum number of historical observations stored for each track. Always greater than max_age by minimum 5.
    - min_hits (int): Minimum number of detection hits before a track is considered confirmed.
    - iou_threshold (float): IOU threshold for determining match between detection and tracks.
    - per_class (bool): Enables class-separated tracking.
    - nr_classes (int): Total number of object classes that the tracker will handle (for per_class=True).
    - asso_func (str): Algorithm name used for data association between detections and tracks.
    - is_obb (bool): Work with Oriented Bounding Boxes (OBB) instead of standard axis-aligned bounding boxes.
    
    ByteTrack-specific parameters:
    - min_conf (float): Threshold for detection confidence. Detections below this threshold are discarded.
    - track_thresh (float): Threshold for detection confidence. Detections above this threshold are considered for tracking in the first association round.
    - match_thresh (float): Threshold for the matching step in data association. Controls the maximum distance allowed between tracklets and detections for a match.
    - track_buffer (int): Number of frames to keep a track alive after it was last detected.
    - frame_rate (int): Frame rate of the video being processed. Used to scale the track buffer size.
    - cmc_method (Optional[str]): 相机运动补偿方法；None 表示关闭。
    - mdrm_history (bool): 根据连续匹配的历史分数均值增加低分关联代价。
    - low_half_update (bool): 低分关联成功后将八维状态修正量减半。
    - low_update_mode (str): 低分更新策略，可选 always、never、conditional。
    - lifecycle_side (bool): 按最近共现的相对位置复核高分轮 Lost 重激活，默认关闭。
    - association_a (bool): 开启联合关联 A，关闭使用 IoU，未指定时兼容旧配置。
    - motion_s (bool): 启用十维短时运动记忆及边缘尺寸观测。
    - pakf_s1 (bool): 仅历史 XYWH PAKF 使用，分开调节中心和宽高测量噪声，默认开启。
    - xywh_pakf (bool): 使用 XYWH + PAKF 状态；关闭时恢复原生 XYAH KF。
    - pixel_geometry (bool): 三轮关联使用 Pixel 几何；关闭时使用原始 IoU。
    - pixel_high (Optional[bool]): 高分关联是否使用 Pixel；None 时回退到 pixel_geometry。
    - pixel_h1 (bool): 高分 Pixel 分配后补回双向唯一的活跃轨迹匹配。
    - pixel_low (Optional[bool]): 低分 MDRM 关联是否使用 Pixel。默认关闭，需显式标定后开启。
    - pixel_unconfirmed (Optional[bool]): 未确认轨迹关联是否使用 Pixel；None 时回退到 pixel_geometry。
    - mdrm_enabled (bool): 开启低分 MDRM 融合；关闭时使用 1-G 和常规更新。
    - mdrm_motion_xyah (bool): 仅用独立原生 XYAH 状态计算 MDRM motion gating。
    - output_bound (bool): 按整数 LTWH 修正并裁切输出框，默认关闭。
    
    Attributes:
    - frame_count (int): Counter for the frames processed.
    - active_tracks (list): List to hold active tracks.
    - lost_stracks (list[STrack]): List of lost tracks.
    - removed_stracks (list[STrack]): List of removed tracks.
    - buffer_size (int): Size of the track buffer based on frame rate.
    - max_time_lost (int): Maximum time a track can be lost.
    - kalman_filter: 按配置选择的 XYAH、短时记忆或历史 XYWH PAKF 滤波器。
    """

    def __init__(
        self,
        # ByteTrack-specific parameters
        min_conf: float = 0.1,
        track_thresh: float = 0.45,
        match_thresh: float = 0.8,
        track_buffer: int = 25,
        frame_rate: int = 30,
        cmc_method: Optional[str] = None,
        mdrm_history: bool = True,
        low_half_update: bool = True,
        low_update_mode: Optional[str] = None,
        lifecycle_side: bool = False,
        pakf_s1: bool = True,
        xywh_pakf: Optional[bool] = None,
        pixel_geometry: bool = True,
        pixel_high: Optional[bool] = None,
        pixel_low: Optional[bool] = False,
        pixel_unconfirmed: Optional[bool] = None,
        mdrm_enabled: bool = True,
        mdrm_motion_xyah: bool = False,
        output_bound: bool = False,
        pixel_h1: bool = False,
        motion_s: bool = False,
        association_a: Optional[bool] = None,
        **kwargs  # BaseTracker parameters
    ):
        # 未指定 A 的历史配置沿用原构造默认值。显式 S/A 模式只走对应的两条关联路径。
        if xywh_pakf is None:
            xywh_pakf = association_a is None
        if association_a is not None:
            pixel_geometry = pixel_high = pixel_low = pixel_unconfirmed = pixel_h1 = False
            mdrm_enabled = mdrm_motion_xyah = mdrm_history = low_half_update = False
            low_update_mode = "never"
        if association_a:
            if xywh_pakf or lifecycle_side:
                raise ValueError("association_a 需要 XYAH 观测且关闭 lifecycle_side")
            if not (0 < track_thresh <= 1 and 0 <= match_thresh < 1):
                raise ValueError("association_a 需要 0 < track_thresh <= 1 且 0 <= match_thresh < 1")
        # 在基类记录参数前派生建轨门限，避免日志与实际行为不一致。
        kwargs["det_thresh"] = track_thresh if association_a is None else track_thresh + 0.1
        init_args = {k: v for k, v in locals().items() if k not in ('self', 'kwargs')}
        super().__init__(**init_args, _tracker_name='ByteTrack', **kwargs)
        
        # Track lifecycle parameters
        self.frame_id = 0
        self.track_buffer = track_buffer
        self.buffer_size = int(frame_rate / 30.0 * track_buffer)
        self.max_time_lost = self.buffer_size

        # Detection thresholds
        self.min_conf = min_conf
        self.mdrm_history = mdrm_history
        self.low_half_update = low_half_update
        if low_update_mode is None:
            low_update_mode = "always" if low_half_update else "never"
        if low_update_mode not in {"always", "never", "conditional"}:
            raise ValueError("low_update_mode must be always, never, or conditional")
        self.low_update_mode = low_update_mode
        self.lifecycle_side = lifecycle_side
        self.pakf_s1 = pakf_s1
        self.xywh_pakf = bool(xywh_pakf)
        self.pixel_geometry = bool(pixel_geometry)
        # 阶段开关未提供时沿用原来的全局开关，保持旧配置行为不变。
        # Pixel 几何与 MDRM 低分代价不是同一个接口。高分和未确认阶段
        # 可继承总开关，低分阶段必须显式启用，避免把未经标定的
        # SA-SIoU 直接接入 MDRM 的 motion/shape 融合和固定硬门限。
        self.pixel_high = self.pixel_geometry if pixel_high is None else bool(pixel_high)
        self.pixel_h1 = pixel_h1
        self.pixel_low = bool(pixel_low)
        self.pixel_unconfirmed = (
            self.pixel_geometry if pixel_unconfirmed is None else bool(pixel_unconfirmed)
        )
        self.mdrm_enabled = bool(mdrm_enabled)
        self.mdrm_motion_xyah = bool(mdrm_motion_xyah)
        self.output_bound = output_bound
        self._side = LifecycleSide() if lifecycle_side else None
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh

        # 正式 S/A 四组沿用原版固定观测噪声，旧配置保留置信度更新。
        self.scale_measurement_noise = association_a is None or self.xywh_pakf
        self.association_a = bool(association_a)
        self.motion_s = motion_s
        if motion_s:
            if self.xywh_pakf or (cmc_method is not None and cmc_method.strip().lower() != "sof"):
                raise ValueError("motion_s 需要 xywh_pakf=False，cmc_method 仅支持 None 或 sof")
            self.kalman_filter = MemoryFilter()
        elif self.xywh_pakf:
            self.kalman_filter = PAKalmanFilterXYWH(split_scale=pakf_s1)
        else:
            self.kalman_filter = KalmanFilterXYAH()
        
        self.active_tracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]
        self.uav_stats = {"frames": 0, "high_matches": 0, "low_matches": 0, "dsi_first": 0, "dsi_second": 0}
        self.cmc_method = cmc_method
        cmc_cls = get_cmc_method(cmc_method)
        self.cmc = None if cmc_cls is None else cmc_cls()

    def _low_half_update(self, cost: float, confidence: float) -> bool:
        """仅对不可靠的低分匹配减小状态修正，避免重复抑制可靠观测。"""
        if self.low_update_mode == "never":
            return False
        if self.low_update_mode == "always":
            return True
        # MDRM cost 已包含几何、运动、形状和历史惩罚。条件模式只让
        # 边界低分匹配保守更新，可靠低分匹配使用完整 Kalman 更新。
        reliable = float(confidence) >= 0.45 and float(cost) <= 0.35
        return not reliable

    def _assign(self, tracks, detections, stage):
        """统一三阶段分配，保留原配置的分数融合和门限。"""
        limit, floor, pixel = {
            "high": (self.match_thresh, 1.0 - self.match_thresh, self.pixel_high),
            "low": (0.5, 0.5, self.pixel_low),
            "unconfirmed": (0.7, 0.3, self.pixel_unconfirmed),
        }[stage]
        if self.association_a:
            costs = association_cost(
                tracks, detections, self.frame_count, self.track_thresh, floor,
            )
            limit = 1.0
        elif stage == "low" and self.mdrm_enabled:
            costs = mdrm_cost(
                tracks, detections, self.frame_count,
                history_threshold=self.track_thresh if self.mdrm_history else None,
                use_pixel=self.pixel_low,
                use_xywh=self.xywh_pakf,
                motion_xyah=self.mdrm_motion_xyah,
            )
        else:
            costs = self._association_distance(tracks, detections, use_pixel=pixel)
            if stage != "low":
                costs = fuse_score(costs, detections)
        return costs, linear_assignment(costs, thresh=limit)

    def _association_distance(
        self, tracks, detections, *, use_pixel: Optional[bool] = None
    ):
        """返回指定关联阶段的几何代价。"""
        pixel_enabled = self.pixel_geometry if use_pixel is None else use_pixel
        if pixel_enabled:
            return sa_siou_distance(tracks, detections)
        return iou_distance(tracks, detections)

    def _recover_pixel_matches(
        self, tracks, detections, pixel_cost, matches, unmatched_tracks, unmatched_dets
    ):
        """H1 只追加空闲端点间的匹配，保留首次分配及剩余端点顺序。"""
        recent = [
            i for i in unmatched_tracks
            if tracks[i].state == TrackState.Tracked
            and tracks[i].end_frame == self.frame_count - 1
        ]
        if not recent or not len(unmatched_dets):
            return matches, unmatched_tracks, unmatched_dets

        # 已匹配轨迹和 Lost 也可能形成竞争，唯一性必须在原始全池判断。
        raw_iou = 1.0 - iou_distance(tracks, detections)
        scores = np.asarray([det.conf for det in detections], dtype=np.float64)
        feasible = 1.0 - raw_iou * scores[None, :] <= self.match_thresh
        unique = feasible & (feasible.sum(axis=1, keepdims=True) == 1)
        unique &= feasible.sum(axis=0, keepdims=True) == 1
        unique &= pixel_cost > self.match_thresh
        rows, cols = np.nonzero(unique[np.ix_(recent, unmatched_dets)])
        if not rows.size:
            return matches, unmatched_tracks, unmatched_dets

        added = np.column_stack((np.asarray(recent)[rows], np.asarray(unmatched_dets)[cols]))
        return (
            np.vstack((np.asarray(matches, dtype=int).reshape(-1, 2), added)),
            np.asarray(unmatched_tracks)[~np.isin(unmatched_tracks, added[:, 0])],
            np.delete(unmatched_dets, cols),
        )

    @BaseTracker.setup_decorator
    @BaseTracker.per_class_decorator
    def update(
        self, dets: np.ndarray, img: np.ndarray = None, embs: np.ndarray = None
    ) -> np.ndarray:

        self.check_inputs(dets, img)

        dets = np.hstack([dets, np.arange(len(dets)).reshape(-1, 1)])
        self.frame_count += 1
        self.uav_stats["frames"] += 1
        warp = (
            self.cmc.apply(img, dets)
            if self.cmc is not None and img is not None
            else None
        )
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []
        confs = dets[:, 4]

        remain_inds = confs > self.track_thresh

        inds_low = confs > self.min_conf
        inds_high = confs < self.track_thresh
        inds_second = np.logical_and(inds_low, inds_high)

        dets_second = dets[inds_second]
        dets = dets[remain_inds]

        if len(dets) > 0:
            """Detections"""
            detections = [
                STrack(
                    det,
                    max_obs=self.max_obs,
                    use_xywh=self.xywh_pakf,
                    mdrm_motion_xyah=self.mdrm_motion_xyah,
                    scale_measurement_noise=self.scale_measurement_noise,
                )
                for det in dets
            ]
        else:
            detections = []

        """ Add newly detected tracklets to tracked_stracks"""
        unconfirmed = []
        tracked_stracks = []  # type: list[STrack]
        for track in self.active_tracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        """ Step 2: First association, with high conf detection boxes"""
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        # Predict the current location with KF
        STrack.multi_predict(strack_pool)
        if warp is not None:
            STrack.multi_gmc(strack_pool, warp)
            STrack.multi_gmc(unconfirmed, warp)
        dists, (matches, u_track, u_detection) = self._assign(strack_pool, detections, "high")
        if self.pixel_high and self.pixel_h1:
            matches, u_track, u_detection = self._recover_pixel_matches(
                strack_pool, detections, dists, matches, u_track, u_detection
            )
        if self._side is not None:
            matches, u_track = self._side.reassign(
                self.frame_count, warp, strack_pool, detections, dists,
                matches, u_track, self.track_thresh, self.match_thresh,
            )

        # 首轮全部高分框参与覆盖估计，包含未分配的邻框。
        if self.motion_s:
            high_boxes = np.asarray([d.xyxy for d in detections], dtype=np.float64)
        self.uav_stats["high_matches"] += len(matches)
        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            if track.state == TrackState.Tracked:
                if self.motion_s and track.is_activated:
                    extra = size_noise(track.xyxy, high_boxes[idet], track.mean[3], high_boxes, idet)
                    track.update(det, self.frame_count, extra_size_noise=extra)
                else:
                    track.update(det, self.frame_count)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_count, new_id=False)
                refind_stracks.append(track)

        """ Step 3: Second association, with low conf detection boxes"""
        # association the untrack to the low conf detections
        if len(dets_second) > 0:
            """Detections"""
            detections_second = [
                STrack(
                    det_second,
                    max_obs=self.max_obs,
                    use_xywh=self.xywh_pakf,
                    mdrm_motion_xyah=self.mdrm_motion_xyah,
                    scale_measurement_noise=self.scale_measurement_noise,
                )
                for det_second in dets_second
            ]
        else:
            detections_second = []
        r_tracked_stracks = [
            strack_pool[i]
            for i in u_track
            if strack_pool[i].state == TrackState.Tracked
        ]
        dists, (matches, u_track, u_detection_second) = self._assign(
            r_tracked_stracks, detections_second, "low"
        )
        self.uav_stats["low_matches"] += len(matches)
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(
                    det,
                    self.frame_count,
                    half_update=(
                        self._low_half_update(dists[itracked, idet], det.conf)
                        if self.mdrm_enabled
                        else False
                    ),
                )
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_count, new_id=False)
                refind_stracks.append(track)

        for it in u_track:
            track = r_tracked_stracks[it]
            if not track.state == TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        """Deal with unconfirmed tracks, usually tracks with only one beginning frame"""
        detections = [detections[i] for i in u_detection]
        _, (matches, u_unconfirmed, u_detection) = self._assign(
            unconfirmed, detections, "unconfirmed"
        )
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_count)
            activated_stracks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # 输入分数经过 float32 转换，门限使用相同精度，避免误拒边界值。
        new_track_thresh = np.float32(self.det_thresh)
        for i in u_detection:
            track = detections[i]
            if track.conf < new_track_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_count, association_a=self.association_a)
            activated_stracks.append(track)
        """ Step 5: Update state"""
        for track in self.lost_stracks:
            if self.frame_count - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.active_tracks = [
            t for t in self.active_tracks if t.state == TrackState.Tracked
        ]
        self.active_tracks = joint_stracks(self.active_tracks, activated_stracks)
        self.active_tracks = joint_stracks(self.active_tracks, refind_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.active_tracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        self.active_tracks, self.lost_stracks = remove_duplicate_stracks(
            self.active_tracks, self.lost_stracks
        )
        # get confs of lost tracks
        output_stracks = [track for track in self.active_tracks if track.is_activated]
        if self._side is not None:
            self._side.record(self.frame_count, output_stracks)
            live_ids = {t.id for t in self.active_tracks + self.lost_stracks}
            if self.per_class:
                for tracks in self.per_class_active_tracks.values():
                    live_ids.update(t.id for t in tracks)
            self._side.discard_inactive(live_ids)
        outputs = []
        for t in output_stracks:
            output = []
            output.extend(t.xyxy)
            output.append(t.id)
            output.append(t.conf)
            # 保留原始检测类别供内部使用；平票时字典顺序优先最早观测的类别。
            output.append(max(t.class_votes, key=t.class_votes.get) if t.class_votes else t.cls)
            output.append(t.det_ind)
            outputs.append(output)
        outputs = np.asarray(outputs)
        if self.output_bound and outputs.size:
            # 仅修改返回数组，下一帧预测和关联仍使用未取整的轨迹状态。
            outputs[:, :4] = _bound_boxes(outputs[:, :4], img.shape[1], img.shape[0])
        return outputs


# id, class_id, conf


def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[t.id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[t.id] = t
    for t in tlistb:
        tid = t.id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb):
    pdist = iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if i not in dupa]
    resb = [t for i, t in enumerate(stracksb) if i not in dupb]
    return resa, resb
