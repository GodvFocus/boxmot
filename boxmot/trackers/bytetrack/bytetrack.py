# Mikel Broström 🔥 BoxMOT 🧾 AGPL-3.0 license

from collections import deque
from typing import Optional

import numpy as np

from boxmot.motion.cmc import get_cmc_method
from boxmot.motion.kalman_filters.aabb.xyah_kf import KalmanFilterXYAH
from boxmot.trackers.basetracker import BaseTracker
from boxmot.trackers.bytetrack.association import association_cost
from boxmot.trackers.bytetrack.basetrack import BaseTrack, TrackState
from boxmot.trackers.bytetrack.memory import MemoryFilter, size_noise
from boxmot.utils.matching import fuse_score, iou_distance, linear_assignment
from boxmot.utils.ops import tlwh2xyah, xywh2tlwh, xywh2xyxy, xyxy2xywh


class STrack(BaseTrack):
    def __init__(self, det, max_obs):
        self.xywh = xyxy2xywh(det[0:4])
        self.xyah = tlwh2xyah(xywh2tlwh(self.xywh))
        self.conf = det[4]
        self.cls = det[5]
        self.class_votes: Optional[dict[int, float]] = None
        self.det_ind = det[6]
        self.max_obs = max_obs
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False
        self.tracklet_len = 0
        self.history_observations = deque([], maxlen=self.max_obs)
        self.match_count = 0
        self.mean_match_conf = 0.0

    def predict(self):
        self.multi_predict([self])

    @staticmethod
    def multi_predict(stracks):
        if not stracks:
            return
        means = np.asarray([st.mean for st in stracks])
        covariances = np.asarray([st.covariance for st in stracks])
        for i, track in enumerate(stracks):
            if track.state != TrackState.Tracked:
                # 失配期间停止高度外推。
                means[i, 7] = 0
        means, covariances = stracks[0].kalman_filter.multi_predict(means, covariances)
        for track, mean, covariance in zip(stracks, means, covariances):
            track.mean, track.covariance = mean, covariance

    @staticmethod
    def multi_gmc(stracks: list["STrack"], warp: np.ndarray) -> None:
        """中心随相机平移，速度和 S 的短时位移只应用线性部分。"""
        if not stracks:
            return

        rotation = np.asarray(warp[:2, :2], dtype=np.float64)
        translation = np.asarray(warp[:2, 2], dtype=np.float64)
        transform = np.eye(stracks[0].mean.size, dtype=np.float64)
        transform[:2, :2] = rotation
        transform[4:6, 4:6] = rotation
        if transform.shape[0] == 10:
            transform[8:, 8:] = rotation

        for track in stracks:
            mean = track.mean.copy()
            mean[:2] = rotation @ mean[:2] + translation
            mean[4:6] = rotation @ mean[4:6]
            if mean.size == 10:
                mean[8:] = rotation @ mean[8:]
            track.mean = mean
            track.covariance = transform @ track.covariance @ transform.T

    def activate(self, kalman_filter, frame_id, *, association_a: bool = False):
        """仅为启用 A 的新轨迹分配类别历史，候选检测不持有票数。"""
        self.class_votes = {int(self.cls): float(self.conf)} if association_a else None
        self.kalman_filter = kalman_filter
        self.id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self.xyah)
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def _record_match(self, new_track: "STrack") -> None:
        """分配完成后记一次票。类别随 ID 保留，置信度均值按连续段累计。"""
        if self.class_votes is not None:
            label = int(new_track.cls)
            self.class_votes[label] = self.class_votes.get(label, 0.0) + float(new_track.conf)
        n = self.match_count
        self.mean_match_conf = (self.mean_match_conf * n + float(new_track.conf)) / (n + 1)
        self.match_count = n + 1

    def re_activate(self, new_track, frame_id, new_id=False):
        # 丢失期间的断点将历史分段，重激活观测是新段的首次匹配。
        self.match_count = 0
        if new_id and self.class_votes is not None:
            self.class_votes.clear()
        self._record_match(new_track)
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xyah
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

    def update(
        self, new_track: "STrack", frame_id: int, *, extra_size_noise: Optional[np.ndarray] = None
    ) -> None:
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.history_observations.append(self.xyxy)
        self._record_match(new_track)
        # 分数用于关联和类别投票，滤波更新保持基础观测噪声。
        if extra_size_noise is None:
            self.mean, self.covariance = self.kalman_filter.update(
                self.mean, self.covariance, new_track.xyah
            )
        else:
            self.mean, self.covariance = self.kalman_filter.update_size(
                self.mean, self.covariance, new_track.xyah, 0.0, extra_size_noise
            )
        self.state = TrackState.Tracked
        self.is_activated = True
        self.conf = new_track.conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind

    @property
    def xyxy(self):
        if self.mean is None:
            return xywh2xyxy(self.xywh.copy())
        box = self.mean[:4].copy()
        box[2] *= box[3]
        return xywh2xyxy(box)


class ByteTrack(BaseTracker):
    """默认使用 SA07 与原生 SOF，构造参数与正式 YAML 一致。

    参数说明
        min_conf: 低分检测下限。
        track_thresh: 高分关联门限，新建轨迹门限为该值加 0.1。
        match_thresh: 首轮匹配代价上限。
        track_buffer: 30 FPS 下保留丢失轨迹的帧数。
        frame_rate: 视频帧率，用于换算保留时长。
        cmc_method: 相机运动补偿方法，默认使用 sof，None 关闭补偿。
        motion_s: 启用短时位移和边缘尺寸观测，关闭后使用八维 XYAH。
        association_a: 启用三轮联合关联，关闭后使用 IoU。
    """

    def __init__(
        self,
        min_conf: float = 0.1,
        track_thresh: float = 0.6,
        match_thresh: float = 0.9,
        track_buffer: int = 30,
        frame_rate: int = 30,
        cmc_method: Optional[str] = "sof",
        *,
        motion_s: bool = True,
        association_a: bool = True,
        max_age: int = 30,
        max_obs: int = 50,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        per_class: bool = False,
        nr_classes: int = 80,
        asso_func: str = "iou",
        is_obb: bool = False,
    ):
        if not isinstance(association_a, bool) or not isinstance(motion_s, bool):
            raise ValueError("association_a 和 motion_s 必须为布尔值")
        if association_a and not (0 < track_thresh <= 1 and 0 <= match_thresh < 1):
            raise ValueError("association_a 需要 0 < track_thresh <= 1 且 0 <= match_thresh < 1")
        if motion_s and cmc_method is not None and cmc_method.strip().lower() != "sof":
            raise ValueError("motion_s 仅支持 cmc_method=None 或 sof")

        # 日志和实际建轨筛选使用同一门限。
        init_args = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__(det_thresh=track_thresh + 0.1, _tracker_name="ByteTrack", **init_args)
        self.track_buffer = track_buffer
        self.frame_rate = frame_rate
        self.buffer_size = int(frame_rate / 30.0 * track_buffer)
        self.max_time_lost = self.buffer_size
        self.min_conf = min_conf
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.association_a = association_a
        self.motion_s = motion_s
        self.kalman_filter = MemoryFilter() if motion_s else KalmanFilterXYAH()
        self.lost_stracks: list[STrack] = []
        self.removed_stracks: list[STrack] = []
        self.uav_stats = {"frames": 0, "high_matches": 0, "low_matches": 0}
        self.cmc_method = cmc_method
        cmc_cls = get_cmc_method(cmc_method)
        self.cmc = None if cmc_cls is None else cmc_cls()

    def _assign(self, tracks, detections, stage):
        """三轮共用同一关联策略，按阶段选择接纳门限。"""
        limit, floor = {
            "high": (self.match_thresh, 1.0 - self.match_thresh),
            "low": (0.5, 0.5),
            "unconfirmed": (0.7, 0.3),
        }[stage]
        if self.association_a:
            costs = association_cost(
                tracks, detections, self.frame_count, self.track_thresh, floor,
            )
            limit = 1.0
        else:
            costs = iou_distance(tracks, detections)
            if stage != "low":
                costs = fuse_score(costs, detections)
        return linear_assignment(costs, thresh=limit)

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

        detections = [STrack(det, self.max_obs) for det in dets]
        unconfirmed = []
        tracked_stracks = []  # type: list[STrack]
        for track in self.active_tracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        # 首轮允许丢失轨迹重新激活。
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        STrack.multi_predict(strack_pool)
        if warp is not None:
            STrack.multi_gmc(strack_pool, warp)
            STrack.multi_gmc(unconfirmed, warp)
        matches, u_track, u_detection = self._assign(strack_pool, detections, "high")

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

        # 低分检测只续接首轮未匹配的活跃轨迹。
        detections_second = [STrack(det, self.max_obs) for det in dets_second]
        r_tracked_stracks = [
            strack_pool[i]
            for i in u_track
            if strack_pool[i].state == TrackState.Tracked
        ]
        matches, u_track, _ = self._assign(r_tracked_stracks, detections_second, "low")
        self.uav_stats["low_matches"] += len(matches)
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            track.update(detections_second[idet], self.frame_count)
            activated_stracks.append(track)

        for it in u_track:
            track = r_tracked_stracks[it]
            track.mark_lost()
            lost_stracks.append(track)

        # 剩余高分框用于确认上一帧的新轨迹。
        detections = [detections[i] for i in u_detection]
        matches, u_unconfirmed, u_detection = self._assign(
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
        output_stracks = [track for track in self.active_tracks if track.is_activated]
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
        return np.asarray(outputs)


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
