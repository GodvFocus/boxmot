"""L3 Side 只复核高分 LAP 已分配给 Lost 的检测。"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from boxmot.trackers.bytetrack.basetrack import TrackState

if TYPE_CHECKING:
    from boxmot.trackers.bytetrack.bytetrack import STrack


class LifecycleSide:
    def __init__(self) -> None:
        self.centers: dict[int, dict[int, np.ndarray]] = {}
        self.warps: OrderedDict[int, np.ndarray] = OrderedDict()

    def record(self, frame: int, tracks: list[STrack]) -> None:
        # 去重后才记录，预测框和未确认轨迹不构成共现。
        for track in tracks:
            box = track.xyxy
            self.centers.setdefault(track.id, {})[frame] = (box[:2] + box[2:]) / 2

    def discard_inactive(self, live_ids: set[int]) -> None:
        """释放已退出候选池的轨迹，仍可能重激活的历史保持完整。"""
        for track_id in self.centers.keys() - live_ids:
            del self.centers[track_id]
        if self.warps:
            oldest = min((next(iter(h)) for h in self.centers.values()), default=None)
            while self.warps:
                first = next(iter(self.warps))
                if oldest is not None and first > oldest:
                    break
                self.warps.popitem(last=False)

    def _map(self, point: np.ndarray, start: int, end: int) -> np.ndarray:
        if not self.warps:
            return point
        for frame in range(start + 1, end + 1):
            warp = self.warps.get(frame)
            if warp is not None:
                point = warp[:, :2] @ point + warp[:, 2]
        return point

    def _supports_active(self, active: STrack, lost: STrack, box: np.ndarray, frame: int) -> bool:
        a = self.centers.get(active.id)
        l = self.centers.get(lost.id)
        size = box[2:] - box[:2]
        if not a or not l or np.any(size <= 0):
            return False
        # 从最近输出向前找，保留跨重激活的共现关系。
        common = next((f for f in reversed(l) if f in a), None)
        if common is None:
            return False
        relative = self._map(a[common], common, frame) - self._map(l[common], common, frame)
        last_a, last_l = next(reversed(a)), next(reversed(l))
        midpoint = (self._map(a[last_a], last_a, frame) + self._map(l[last_l], last_l, frame)) / 2
        offset = (box[:2] + box[2:]) / 2 - midpoint
        return bool(np.dot(relative / size, offset / size) > 0)

    def reassign(
        self,
        frame: int,
        warp: np.ndarray | None,
        pool: list[STrack],
        detections: list[STrack],
        costs: np.ndarray,
        matches: np.ndarray,
        unmatched: np.ndarray | tuple[int, ...],
        track_thresh: float,
        match_thresh: float,
    ) -> tuple[np.ndarray, np.ndarray | tuple[int, ...]]:
        if warp is not None:
            self.warps[frame] = np.asarray(warp, dtype=np.float64).copy()
        if not len(unmatched) or not len(matches):
            return matches, unmatched

        proposals = []
        for pos, (i, j) in enumerate(matches):
            if pool[i].state != TrackState.Lost:
                continue
            k = min(unmatched, key=lambda row: (costs[row, j], pool[row].id))
            active = pool[k]
            gap = abs(costs[k, j] - costs[i, j])
            if (
                active.state == TrackState.Tracked
                and active.conf > track_thresh
                and costs[k, j] <= match_thresh
                and gap <= 0.15
                and self._supports_active(active, pool[i], detections[j].xyxy, frame)
            ):
                proposals.append((gap, pos, k))

        if not proposals:
            return matches, unmatched
        # 同一行只接手一次；检测列不变，释放的 Lost 不进入低分轮。
        free = set(unmatched)
        matches = matches.copy()
        for _, pos, k in sorted(proposals):
            if k in free:
                free.remove(k)
                free.add(matches[pos, 0])
                matches[pos, 0] = k
        return matches, np.asarray(sorted(free), dtype=int)
