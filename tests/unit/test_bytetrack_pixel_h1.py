"""验证 Pixel H1 的资格、完整候选池与跨阶段行为。"""

from types import SimpleNamespace

import numpy as np
import pytest

from boxmot.trackers.bytetrack.basetrack import TrackState
from boxmot.trackers.bytetrack.bytetrack import ByteTrack


@pytest.mark.parametrize("enabled, high, recovered", [(True, True, True), (False, True, False), (True, False, True)])
def test_high_pixel_recovery(enabled, high, recovered):
    tracker = ByteTrack(pixel_high=high, pixel_h1=enabled, xywh_pakf=False, match_thresh=0.9)
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    first = tracker.update(np.array([[0, 0, 30, 30, 0.9, 0]]), image)
    # 纵向平移后 IoU 为 0.2，Pixel 为 0.04，仅原始 IoU 可通过。
    second = tracker.update(np.array([[0, 20, 30, 50, 0.9, 0]]), image)
    assert len(second) == int(recovered)
    if recovered:
        assert second[0, 4] == first[0, 4]
        assert len(tracker.active_tracks) == 1


@pytest.mark.parametrize("block", ["lost", "old", "row", "column", "pixel", "raw", None])
def test_h1_full_pool_uniqueness(block):
    tracker = ByteTrack(match_thresh=0.9, pixel_h1=True)
    tracker.frame_count = 4
    box = np.array([0., 0., 30., 30.])
    far = box + 100
    track = SimpleNamespace(xyxy=box, state=TrackState.Tracked, end_frame=3)
    if block == "lost":
        track.state = TrackState.Lost
    if block == "old":
        track.end_frame = 2
    # 已分配的端点仍能阻止另一个候选通过唯一性判断。
    other = SimpleNamespace(xyxy=box if block == "column" else far, state=TrackState.Lost)
    det = SimpleNamespace(xyxy=far if block == "raw" else box, conf=0.9)
    busy = SimpleNamespace(xyxy=box if block == "row" else far, conf=0.9)
    cost = np.ones((2, 2))
    if block == "pixel":
        cost[1, 1] = 0.9
    matches, rows, cols = tracker._recover_pixel_matches(
        [other, track], [busy, det], cost, np.array([[0, 0]]), [1], [1]
    )
    assert list(rows) == list(cols) == ([1] if block else [])
    assert matches.tolist() == ([[0, 0]] if block else [[0, 0], [1, 1]])
