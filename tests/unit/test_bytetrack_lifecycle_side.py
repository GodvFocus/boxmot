"""冻结 L3 的触发条件与高分轮分配不变量。"""

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from boxmot.trackers.bytetrack import bytetrack as bt
from boxmot.trackers.bytetrack.basetrack import TrackState
from boxmot.trackers.bytetrack.lifecycle_side import LifecycleSide
from boxmot.trackers.tracker_zoo import create_tracker, get_tracker_config


def track(tid, x, state=TrackState.Tracked, score=0.8):
    return SimpleNamespace(id=tid, xyxy=np.array([x, 0, x + 10, 10.0]), state=state, conf=score)


def test_default_and_yaml_opt_in():
    assert bt.ByteTrack()._side is None
    tracker = create_tracker("bytetrack", per_class=False)
    assert not tracker.lifecycle_side and tracker._side is None

    cfg = yaml.safe_load(get_tracker_config("bytetrack").read_text(encoding="utf-8"))
    params = {key: value["default"] for key, value in cfg.items()}
    assert params["lifecycle_side"] is False
    params.pop("association_a")  # L3 使用旧版关联配置。
    params.update(motion_s=False, lifecycle_side=True, cmc_method="sof", xywh_pakf=True, pakf_s1=False)
    tracker = create_tracker("bytetrack", evolve_param_dict=params, per_class=False)
    assert tracker.lifecycle_side and isinstance(tracker._side, LifecycleSide)
    assert tracker.mdrm_history and tracker.low_half_update and tracker.cmc_method == "sof"


@pytest.mark.parametrize("enabled", [False, True])
def test_high_round_only(monkeypatch, enabled):
    tracker = bt.ByteTrack(lifecycle_side=enabled, track_thresh=0.6, match_thresh=0.9)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    dets = np.array([[1, 1, 11, 11, 0.9, 0], [30, 1, 40, 11, 0.9, 0]])
    active, lost = tracker.update(dets, image)[:, 4]
    tracker.update(dets[:1], image)
    original = bt.sa_siou_distance

    def competing(pool, boxes):
        if len(pool) == 2 and len(boxes) == 1:
            return np.array([[0.25], [0.2]])
        return original(pool, boxes)

    monkeypatch.setattr(bt, "sa_siou_distance", competing)
    result = tracker.update(np.array([[5, 1, 15, 11, 0.9, 0]]), image)
    assert result[:, 4].tolist() == [active if enabled else lost]
    assert [t.id for t in tracker.lost_stracks] == [lost if enabled else active]


@pytest.mark.parametrize(
    "x,score,cost,expected",
    [
        (0, 0.8, 0.3, 1),
        (10, 0.8, 0.3, 0),
        (20, 0.8, 0.3, 0),
        (0, 0.6, 0.3, 0),
        (0, 0.8, 0.36, 0),
        (0, 0.8, 0.91, 0),
    ],
)
def test_side_conditions_and_gap_history(x, score, cost, expected):
    side = LifecycleSide()
    l, a = track(1, 20, TrackState.Lost), track(2, 0, score=score)
    side.record(1, [a, l])
    side.record(3, [a])  # L3 允许跨中断共现。
    matches, free = side.reassign(
        4,
        None,
        [l, a],
        [track(0, x)],
        np.array([[0.2], [cost]]),
        np.array([[0, 0]]),
        np.array([1]),
        0.6,
        0.9,
    )
    assert matches.tolist() == [[expected, 0]]
    assert list(free) == [1 - expected]


def test_warp_and_competing_columns():
    side = LifecycleSide()
    a, b, c = track(1, 0), track(2, 20, TrackState.Lost), track(3, 30, TrackState.Lost)
    side.record(1, [a, b, c])
    warp = np.array([[1.0, 0, 30], [0.0, 1, 0]])
    side.reassign(2, warp, [], [], np.empty((0, 0)), np.empty((0, 2)), (), 0.6, 0.9)
    pairs = np.array([[1, 0], [2, 1]])
    result, free = side.reassign(
        3,
        warp,
        [a, b, c],
        [track(0, 60)] * 2,
        np.array([[0.3, 0.22], [0.2, 1], [1, 0.2]]),
        pairs,
        np.array([0]),
        0.6,
        0.9,
    )
    assert result.tolist() == [[1, 0], [0, 1]]
    assert list(free) == [2]
    assert pairs.tolist() == [[1, 0], [2, 1]]
    side.discard_inactive(set())
    assert not side.centers and not side.warps


def test_missing_cooccurrence_keeps_lap():
    side = LifecycleSide()
    a, l = track(1, 0), track(2, 20, TrackState.Lost)
    side.record(1, [l])
    side.record(2, [a])
    assert not side._supports_active(a, l, a.xyxy, 3)
