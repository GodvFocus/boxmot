"""验证低分关联的历史边界、滤波增益及配置入口。"""

import numpy as np
import pytest

from boxmot.trackers.bytetrack.bytetrack import ByteTrack, STrack
from boxmot.trackers.bytetrack.pakf import PAKalmanFilterXYWH
from boxmot.trackers.bytetrack.uav_matching import mdrm_cost
from boxmot.trackers.tracker_zoo import create_tracker


def detection(score: float, x: float = 0.0) -> STrack:
    return STrack(np.array([x, 0, x + 20, 10, score, 0, 0]), max_obs=50)


def test_history_is_causal_and_resets_after_loss():
    track = detection(0.95)
    track.activate(PAKalmanFilterXYWH(), 1)
    candidates = [detection(0.4), detection(0.3, 1), detection(0.4, 100)]

    def penalty(frame: int) -> np.ndarray:
        original = mdrm_cost([track], candidates, frame)
        adjusted = mdrm_cost([track], candidates, frame, history_threshold=0.6)
        return adjusted - original

    np.testing.assert_allclose(penalty(2), 0)
    track.update(detection(0.3), 2)
    np.testing.assert_allclose(penalty(3), [[0.3, 0.3, 0]])
    track.update(detection(0.7), 3)
    np.testing.assert_allclose(penalty(4), [[0.1, 0.1, 0]])
    track.re_activate(detection(0.8), 8)
    assert track.match_count == 1
    assert track.mean_match_conf == pytest.approx(0.8)
    np.testing.assert_allclose(penalty(9), 0)


@pytest.mark.parametrize("half", [False, True])
def test_only_low_round_uses_half_gain(half):
    tracker = ByteTrack(track_thresh=0.6, low_half_update=half, cmc_method=None)
    image = np.zeros((60, 80, 3), dtype=np.uint8)

    def step(x: int, score: float):
        return tracker.update(np.array([[x, 0, x + 20, 10, score, 0]]), image)

    step(0, 0.95)
    track = tracker.active_tracks[0]
    kf = track.kalman_filter
    for x, score in enumerate([0.8, 0.4, 0.35, 0.9], start=1):
        m, p = kf.predict(track.mean, track.covariance, track.previous_iou)
        z, s = kf.project(m, p, score)
        gain = np.linalg.solve(s, p[:4, :]).T
        if half and score < 0.6:
            gain *= 0.5
        expected = m + gain @ (detection(score, x).xywh - z)
        # 独立使用 Joseph 形式，检查速度及交叉协方差是否同步更新。
        residual = np.eye(8) - gain @ np.eye(4, 8)
        cov = residual @ p @ residual.T + gain @ (s - p[:4, :4]) @ gain.T
        assert len(step(x, score)) == 1
        np.testing.assert_allclose(track.mean, expected, atol=1e-7)
        np.testing.assert_allclose(track.covariance, cov, atol=1e-7)
        assert track.conf == pytest.approx(score)
        assert track.match_count == x
    assert tracker.uav_stats["low_matches"] == 2


@pytest.mark.parametrize("enabled", [False, True])
def test_history_switch_controls_low_assignment(enabled):
    tracker = ByteTrack(track_thresh=0.6, mdrm_history=enabled, low_half_update=False)
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    for score in (0.95, 0.15, 0.4):
        result = tracker.update(np.array([[0, 0, 20, 10, score, 0]]), image)
    assert len(result) == (0 if enabled else 1)


def test_bytetrack_legacy_a23_h1():
    from boxmot.motion.kalman_filters.aabb.xyah_kf import KalmanFilterXYAH

    tracker = create_tracker("bytetrack", per_class=False, evolve_param_dict=dict(
        track_thresh=0.6, xywh_pakf=False, pixel_h1=True, pixel_low=True,
    ))
    assert tracker.cmc_method is None and tracker.cmc is None
    assert tracker.track_thresh == 0.6
    assert tracker.mdrm_history and tracker.low_half_update
    assert not tracker.xywh_pakf and isinstance(tracker.kalman_filter, KalmanFilterXYAH)
    assert tracker.pixel_h1 and tracker.pixel_high and tracker.pixel_low and tracker.pixel_unconfirmed
    assert tracker.mdrm_enabled and not tracker.mdrm_motion_xyah
    assert tracker.low_update_mode == "always"
    assert not tracker.output_bound and not tracker.lifecycle_side
