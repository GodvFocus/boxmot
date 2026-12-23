"""验证 MDRM 独立 XYAH motion 参考与主 PAKF 状态隔离。"""

import numpy as np

from boxmot.trackers.bytetrack.bytetrack import STrack
from boxmot.trackers.bytetrack.pakf import PAKalmanFilterXYWH
from boxmot.trackers.bytetrack.uav_matching import mdrm_cost


def _detection(x: float, confidence: float, det_index: int) -> np.ndarray:
    return np.asarray([x, 10.0, x + 20.0, 40.0, confidence, 0.0, det_index])


def test_mdrm_xyah_reference_uses_its_own_full_update_without_changing_pakf():
    pakf = PAKalmanFilterXYWH(split_scale=True)
    track = STrack(_detection(10.0, 0.8, 0), 20, use_xywh=True, mdrm_motion_xyah=True)
    control = STrack(_detection(10.0, 0.8, 0), 20, use_xywh=True, mdrm_motion_xyah=False)
    track.activate(pakf, 1)
    control.activate(PAKalmanFilterXYWH(split_scale=True), 1)

    low_detection = STrack(
        _detection(12.0, 0.3, 1), 20, use_xywh=True, mdrm_motion_xyah=True
    )
    expected_main_mean, expected_main_covariance = track.kalman_filter.update(
        track.mean.copy(), track.covariance.copy(), low_detection.xywh, low_detection.conf
    )
    expected_main_mean = expected_main_mean + 0.5 * (
        track.mean - expected_main_mean
    )
    expected_main_covariance = expected_main_covariance + 0.25 * (
        track.covariance - expected_main_covariance
    )
    expected_gate_mean, expected_gate_covariance = track.mdrm_gating_filter.update(
        track.mdrm_gating_mean.copy(),
        track.mdrm_gating_covariance.copy(),
        low_detection.xyah,
        low_detection.conf,
    )

    track.update(low_detection, 2, half_update=True)
    control.update(low_detection, 2, half_update=True)

    assert type(track.kalman_filter) is PAKalmanFilterXYWH
    assert type(track.mdrm_gating_filter).__name__ == "KalmanFilterXYAH"
    assert track.mdrm_gating_filter is not track.kalman_filter
    np.testing.assert_allclose(track.mean, expected_main_mean)
    np.testing.assert_allclose(track.covariance, expected_main_covariance)
    np.testing.assert_allclose(track.mean, control.mean)
    np.testing.assert_allclose(track.covariance, control.covariance)
    np.testing.assert_allclose(track.mdrm_gating_mean, expected_gate_mean)
    np.testing.assert_allclose(track.mdrm_gating_covariance, expected_gate_covariance)

    captured = {}
    original_gating_distance = track.mdrm_gating_filter.gating_distance

    def capture_gating_distance(mean, covariance, measurements):
        captured["mean"] = mean.copy()
        captured["covariance"] = covariance.copy()
        captured["measurements"] = measurements.copy()
        return original_gating_distance(mean, covariance, measurements)

    track.mdrm_gating_filter.gating_distance = capture_gating_distance
    mdrm_cost(
        [track],
        [low_detection],
        2,
        use_pixel=True,
        use_xywh=True,
        motion_xyah=True,
    )

    np.testing.assert_allclose(captured["mean"], track.mdrm_gating_mean)
    np.testing.assert_allclose(captured["covariance"], track.mdrm_gating_covariance)
    np.testing.assert_allclose(captured["measurements"], [low_detection.xyah])
