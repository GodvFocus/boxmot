"""S 的状态传播、边缘观测和关联开关。"""
import numpy as np
import pytest

from boxmot.motion.kalman_filters.aabb.xyah_kf import KalmanFilterXYAH
from boxmot.trackers.bytetrack.bytetrack import ByteTrack, STrack
from boxmot.trackers.bytetrack.memory import MemoryFilter, size_noise
from boxmot.trackers.tracker_zoo import create_tracker


def test_first_prediction_and_short_memory():
    k = MemoryFilter()
    base = KalmanFilterXYAH()
    z = np.array([30., 40., .5, 20.])
    m, p = k.predict(*k.initiate(z))
    x, c = base.predict(*base.initiate(z))
    np.testing.assert_allclose(m[:8], x)
    np.testing.assert_allclose(p[:8, :8], c)
    # 初始位移方差传播贡献 0.25，共享噪声贡献 0.75。
    assert p[0, 8] == pytest.approx(1.0)
    z[0] += 3
    m, p = k.update(m, p, z, .8)
    assert m[8] > 0
    a, b = k.multi_predict(m[None], p[None])
    assert a[0, 0] == pytest.approx(m[0] + m[4] + .5*m[8])
    assert np.linalg.eigvalsh(b[0]).min() > 0


def test_edge_union_and_size_only():
    boxes = np.array([[0., 1., 10., 21.], [0., 0., 4., 3.], [2., 0., 5., 3.]])
    assert size_noise(boxes[0], boxes[0], 20., boxes, 0) is None
    extra = size_noise([0., 0., 10., 21.], boxes[0], 20., boxes, 0)
    # 上边覆盖并集为一半，重复覆盖部分只计一次。
    np.testing.assert_allclose(extra, np.outer([.025, -1.], [.025, -1.]))
    k = MemoryFilter()
    m, p = k.initiate(np.array([5., 10., .5, 20.]))
    z = np.array([6., 11., .55, 19.])
    x, _ = k.update(m, p, z, .8)
    y, c = k.update_size(m, p, z, .8, extra)
    np.testing.assert_allclose(x[:2], y[:2])
    assert not np.allclose(x[2:4], y[2:4])
    np.testing.assert_allclose(c, c.T)
    assert np.linalg.eigvalsh(c).min() > 0


@pytest.mark.parametrize("pixel,mdrm", [(False, False), (False, True), (True, False), (True, True)])
def test_s_combinations(pixel, mdrm):
    tracker = ByteTrack(motion_s=True, xywh_pakf=False, pixel_geometry=pixel,
                        pixel_high=pixel, pixel_low=pixel, pixel_h1=pixel,
                        pixel_unconfirmed=pixel, mdrm_enabled=mdrm, track_thresh=.6)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    for score in (.9, .8, .4):
        result = tracker.update(np.array([[10., 10., 30., 50., score, 0.]]), image)
        assert len(result) == 1
    assert tracker.active_tracks[0].mean.shape == (10,)
    assert tracker.uav_stats["low_matches"] == 1


def test_s_config():
    tracker = create_tracker("bytetrack", per_class=False)
    assert tracker.motion_s and isinstance(tracker.kalman_filter, MemoryFilter)
    assert tracker.association_a and not tracker.mdrm_enabled and tracker.low_update_mode == "never"
    assert not (tracker.pixel_high or tracker.pixel_low or tracker.pixel_unconfirmed)
    assert not tracker.pixel_h1 and not tracker.xywh_pakf and tracker.cmc is None
    with pytest.raises(ValueError, match="motion_s"):
        ByteTrack(motion_s=True, xywh_pakf=True)
    with pytest.raises(ValueError, match="motion_s"):
        ByteTrack(motion_s=True, xywh_pakf=False, cmc_method="ecc")


def test_sof_transforms_memory_and_cross_covariance():
    tracker = ByteTrack(motion_s=True, association_a=True, cmc_method="sof")
    assert tracker.cmc is not None
    track = STrack(np.array([0., 0., 10., 20., .8, 0, 0]), max_obs=50, use_xywh=False)
    track.activate(tracker.kalman_filter, 1)
    track.mean = np.arange(1., 11.)
    base = np.random.default_rng(8).normal(size=(10, 10))
    track.covariance = covariance = base @ base.T
    warp = np.array([[0., -2., 5.], [2., 0., 7.]])
    STrack.multi_gmc([track], warp)
    np.testing.assert_allclose(track.mean, [1, 9, 3, 4, -12, 10, 7, 8, -20, 18])
    # 旋转 90 度后两轴交换，缩放影响所有与位移相关的协方差。
    order = [1, 0, 2, 3, 5, 4, 6, 7, 9, 8]
    scale = [-2, 2, 1, 1, -2, 2, 1, 1, -2, 2]
    expected = covariance[np.ix_(order, order)] * np.outer(scale, scale)
    np.testing.assert_allclose(track.covariance, expected)


def test_sof_with_sa_keeps_id_after_camera_translation(monkeypatch):
    tracker = ByteTrack(motion_s=True, association_a=True, cmc_method="sof")
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    first = tracker.update(np.array([[10., 10., 20., 30., .9, 0]]), image)
    monkeypatch.setattr(tracker.cmc, "apply", lambda *_: np.array([[1., 0., 40.], [0., 1., 0.]]))
    second = tracker.update(np.array([[50., 10., 60., 30., .9, 0]]), image)
    assert len(first) == len(second) == 1
    assert first[0, 4] == second[0, 4]
    np.testing.assert_allclose(tracker.active_tracks[0].mean[8:], 0., atol=1e-8)
