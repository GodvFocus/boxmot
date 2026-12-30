"""S 的状态传播、边缘观测和关联开关。"""
import cv2
import numpy as np
import pytest
import yaml

from boxmot.motion.cmc.sof import SOF
from boxmot.motion.kalman_filters.aabb.xyah_kf import KalmanFilterXYAH
from boxmot.trackers.bytetrack.bytetrack import ByteTrack, STrack
from boxmot.trackers.bytetrack.memory import MemoryFilter, size_noise
from boxmot.trackers.tracker_zoo import create_tracker, get_tracker_config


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


def test_constructor_and_yaml_share_sa07_sof_defaults():
    config = yaml.safe_load(get_tracker_config("bytetrack").read_text(encoding="utf8"))
    defaults = {key: spec["default"] for key, spec in config.items()}
    assert defaults == {
        "track_thresh": 0.6, "match_thresh": 0.9, "min_conf": 0.1,
        "track_buffer": 30, "frame_rate": 30, "cmc_method": "sof",
        "motion_s": True, "association_a": True,
    }
    for tracker in (ByteTrack(), create_tracker("bytetrack", per_class=False)):
        assert {key: getattr(tracker, key) for key in defaults} == defaults
        assert isinstance(tracker.kalman_filter, MemoryFilter)
        assert isinstance(tracker.cmc, SOF)
        assert tracker.det_thresh == pytest.approx(0.7)
        assert tracker.max_time_lost == 30


def test_explicit_switches():
    tracker = ByteTrack(cmc_method=None)
    assert tracker.cmc is None and tracker.motion_s and tracker.association_a
    with pytest.raises(ValueError, match="association_a"):
        ByteTrack(association_a=None)
    with pytest.raises(TypeError, match="xywh_pakf"):
        ByteTrack(xywh_pakf=True)
    with pytest.raises(ValueError, match="motion_s"):
        ByteTrack(cmc_method="ecc")


def test_default_sof_tracks_translated_frames():
    # 让位移超过框宽，验证默认入口确实从图像估计补偿。
    texture = np.random.default_rng(84).integers(0, 256, (162, 288, 3), dtype=np.uint8)
    image = cv2.resize(texture, (1920, 1080))
    shifted = np.roll(image, 40, axis=1)
    tracker = ByteTrack()
    first = tracker.update(np.array([[900., 500., 920., 540., .9, 0.]]), image)
    second = tracker.update(np.array([[940., 500., 960., 540., .9, 0.]]), shifted)
    assert len(first) == len(second) == 1
    assert first[0, 4] == second[0, 4]
    np.testing.assert_allclose(second[0, :4], [940, 500, 960, 540], atol=1)


def test_sof_transforms_memory_and_cross_covariance():
    tracker = ByteTrack(motion_s=True, association_a=True, cmc_method="sof")
    assert tracker.cmc is not None
    track = STrack(np.array([0., 0., 10., 20., .8, 0, 0]), max_obs=50)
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


@pytest.mark.parametrize("motion", [False, True])
@pytest.mark.parametrize("association", [False, True])
def test_sof_keeps_id_after_camera_translation(monkeypatch, motion, association):
    tracker = ByteTrack(motion_s=motion, association_a=association)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    first = tracker.update(np.array([[10., 10., 20., 30., .9, 0]]), image)
    monkeypatch.setattr(tracker.cmc, "apply", lambda *_: np.array([[1., 0., 40.], [0., 1., 0.]]))
    second = tracker.update(np.array([[50., 10., 60., 30., .9, 0]]), image)
    assert len(first) == len(second) == 1
    assert first[0, 4] == second[0, 4]
    mean = tracker.active_tracks[0].mean
    assert mean.size == (10 if motion else 8)
    np.testing.assert_allclose(mean[4:], 0., atol=1e-8)
