"""验证正式配置的四组切换及 无门控关联收益。"""

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from boxmot.motion.kalman_filters.aabb.xyah_kf import KalmanFilterXYAH
from boxmot.trackers.bytetrack.association import association_cost
from boxmot.trackers.bytetrack.bytetrack import ByteTrack
from boxmot.trackers.bytetrack.memory import MemoryFilter
from boxmot.trackers.tracker_zoo import create_tracker, get_tracker_config


@pytest.mark.parametrize("motion", [False, True])
@pytest.mark.parametrize("association", [False, True])
def test_sa_switches(motion, association):
    config = yaml.safe_load(get_tracker_config("bytetrack").read_text(encoding="utf8"))
    params = {k: v["default"] for k, v in config.items()}
    assert "pakf_s1" not in params
    assert params["motion_s"] and params["association_a"]
    params.update(motion_s=motion, association_a=association)
    tracker = create_tracker("bytetrack", per_class=False, evolve_param_dict=params)
    assert type(tracker.kalman_filter) is (MemoryFilter if motion else KalmanFilterXYAH)
    assert tracker.association_a is association
    assert not any((tracker.pixel_h1, tracker.pixel_high, tracker.pixel_low,
                    tracker.pixel_unconfirmed, tracker.mdrm_enabled, tracker.low_half_update))
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    for score in (.9, .85, .5, .9):
        result = tracker.update(np.array([[10., 10., 30., 40., score, 0.]]), image)
        assert len(result) == 1
    assert tracker.uav_stats["low_matches"] == 1
    track = tracker.active_tracks[0]
    assert not track.scale_measurement_noise
    assert track.mean_match_conf == pytest.approx((.85 + .5 + .9) / 3)


def test_association_gain():
    # 手算非零残差、交叉协方差、历史与间隔项。
    z = np.array([20., 20., 1., 20.])
    cov = np.diag([4., 9., .04, 4.])
    cov[2, 3] = cov[3, 2] = .2
    track = SimpleNamespace(
        mean=z, covariance=cov, kalman_filter=SimpleNamespace(project=lambda m, c: (m, c)),
        xyxy=np.array([10., 10., 30., 30.]), match_count=3, mean_match_conf=.8,
        conf=.6, frame_id=3,
    )
    det = SimpleNamespace(xyah=np.array([22., 20., 1.1, 22.]),
                          xyxy=np.array([9.9, 9., 34.1, 31.]), conf=.9)
    far = SimpleNamespace(xyah=det.xyah + [100., 0, 0, 0], xyxy=det.xyxy + [100, 0, 100, 0], conf=.9)
    costs = association_cost([track], [det, far], 5, .6, .1)
    gain = (4 * np.log(.75 / .6) + 2 * np.log(.9 / .6) - np.log(2)
            - (1 + .75 * .75) * np.log(.1) - np.log(2) - .5 * np.log(2))
    assert costs[0, 0] == pytest.approx(1 - gain)
    assert costs[0, 1] > 1
    assert association_cost([], [det], 5, .6, .1).shape == (0, 1)
    assert association_cost([track], [], 5, .6, .1).shape == (1, 0)


@pytest.mark.parametrize("kwargs", [
    {"track_thresh": 0}, {"match_thresh": 1}, {"xywh_pakf": True}, {"lifecycle_side": True},
])
def test_invalid_association_config(kwargs):
    with pytest.raises(ValueError, match="association_a"):
        ByteTrack(association_a=True, **kwargs)


@pytest.mark.parametrize("floor", [.1, .5, .3])
def test_disjoint_boxes_can_match(floor):
    mean = np.array([10., 10., 1., 20.])
    track = SimpleNamespace(
        mean=mean, covariance=np.diag([900., 900., .04, 4.]),
        kalman_filter=SimpleNamespace(project=lambda m, c: (m, c)),
        xyxy=np.array([0., 0., 20., 20.]), match_count=5,
        mean_match_conf=.9, conf=.9, frame_id=1,
    )
    det = SimpleNamespace(xyah=mean + [21., 0., 0., 0.],
                          xyxy=np.array([21., 0., 41., 20.]), conf=.5 if floor == .5 else .8)
    assert association_cost([track], [det], 2, .6, floor)[0, 0] < 1.


@pytest.mark.parametrize("mode", ["update", "re_activate", "size"])
def test_clean_filter_keeps_scores_out_of_noise(mode):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    tracks = []
    for score in (.7, .95):
        tracker = ByteTrack(association_a=True, motion_s=True)
        tracker.update(np.array([[10., 10., 30., 40., .8, 0.]]), image)
        track = tracker.active_tracks[0]
        det = type(track)(np.array([12., 11., 31., 43., score, 0., 0.]), 30, use_xywh=False)
        if mode == "size":
            track.update(det, 2, extra_size_noise=np.eye(2))
        else:
            getattr(track, mode)(det, 2)
        assert track.conf == track.mean_match_conf == score
        tracks.append(track)
    np.testing.assert_array_equal(tracks[0].mean, tracks[1].mean)
    np.testing.assert_array_equal(tracks[0].covariance, tracks[1].covariance)
