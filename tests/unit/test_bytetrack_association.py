"""验证正式配置的四组切换及无门控关联收益。"""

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
    assert params["motion_s"] and params["association_a"]
    params.update(motion_s=motion, association_a=association, cmc_method=None)
    tracker = create_tracker("bytetrack", per_class=False, evolve_param_dict=params)
    assert tracker.cmc is None
    assert type(tracker.kalman_filter) is (MemoryFilter if motion else KalmanFilterXYAH)
    assert tracker.association_a is association
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    assert tracker.track_thresh == 0.6
    assert tracker.det_thresh == pytest.approx(0.7)
    for score in (.7, .65, .5, .9):
        result = tracker.update(np.array([[10., 10., 30., 40., score, 0.]]), image)
        assert len(result) == 1
    assert tracker.uav_stats["low_matches"] == 1
    track = tracker.active_tracks[0]
    assert track.mean_match_conf == pytest.approx((.65 + .5 + .9) / 3)


@pytest.mark.parametrize("association", [False, True])
def test_new_track_requires_extra_confidence(association):
    tracker = ByteTrack(association_a=association, track_thresh=0.6)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    tracker.update(np.array([[10., 10., 30., 40., .65, 0.]]), image)
    assert not tracker.active_tracks
    assert ByteTrack(association_a=association, track_thresh=.5).det_thresh == pytest.approx(.6)


@pytest.mark.parametrize("floor", [.1, .5, .3])
def test_class_evidence_is_shared_across_stages(floor):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    tracker = ByteTrack(association_a=True, track_thresh=.6, cmc_method=None)
    tracker.update(np.array([[10., 10., 30., 40., .9, 7.]]), image)
    track = tracker.active_tracks[0]
    track.class_votes = {7: 3., 42: 1.}
    dets = [SimpleNamespace(xyah=track.xyah, cls=k, conf=d)
            for k, d in [(42, .8), (7, .8), (42, .4), (9, 1.)]]
    costs = association_cost([track], dets, 2, .6, floor)[0]
    # 与手算的逐边兼容度核对，包含重复类别、非连续标签与完全冲突。
    scores = np.array([.8, .8, .4, 1.])
    original = 1 - (4 * np.log(float(track.conf) / .6) + 2 * np.log(scores / .6) - np.log(floor))
    np.testing.assert_allclose(costs, original - np.log([.4, .8, .7, 1e-9]))
    assert track.class_votes == {7: 3., 42: 1.}


@pytest.mark.parametrize("motion", [False, True])
@pytest.mark.parametrize("association", [False, True])
def test_class_history_across_lifecycle(motion, association):
    tracker = ByteTrack(
        association_a=association, motion_s=motion, track_thresh=.6, cmc_method=None
    )
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    def step(score=None, label=None):
        boxes = np.empty((0, 6)) if score is None else np.array([[10., 10., 30., 40., score, label]])
        return tracker.update(boxes, image)

    step()
    assert not len(step(.95, 7))
    confirmed = step(.8, 3)[0]
    identity = confirmed[4]
    assert confirmed[6] == (7 if association else 3)
    low = step(.55, 7)[0]
    assert low[4] == identity and low[5] == pytest.approx(.55)
    assert low[6] == 7
    assert not len(step())
    recovered = step(.65, 3)[0]
    assert recovered[4] == identity
    assert recovered[6] == (7 if association else 3)
    track = tracker.active_tracks[0]
    assert track.cls == 3 and track.match_count == 1
    if association:
        assert track.class_votes == pytest.approx({7: 1.5, 3: 1.45})
    else:
        assert track.class_votes is None
    assert step(.9, 3)[0, 6] == 3


def test_class_vote_tie_and_new_identity():
    tracker = ByteTrack(association_a=True, track_thresh=.6, cmc_method=None)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    for label in (9, 1):
        output = tracker.update(np.array([[10., 10., 30., 40., .8, label]]), image)
        assert output[0, 6] == 9
    track = tracker.active_tracks[0]
    det = type(track)(np.array([10., 10., 30., 40., .7, 4., 0.]), 30)
    track.re_activate(det, 3, new_id=True)
    assert track.class_votes == {4: .7}


def test_association_gain():
    # 手算非零残差、交叉协方差、历史与间隔项。
    z = np.array([20., 20., 1., 20.])
    cov = np.diag([4., 9., .04, 4.])
    cov[2, 3] = cov[3, 2] = .2
    track = SimpleNamespace(
        mean=z, covariance=cov, kalman_filter=SimpleNamespace(project=lambda m, c: (m, c)),
        xyxy=np.array([10., 10., 30., 30.]), match_count=3, mean_match_conf=.8,
        conf=.6, frame_id=3, class_votes={0: 1.},
    )
    det = SimpleNamespace(cls=0, xyah=np.array([22., 20., 1.1, 22.]),
                          xyxy=np.array([9.9, 9., 34.1, 31.]), conf=.9)
    far = SimpleNamespace(cls=0, xyah=det.xyah + [100., 0, 0, 0], xyxy=det.xyxy + [100, 0, 100, 0], conf=.9)
    costs = association_cost([track], [det, far], 5, .6, .1)
    gain = (4 * np.log(.75 / .6) + 2 * np.log(.9 / .6) - np.log(2)
            - (1 + .75 * .75) * np.log(.1) - np.log(2) - .5 * np.log(2))
    assert costs[0, 0] == pytest.approx(1 - gain)
    assert costs[0, 1] > 1
    assert association_cost([], [det], 5, .6, .1).shape == (0, 1)
    assert association_cost([track], [], 5, .6, .1).shape == (1, 0)


@pytest.mark.parametrize("kwargs", [
    {"track_thresh": 0}, {"match_thresh": 1},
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
        mean_match_conf=.9, conf=.9, frame_id=1, class_votes={0: .9},
    )
    det = SimpleNamespace(cls=0, xyah=mean + [21., 0., 0., 0.],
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
        det = type(track)(np.array([12., 11., 31., 43., score, 0., 0.]), 30)
        if mode == "size":
            track.update(det, 2, extra_size_noise=np.eye(2))
        else:
            getattr(track, mode)(det, 2)
        assert track.conf == track.mean_match_conf == score
        tracks.append(track)
    np.testing.assert_array_equal(tracks[0].mean, tracks[1].mean)
    np.testing.assert_array_equal(tracks[0].covariance, tracks[1].covariance)


@pytest.mark.parametrize("second_pass", [False, True])
def test_duplicate_can_start_unconfirmed_track(second_pass):
    tracker = ByteTrack()
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    box = np.array([[0, 0, 20, 10, 0.95, 0]])
    if second_pass:
        tracker.update(np.empty((0, 6)), image)
    tracker.update(box, image)
    tracker.update(np.vstack([box, box]), image)
    assert tracker.uav_stats['high_matches'] == (0 if second_pass else 1)
    # 剩余高分检测会建轨，但不能立即作为已确认轨迹输出。
    assert len(tracker.active_tracks) == 2
    assert sum(t.is_activated for t in tracker.active_tracks) == 1
