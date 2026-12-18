"""验证 S1 与 Bound 可独立消融，输出修正不反馈到跟踪状态。"""

import numpy as np
import pytest

from boxmot.trackers.bytetrack.bytetrack import ByteTrack, _bound_boxes
from boxmot.utils.mot_utils import convert_to_mot_format


def test_bound_rounds_ltwh_before_clipping():
    boxes = np.array([
        [5.6, 7.6, 15.2, 18.2],
        [-3.0, -2.0, 4.0, 6.0],
        [77.0, 58.0, 90.0, 75.0],
        [81.0, 62.0, 95.0, 70.0],
        [-8.0, -8.0, -3.0, -3.0],
    ])
    original = boxes.copy()
    result = _bound_boxes(boxes, 80, 60)
    np.testing.assert_array_equal(result, [
        [4, 6, 16, 19],
        [0, 0, 4, 6],
        [75, 56, 80, 60],
        [79, 59, 80, 60],
        [0, 0, 1, 1],
    ])
    np.testing.assert_array_equal(boxes, original)


@pytest.mark.parametrize("s1", [False, True])
def test_bound_is_output_only_across_updates(s1):
    raw = ByteTrack(pakf_s1=s1)
    assert not raw.output_bound
    bounded = ByteTrack(pakf_s1=s1, output_bound=True)
    assert bounded.output_bound
    assert bounded.kalman_filter.split_scale is s1
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    for frame, score in enumerate([0.95, 0.85, 0.32, 0.9], start=1):
        det = np.array([[5.6 + frame, 7.6, 25.2 + frame, 28.2, score, 3]])
        a = raw.update(det.copy(), image)
        b = bounded.update(det.copy(), image)
        assert a.shape == b.shape == (1, 8)
        if frame == 1:
            ids = a[0, 4], b[0, 4]
        assert (a[0, 4], b[0, 4]) == ids
        np.testing.assert_array_equal(a[:, 5:], b[:, 5:])
        np.testing.assert_array_equal(a[0, :4], raw.active_tracks[0].xyxy)
        for field in ("mean", "covariance"):
            np.testing.assert_array_equal(
                getattr(raw.active_tracks[0], field), getattr(bounded.active_tracks[0], field)
            )
        # 按实验顺序先转 MOT，再修正左上和宽高，检查没有重复应用。
        expected = convert_to_mot_format(a, frame)[:, 2:6] + [-2, -2, 2, 2]
        np.testing.assert_array_equal(convert_to_mot_format(b, frame)[:, 2:6], expected)
    assert not bounded.update(np.empty((0, 6)), image).size
