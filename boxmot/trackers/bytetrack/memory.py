"""短时位移与持续速度联合估计，用于无相机补偿的 XYAH 跟踪。"""
import numpy as np

from boxmot.motion.kalman_filters.aabb.xyah_kf import KalmanFilterXYAH


class MemoryFilter(KalmanFilterXYAH):
    def __init__(self, rho: float = 0.5):
        super().__init__()
        if not -1 < rho < 1:
            raise ValueError("短时位移相关系数必须在 (-1, 1) 内")
        self.rho = rho
        self._motion_mat = np.pad(self._motion_mat, ((0, 2), (0, 2)))
        self._motion_mat[:2, 8:] = self._motion_mat[8:, 8:] = rho * np.eye(2)
        self._update_mat = np.pad(self._update_mat, ((0, 0), (0, 2)))

    def initiate(self, measurement):
        m, p = super().initiate(measurement)
        p = np.pad(p, ((0, 2), (0, 2)))
        # 平稳初值使首步中心方差与原生模型一致。
        p[8:, 8:] = np.eye(2) * (self._std_weight_position * m[3]) ** 2
        return np.r_[m, 0., 0.], p

    def multi_predict(self, mean, covariance):
        pos, vel = self._get_multi_process_noise_std(mean)
        q = np.square(np.asarray(pos + vel)).T
        f = self._motion_mat
        p = f @ covariance @ f.T
        # 位移和位置共享同一次随机扰动，交叉协方差不能省略。
        q[:, :2] *= 1 - self.rho ** 2
        i = np.arange(8)
        p[:, i, i] += q
        for j in (0, 1):
            k = j + 8
            p[:, j, k] += q[:, j]
            p[:, k, j] += q[:, j]
            p[:, k, k] += q[:, j]
        return mean @ f.T, p

    def predict(self, mean, covariance):
        m, p = self.multi_predict(mean[None], covariance[None])
        return m[0], p[0]


    def update_size(self, mean, covariance, measurement, confidence, extra):
        """只修改本次观测，不改变 MDRM 的零分投影。"""
        z, s = self.project(mean, covariance, confidence)
        s[2:, 2:] += extra
        m, p = self._correct(mean, covariance, measurement, z, (s + s.T) * 0.5)
        return m, (p + p.T) * 0.5


_EPS = 1e-9


def _union_length(intervals):
    """计算一组一维区间的并集长度。"""
    if len(intervals) == 0:
        return 0.0
    ordered = np.asarray(intervals, dtype=np.float64)
    ordered = ordered[np.argsort(ordered[:, 0], kind="stable")]
    left = float(ordered[0, 0])
    right = float(ordered[0, 1])
    total = 0.0
    for start, end in ordered[1:]:
        start = float(start)
        end = float(end)
        if start <= right:
            right = max(right, end)
        else:
            total += right - left
            left, right = start, end
    return total + right - left


def edge_coverages(box, high_boxes, own_index):
    """按其他高分框的矩形内部交段，求检测框四边覆盖并集比例。"""
    box = np.asarray(box, dtype=np.float64).reshape(4)
    boxes = np.asarray(high_boxes, dtype=np.float64).reshape((-1, 4))
    if own_index < 0 or own_index >= len(boxes):
        raise IndexError("被测检测索引不在当前高分检测集合中")
    if not np.isfinite(box).all():
        return {name: 0.0 for name in ("left", "right", "top", "bottom")}

    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    if width <= _EPS or height <= _EPS:
        return {name: 0.0 for name in ("left", "right", "top", "bottom")}

    keep = np.ones(len(boxes), dtype=bool)
    keep[own_index] = False
    others = boxes[keep]
    if len(others):
        valid = np.isfinite(others).all(axis=1)
        valid &= (others[:, 2] > others[:, 0]) & (others[:, 3] > others[:, 1])
        others = others[valid]

    def vertical_fraction(edge_x):
        if not len(others):
            return 0.0
        # 只把边线处于邻框内部的部分作为覆盖，单纯边界接触不计。
        mask = (others[:, 0] < edge_x) & (edge_x < others[:, 2])
        spans = np.column_stack((np.maximum(y1, others[:, 1]), np.minimum(y2, others[:, 3])))
        spans = spans[mask & (spans[:, 1] > spans[:, 0])]
        return float(np.clip(_union_length(spans) / height, 0.0, 1.0))

    def horizontal_fraction(edge_y):
        if not len(others):
            return 0.0
        # 只把边线处于邻框内部的部分作为覆盖，单纯边界接触不计。
        mask = (others[:, 1] < edge_y) & (edge_y < others[:, 3])
        spans = np.column_stack((np.maximum(x1, others[:, 0]), np.minimum(x2, others[:, 2])))
        spans = spans[mask & (spans[:, 1] > spans[:, 0])]
        return float(np.clip(_union_length(spans) / width, 0.0, 1.0))

    return {
        "left": vertical_fraction(float(x1)),
        "right": vertical_fraction(float(x2)),
        "top": horizontal_fraction(float(y1)),
        "bottom": horizontal_fraction(float(y2)),
    }



def size_noise(predicted, detection, height, boxes, index):
    """仅对覆盖更重且向内收缩的边增加尺寸不确定性。"""
    w, h = detection[2:] - detection[:2]
    if min(w, h, height) <= _EPS or not np.isfinite([*predicted, *detection, height]).all():
        return None
    coverage = edge_coverages(detection, boxes, index)
    # 相对两边的尺寸雅可比互为相反数，外积相同。
    extra = np.zeros((2, 2))
    for axis, (first, second, jac) in enumerate((
        ("left", "right", (1 / h, 0.0)),
        ("top", "bottom", ((w / h) / h, -1.0)),
    )):
        diff = coverage[first] - coverage[second]
        if (diff > 0 and detection[axis] > predicted[axis]) or (
            diff < 0 and detection[axis + 2] < predicted[axis + 2]
        ):
            c = min(abs(diff), 0.99)
            scale = c / (1 - c) * (float(height) / 20) ** 2
            extra += scale * np.outer(jac, jac)
    return extra if extra.any() else None
