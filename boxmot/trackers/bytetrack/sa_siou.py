"""Pixel：带像素尺度约束的 SA-SIoU 几何度量。"""

from typing import Protocol, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

_EPSILON = 1e-10


class _TrackBox(Protocol):
    """提供 xyxy 边界框的轨迹对象。"""

    @property
    def xyxy(self) -> ArrayLike:
        """返回 `(x1, y1, x2, y2)` 边界框。"""
        ...


def sa_siou_similarity(
    boxes_a: ArrayLike,
    boxes_b: ArrayLike,
) -> NDArray[np.float32]:
    """计算像素坐标下的 Pixel 相似度矩阵。

    保留轴对齐 SA-SIoU 的 IoU 和纵向重叠项。形状距离按一像素扰动
    在绝对宽高比差与分段对数差之间插值，输入框应使用原图像素单位。

    Args:
        boxes_a: 第一组 `(x1, y1, x2, y2)` 边界框。
        boxes_b: 第二组 `(x1, y1, x2, y2)` 边界框。

    Returns:
        形状为 `(len(boxes_a), len(boxes_b))` 的相似度矩阵，范围为 `[0, 1]`。
    """
    first = _as_boxes(boxes_a)
    second = _as_boxes(boxes_b)
    if first.shape[0] == 0 or second.shape[0] == 0:
        return np.zeros((first.shape[0], second.shape[0]), dtype=np.float32)

    first = _ordered_boxes(first)
    second = _ordered_boxes(second)

    left = np.maximum(first[:, None, 0], second[None, :, 0])
    top = np.maximum(first[:, None, 1], second[None, :, 1])
    right = np.minimum(first[:, None, 2], second[None, :, 2])
    bottom = np.minimum(first[:, None, 3], second[None, :, 3])
    intersection_width = np.maximum(0.0, right - left)
    intersection_height = np.maximum(0.0, bottom - top)
    intersection = intersection_width * intersection_height

    first_width = first[:, 2] - first[:, 0]
    first_height = first[:, 3] - first[:, 1]
    second_width = second[:, 2] - second[:, 0]
    second_height = second[:, 3] - second[:, 1]
    first_area = first_width * first_height
    second_area = second_width * second_height
    union_area = first_area[:, None] + second_area[None, :] - intersection
    iou = np.divide(
        intersection,
        union_area,
        out=np.zeros_like(intersection),
        where=union_area > _EPSILON,
    )

    vertical_intersection = intersection_height
    vertical_union = (
        np.maximum(first[:, None, 3], second[None, :, 3])
        - np.minimum(first[:, None, 1], second[None, :, 1])
    )
    vertical_overlap = np.divide(
        vertical_intersection,
        vertical_union,
        out=np.zeros_like(vertical_intersection),
        where=vertical_union > _EPSILON,
    )

    first_aspect_ratio = first_width / np.maximum(first_height, _EPSILON)
    second_aspect_ratio = second_width / np.maximum(second_height, _EPSILON)

    # 一像素宽高扰动传播到宽高比，使用相对误差尺度限制放宽量。
    def transform(r: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.minimum(r, 1.0) + np.log(np.maximum(r, 1.0))

    def variance(r: NDArray[np.float64], h: NDArray[np.float64]) -> NDArray[np.float64]:
        return (1.0 + r * r) / np.maximum(h, 1.0) ** 2

    a, b = first_aspect_ratio[:, None], second_aspect_ratio[None, :]
    delta = np.abs(a - b)
    compressed = np.abs(transform(a) - transform(b))
    u2 = variance(a, first_height[:, None]) + variance(b, second_height[None, :])
    aspect_difference = delta - (delta - compressed) * (u2 / (u2 + delta**2))
    shape_factor = np.exp(-aspect_difference)

    similarity = iou * vertical_overlap * shape_factor
    return np.clip(similarity, 0.0, 1.0).astype(np.float32)


def sa_siou_distance(
    tracks_a: Sequence[_TrackBox],
    tracks_b: Sequence[_TrackBox],
) -> NDArray[np.float32]:
    """将轨迹的 SA-SIoU 相似度转换为 Hungarian 所需成本矩阵。"""
    boxes_a = [track.xyxy for track in tracks_a]
    boxes_b = [track.xyxy for track in tracks_b]
    return 1.0 - sa_siou_similarity(boxes_a, boxes_b)


def _as_boxes(boxes: ArrayLike) -> NDArray[np.float64]:
    """规范化边界框数组并拒绝非有限坐标。"""
    array = np.asarray(boxes, dtype=np.float64)
    if array.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    array = array.reshape(-1, 4)
    if not np.isfinite(array).all():
        raise ValueError("SA-SIoU bounding boxes must contain finite coordinates")
    return array


def _ordered_boxes(boxes: NDArray[np.float64]) -> NDArray[np.float64]:
    """确保每个框的左右、上下端点顺序一致，正常 XYXY 框不受影响。"""
    ordered = boxes.copy()
    ordered[:, 0] = np.minimum(boxes[:, 0], boxes[:, 2])
    ordered[:, 1] = np.minimum(boxes[:, 1], boxes[:, 3])
    ordered[:, 2] = np.maximum(boxes[:, 0], boxes[:, 2])
    ordered[:, 3] = np.maximum(boxes[:, 1], boxes[:, 3])
    return ordered
