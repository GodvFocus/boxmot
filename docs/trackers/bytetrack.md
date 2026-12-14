<!-- docs/api/trackers/bytetrack.md -->
# ByteTrack

默认 YAML 使用 XYWH PAKF、SOF、SA-SIoU 和低分 MDRM，关闭 DSI。直接调用 `ByteTrack()` 时 CMC 默认关闭。使用 `create_tracker("bytetrack", per_class=False)` 可加载完整 YAML 默认组合。

- `mdrm_history`（E3b）在低分关联代价上增加 `max(0, track_thresh - 历史均分)`。均分只统计连续段内此前成功关联的检测，不计建轨检测。没有历史时不加惩罚，重激活后从本次匹配重新累计。
- `low_half_update`（Half）只对已匹配的低分检测减半八维状态修正量。协方差在原后验上补回先验与后验之差的四分之一。检测分数及原始匹配 IoU 保持不变。

两项默认启用，可独立关闭。高分、未确认和重激活匹配仍按原增益更新。

::: boxmot.trackers.bytetrack.bytetrack.ByteTrack
