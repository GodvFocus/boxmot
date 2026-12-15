<!-- docs/api/trackers/bytetrack.md -->
# ByteTrack

默认 YAML 使用 XYWH PAKF、SOF、SA-SIoU 和低分 MDRM，关闭 DSI。直接调用 `ByteTrack()` 时 CMC 默认关闭。使用 `create_tracker("bytetrack", per_class=False)` 可加载完整 YAML 默认组合。

- `mdrm_history`（E3b）在低分关联代价上增加 `max(0, track_thresh - 历史均分)`。均分只统计连续段内此前成功关联的检测，不计建轨检测。没有历史时不加惩罚，重激活后从本次匹配重新累计。
- `low_half_update`（Half）只对已匹配的低分检测减半八维状态修正量。协方差在原后验上补回先验与后验之差的四分之一。检测分数及原始匹配 IoU 保持不变。

两项默认启用，可独立关闭。高分、未确认和重激活匹配仍按原增益更新。

## 可选的 Lifecycle L3 Side

`lifecycle_side` 在 YAML 和构造函数中均默认关闭，关闭时不创建共现历史。需要使用时，将 `boxmot/configs/trackers/bytetrack.yaml` 中的对应配置改为

```yaml
lifecycle_side:
  type: choice
  default: true
  options: [false, true]
```

通过 `create_tracker("bytetrack", per_class=False)` 加载配置。也可直接传入 `ByteTrack(lifecycle_side=True)`，此时沿用构造函数的阈值和 CMC 设置。复用冻结的 L3 配置请保留 YAML 中的 SOF、E3b、Half 和原阈值。

高分轮初次分配后，若 Lost 轨迹获配，Side 检查同列未分配行中代价最低的轨迹。该轨迹须为 Tracked、上一帧分数高于 `track_thresh`、代价不超过 `match_thresh`，且与原分配代价之差不超过 0.15。

Side 将历史中心按相机变换对齐到当前帧。它用最近共现时从 Lost 指向 Tracked 的向量，与当前检测中心相对两轨末次输出中心中点的偏移，分别按检测宽高归一化。仅点积为正时才改给 Tracked。缺少共现时保留原分配。允许使用中断前的共现记录，同一轨迹竞争多个检测时优先选择代价差最小者。开启后需要保存仍在候选池内的轨迹输出历史及相机变换。

::: boxmot.trackers.bytetrack.bytetrack.ByteTrack
