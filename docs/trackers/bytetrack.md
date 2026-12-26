<!-- docs/api/trackers/bytetrack.md -->
# ByteTrack

默认 YAML 的 SMP 组合使用 S（十维运动记忆与尺寸联合观测）、三阶段 Pixel（高分启用 H1 补配）和低分 MDRM E3b + Half，关闭 SOF、Bound 和 Lifecycle Side。DSI 未接入。使用 `create_tracker("bytetrack", per_class=False)` 加载完整基线。直接调用 `ByteTrack()` 时仍使用构造函数的阈值且 CMC 默认关闭。

## 短时运动记忆与尺寸观测 S

默认开启 `motion_s`，将其 `default` 设为 `false` 可恢复 A23-H1。保持 `xywh_pakf: false` 和 `cmc_method: null`。S 和旧 PAKF 的 `pakf_s1` 相互独立。直接构造可用 `ByteTrack(motion_s=True, xywh_pakf=False)`，其余参数仍是构造函数默认值。

S 在 XYAH 状态后增加两维短时位移，预测时每帧保留一半，并与中心位置共享过程扰动。首轮已确认活跃轨迹匹配时，计算其他高分框在四条边上的覆盖并集。覆盖比对侧更高且向内收缩的边为宽高比和高度增加联合观测噪声。低分、重激活和未确认更新仍用原观测规则。启用 S 不会自动打开 Pixel 或 MDRM。

|组合|motion_s|Pixel 五个开关|mdrm_enabled|
|---|---|---|---|
|A23-H1|关|开|开|
|S 单独|开|关|关|
|S + MDRM|开|关|开|
|S + Pixel|开|开|关|
|S + MDRM + Pixel|开|开|开|

Pixel 的五个开关为 `pixel_geometry`、`pixel_high`、`pixel_low`、`pixel_unconfirmed`、`pixel_h1`。MDRM 开启时保留历史惩罚与低分 Half，关闭时低分完整更新。

高分、低分 MDRM 和未确认匹配均使用 Pixel，重复轨迹清理保留原始 IoU。输入为原图像素坐标。Pixel 保留 IoU 和纵向区间 IoU 的乘积，并乘以形状因子 `exp(-d)`。设宽高比为 `r=w/h`，`D=|r₁−r₂|`，`L=|f(r₁)−f(r₂)|`，其中 `f(r)=min(r,1)+ln(max(r,1))`。按宽高各一像素的扰动假设，取 `U²=Σ(1+rᵢ²)/max(hᵢ,1)²`，形状距离为 `d=D−(D−L)·U²/(U²+D²)`。同样的宽高比变化对小框的惩罚更轻。

## Pixel 高分补配（H1）

YAML 默认开启 `pixel_h1`，同时关闭 `motion_s` 和 `pixel_h1` 可恢复 A23。直接构造 `ByteTrack()` 默认关闭 H1。关闭 `pixel_high` 时 H1 不生效。

首次高分分配结束后，只对上一帧刚更新且仍为 Tracked 的未匹配轨迹和空闲高分检测补配。原 Pixel 融合成本须超过 `match_thresh`，而 `1 − IoU × 检测置信度` 须不超过同一阈值，且该边在原始高分池的行、列中均为唯一可行的 IoU 边。已匹配端点和 Lost 轨迹仍参与唯一性判断。补配沿用高分更新，从后续低分和未确认轮移除相应端点。

## S1 与 Bound

直接构造 `ByteTrack()` 使用 XYWH PAKF S1，低分 Pixel 默认关闭。YAML 中 `xywh_pakf: false` 时 S1 不生效。关闭 `motion_s` 和 `pixel_h1` 并将 `cmc_method` 设为 `sof` 即为 P0。

`pixel_high`、`pixel_low`、`pixel_unconfirmed` 分别控制三个阶段，YAML 已显式指定，单改 `pixel_geometry` 不会覆盖它们。`mdrm_enabled` 控制低分融合，`mdrm_motion_xyah` 可指定独立 XYAH 运动参考，默认关闭。关闭 E3b 与 Half 后仍保留 MDRM 和 Pixel。复现原始 ByteTrack 或历史 SA-SIoU 组合需要使用对应版本的实现。

- `pakf_s1` 令中心测量噪声协方差系数保持为 `f = max(1e-6, 1 - score ** 0.1)`，宽高系数为 `sqrt(f)`。检测分数限制在 [0, 1]。关闭时四项都用 `f`。过程噪声规则和 MDRM 的零分投影不变。
- `output_bound` 先分别取整左上角、宽和高，再将左上角向左、向上各移动 2 像素，保持取整后的右下边界。裁切到当前图像内，宽高至少 1 像素。返回数组前四列仍为 XYXY，坐标为整数值。关闭时返回原始浮点框。该操作不写回轨迹状态，导出 MOT 时无需再次修正。

## 低分匹配与更新

- `mdrm_history`（E3b）在低分关联代价上增加 `max(0, track_thresh - 历史均分)`。均分只统计连续段内此前成功关联的检测，不计建轨检测。没有历史时不加惩罚，重激活后从本次匹配重新累计。
- `low_half_update`（Half）只对已匹配的低分检测减半八维状态修正量。协方差在原后验上补回先验与后验之差的四分之一。检测分数及原始匹配 IoU 保持不变。

两项默认启用。`low_update_mode: null` 继承 `low_half_update`，显式设为 `always`、`never` 或 `conditional` 则覆盖它。高分、未确认和重激活匹配不使用 Half 减半。

## 可选的 Lifecycle L3 Side

`lifecycle_side` 在 YAML 和构造函数中均默认关闭，关闭时不创建共现历史。需要使用时，将 `boxmot/configs/trackers/bytetrack.yaml` 中的对应配置改为

```yaml
lifecycle_side:
  type: choice
  default: true
  options: [false, true]
```

通过 `create_tracker("bytetrack", per_class=False)` 加载配置。也可直接传入 `ByteTrack(lifecycle_side=True)`，此时沿用构造函数的阈值和 CMC 设置。复用冻结的 L3 配置请关闭 `motion_s`、H1、S1 和 Bound，启用 XYWH PAKF 和 SOF，保留 E3b、Half 和原阈值。

高分轮初次分配后，若 Lost 轨迹获配，Side 检查同列未分配行中代价最低的轨迹。该轨迹须为 Tracked、上一帧分数高于 `track_thresh`、代价不超过 `match_thresh`，且与原分配代价之差不超过 0.15。

Side 将历史中心按相机变换对齐到当前帧。它用最近共现时从 Lost 指向 Tracked 的向量，与当前检测中心相对两轨末次输出中心中点的偏移，分别按检测宽高归一化。仅点积为正时才改给 Tracked。缺少共现时保留原分配。允许使用中断前的共现记录，同一轨迹竞争多个检测时优先选择代价差最小者。开启后需要保存仍在候选池内的轨迹输出历史及相机变换。

::: boxmot.trackers.bytetrack.bytetrack.ByteTrack
