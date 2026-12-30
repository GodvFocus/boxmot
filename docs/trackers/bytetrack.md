# ByteTrack

通过 `create_tracker("bytetrack", per_class=False)` 加载默认 S+A（关闭 NSA，A 不设 IoU 硬门控）。两个布尔开关互相独立。A 将空间评分与在线接纳合为同一关联规则。

## 四组消融

显式设置 `association_a` 为布尔值时，四组均按 `track_thresh + 0.1` 建轨。默认高分关联要求分数大于 0.6，新建轨迹要求至少 0.7。0.65 的检测框可以续接已有轨迹。历史配置省略该开关或设为 `null` 时，建轨沿用 `track_thresh`。

保持 `boxmot/configs/trackers/bytetrack.yaml` 其余值不变。四组均沿用原版 ByteTrack 的基础观测噪声，普通匹配、重激活及尺寸更新均不按检测置信度缩放。检测分数仍用于分池、关联和历史统计。S 和 A 单独启用时尚无新门限下的成绩。

|组合|motion_s|association_a|MOTP ↑|MOTA ↑|IDSW ↓|IDF1 ↑|HOTA ↑|AssA ↑|FP ↓|FN ↓|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|B07|false|false|74.022|44.717|2054|59.250|46.726|51.928|48633|76204|
|S|true|false|—|—|—|—|—|—|—|—|
|A|false|true|—|—|—|—|—|—|—|—|
|SA07|true|true|74.347|46.711|1421|61.437|48.034|54.411|41976|78916|

VisDrone-MOT test-dev，PSBCG 检测缓存，17 条序列共 6635 帧，30 FPS，`per_class=False`。TrackEval 使用 pedestrian、car、van、truck、bus 五类的 `cls_comb_det_av`。检测分界 0.1/0.6，高分代价门限 0.9，缓冲 30 帧。关闭 CMC、XYWH PAKF、Bound、Side。test-dev 参与选型，跨数据集泛化尚未验证。

SA07 相对同源码基线 B07 减少 633 次身份切换和 6657 个 FP，增加 2712 个 FN。

在 Python 中可从完整 YAML 参数生成四组配置。`evolve_param_dict` 会替换整个参数集合。

```python
import yaml
from boxmot.trackers.tracker_zoo import create_tracker, get_tracker_config

config = yaml.safe_load(get_tracker_config("bytetrack").read_text(encoding="utf-8"))
defaults = {key: item["default"] for key, item in config.items()}

def make_tracker(s: bool, a: bool):
    params = dict(defaults, motion_s=s, association_a=a)
    return create_tracker("bytetrack", per_class=False, evolve_param_dict=params)
```

## 短时运动记忆与尺寸观测 S

`motion_s` 启用时要求 `xywh_pakf=False`，支持 `cmc_method=None` 或 `"sof"`。关闭时，四组实验使用原生八维 XYAH。

S 在 XYAH 状态后增加两维短时位移，预测时每帧保留一半，并与中心位置共享过程扰动。首轮已确认活跃轨迹匹配时，计算其他高分框在四条边上的覆盖并集。覆盖比对侧更高且向内收缩的边为宽高比和高度增加联合观测噪声。低分、重激活和未确认更新仍用原观测规则。启用 S 不会自动打开 Pixel 或 MDRM。

## 可选的 SOF 相机运动补偿

在 YAML 中将 `cmc_method.default` 设为 `sof`，保持 `motion_s`、`association_a` 为 `true`。逐帧传入原图，避免使用空白占位图。默认关闭 SOF，上面四组消融均未开启。

SOF 根据稀疏光流估计相邻帧的相似变换。滤波预测后、首次关联前，对活跃、丢失和未确认轨迹统一补偿。平移只作用于中心，线性部分作用于中心、速度和 S 的短时位移，并同步变换完整协方差。沿用八维实现的框尺寸处理，宽高比和高度不随相机缩放更新。

## 联合数据关联 A

`association_a=True` 使高分、低分和未确认阶段分别执行一次线性分配。使用 XYAH 预测分布计算中心与尺寸的平方 Mahalanobis 距离 q_c、q_s。保留宽高比与高度间的交叉协方差。空间核 K 与收益 G 为

```text
K = 1 / ((1 + q_c) sqrt(1 + q_s))
m = n / (n + 1)
r = (n h + l) / (n + 1)
p(y) = w[y] / sum(w)
G = log K + 4 log(r/c) + 2 log(d/c) − log g − (1 + 0.75 m) log τ
    + log(max(1 − d + d p(y), 1e−9))
```

n 为当前连续段的匹配次数，h 为其检测平均分，l 为末次分数。建轨时 n=0，r=l。重激活时重新累计。g 为距末次观测的帧数，d 为当前检测分数，c 为 `track_thresh`。三个阶段的 τ 分别取 `1 - match_thresh`、0.5 和 0.3。三个阶段均直接使用代价 1−G，上限为 1。即使预测框与检测框没有重叠，也可按收益参与分配。可靠度项只依赖轨迹或检测自身，固定端点集合下不改变空间配对的相对得分。系数是固定设计参数，运行时不加载标注或回归模型。

每条轨迹在建轨时给首个类别记入检测分数。分配前，p(y) 是候选检测类别 y 在轨迹历史中的票重占比。类别越不一致、检测分数越高，扣减越大。该项可改变配对排序，三个阶段均无类别硬门。单类别时 p(y)=1，类别项为零。

匹配后只给实际观测类别增加 d 票。同一 ID 重激活时保留类别历史，新 ID 重新计票。输出类别取最高累计票，平票取最早出现的类别。分数和检测索引仍对应本帧检测，因此输出类别可能与检测标签不同。长轨迹也可能较慢纠正早期累积的类别错误。

`association_a=False` 回到 IoU 关联，高分和未确认阶段融合检测分数，低分完整更新，输出当前检测类别。显式设置 A 为任一布尔值时，旧 Pixel、H1、MDRM、Half 均关闭。A 开启时不支持 XYWH PAKF 和 Lifecycle Side。

## 旧配置兼容

未指定 `association_a` 的旧配置仍按置信度调整观测噪声。直接调用 `ByteTrack()` 保留原构造默认值，使用独立阈值。旧配置省略 `association_a` 或设置为 `null` 时才使用下列历史选项。复现旧 SMP 时保持原 YAML 阈值与 S，移除 `association_a`，显式启用 `pixel_geometry`、`pixel_high`、`pixel_low`、`pixel_unconfirmed`、`pixel_h1`、`mdrm_enabled`、`mdrm_history` 和 `low_half_update`。在该配置上关闭 S 可恢复 A23-H1。

旧 SMP 的高分、低分 MDRM 和未确认匹配均使用 Pixel，重复轨迹清理保留原始 IoU。输入为原图像素坐标。Pixel 保留 IoU 和纵向区间 IoU 的乘积，并乘以形状因子 `exp(-d)`。设宽高比为 `r=w/h`，`D=|r₁−r₂|`，`L=|f(r₁)−f(r₂)|`，其中 `f(r)=min(r,1)+ln(max(r,1))`。按宽高各一像素的扰动假设，取 `U²=Σ(1+rᵢ²)/max(hᵢ,1)²`，形状距离为 `d=D−(D−L)·U²/(U²+D²)`。同样的宽高比变化对小框的惩罚更轻。

### Pixel 高分补配（H1）

旧 SMP 配置下同时关闭 `motion_s` 和 `pixel_h1` 可恢复 A23。直接构造 `ByteTrack()` 默认关闭 H1。关闭 `pixel_high` 时 H1 不生效。

首次高分分配结束后，只对上一帧刚更新且仍为 Tracked 的未匹配轨迹和空闲高分检测补配。原 Pixel 融合成本须超过 `match_thresh`，而 `1 − IoU × 检测置信度` 须不超过同一阈值，且该边在原始高分池的行、列中均为唯一可行的 IoU 边。已匹配端点和 Lost 轨迹仍参与唯一性判断。补配沿用高分更新，从后续低分和未确认轮移除相应端点。

### S1 与 Bound

直接构造 `ByteTrack()` 使用 XYWH PAKF S1，低分 Pixel 默认关闭。正式 YAML 不再列出 `pakf_s1`，默认使用 XYAH，S1 不生效。复现历史 XYWH PAKF 时仍可显式传入 `pakf_s1=False` 关闭 S1。从旧 SMP 关闭 `motion_s` 和 `pixel_h1` 并将 `cmc_method` 设为 `sof` 即为 P0。

`pixel_high`、`pixel_low`、`pixel_unconfirmed` 分别控制三个阶段，旧 SMP 已显式指定，单改 `pixel_geometry` 不会覆盖它们。`mdrm_enabled` 控制低分融合，`mdrm_motion_xyah` 可指定独立 XYAH 运动参考，默认关闭。关闭 E3b 与 Half 后仍保留 MDRM 和 Pixel。复现原始 ByteTrack 或历史 SA-SIoU 组合需要使用对应版本的实现。

- `pakf_s1` 令中心测量噪声协方差系数保持为 `f = max(1e-6, 1 - score ** 0.1)`，宽高系数为 `sqrt(f)`。检测分数限制在 [0, 1]。关闭时四项都用 `f`。过程噪声规则和 MDRM 的零分投影不变。
- `output_bound` 先分别取整左上角、宽和高，再将左上角向左、向上各移动 2 像素，保持取整后的右下边界。裁切到当前图像内，宽高至少 1 像素。返回数组前四列仍为 XYXY，坐标为整数值。关闭时返回原始浮点框。该操作不写回轨迹状态，导出 MOT 时无需再次修正。

### 低分匹配与更新

- `mdrm_history`（E3b）在低分关联代价上增加 `max(0, track_thresh - 历史均分)`。均分只统计连续段内此前成功关联的检测，不计建轨检测。没有历史时不加惩罚，重激活后从本次匹配重新累计。
- `low_half_update`（Half）只对已匹配的低分检测减半八维状态修正量。协方差在原后验上补回先验与后验之差的四分之一。检测分数及原始匹配 IoU 保持不变。

旧 SMP 中两项均启用。`low_update_mode: null` 继承 `low_half_update`，显式设为 `always`、`never` 或 `conditional` 则覆盖它。高分、未确认和重激活匹配不使用 Half 减半。

### 可选的 Lifecycle L3 Side

`lifecycle_side` 在 YAML 和构造函数中均默认关闭，关闭时不创建共现历史。A 的代价尺度与 Side 不兼容。需要复现 L3 时，先移除 `association_a` 并恢复旧关联参数，再将 `boxmot/configs/trackers/bytetrack.yaml` 中的对应配置改为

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
