# ByteTrack

`ByteTrack()`、`create_tracker("bytetrack", per_class=False)` 和 CLI 均默认加载当前最佳基线 **SA07 + 原生 SOF**。默认开启 S、A 和 SOF，关闭 NSA，A 不设 IoU 硬门控。每帧向 `tracker.update(dets, img)` 传入对应原图，供 SOF 估计相机运动。

## 关闭 SOF 的四组消融

四组均按 `track_thresh + 0.1` 建轨。默认高分关联要求分数大于 0.6，新建轨迹要求至少 0.7。0.65 的检测框可以续接已有轨迹。

将 `boxmot/configs/trackers/bytetrack.yaml` 的 `cmc_method.default` 设为 `null`，再按下表切换 S 和 A。四组均沿用原版 ByteTrack 的基础观测噪声，普通匹配、重激活及尺寸更新均不按检测置信度缩放。检测分数仍用于分池、关联和历史统计。S 和 A 单独启用时尚无新门限下的成绩。

|组合|motion_s|association_a|MOTP ↑|MOTA ↑|IDSW ↓|IDF1 ↑|HOTA ↑|AssA ↑|FP ↓|FN ↓|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|B07|false|false|74.022|44.717|2054|59.250|46.726|51.928|48633|76204|
|S|true|false|—|—|—|—|—|—|—|—|
|A|false|true|—|—|—|—|—|—|—|—|
|SA07|true|true|74.347|46.711|1421|61.437|48.034|54.411|41976|78916|

VisDrone-MOT test-dev，PSBCG 检测缓存，17 条序列共 6635 帧，30 FPS，`per_class=False`。TrackEval 使用 pedestrian、car、van、truck、bus 五类的 `cls_comb_det_av`。检测分界 0.1/0.6，高分代价门限 0.9，缓冲 30 帧。四组消融均关闭 CMC。test-dev 参与选型，跨数据集泛化尚未验证。

SA07 相对同源码基线 B07 减少 633 次身份切换和 6657 个 FP，增加 2712 个 FN。

在 Python 中可单独切换三个开关。

```python
from boxmot import ByteTrack

tracker = ByteTrack()  # SA07 + 原生 SOF
sa07 = ByteTrack(cmc_method=None)
b07 = ByteTrack(motion_s=False, association_a=False, cmc_method=None)
```

## 短时运动记忆与尺寸观测 S

`motion_s` 启用时支持 `cmc_method=None` 或 `"sof"`。关闭 S 后使用原生八维 XYAH。

S 在 XYAH 状态后增加两维短时位移，预测时每帧保留一半，并与中心位置共享过程扰动。首轮已确认活跃轨迹匹配时，计算其他高分框在四条边上的覆盖并集。覆盖比对侧更高且向内收缩的边为宽高比和高度增加联合观测噪声。低分、重激活和未确认更新仍用原观测规则。

## 默认开启的 SOF 相机运动补偿

默认 `cmc_method.default` 为 `sof`，`motion_s.default` 和 `association_a.default` 均为 `true`。以下沿用上表评估协议，只切换 SOF。比例指标差值单位为百分点，计数为次数。

|组合|MOTP ↑|MOTA ↑|IDSW ↓|IDF1 ↑|HOTA ↑|AssA ↑|FP ↓|FN ↓|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|SA07|74.347|46.711|1421|61.437|48.034|54.411|41976|78916|
|SA07 + 原生 SOF|74.553|47.781|815|64.988|50.429|58.801|43553|75490|
|差值|+0.207|+1.070|−606|+3.551|+2.395|+4.390|+1577|−3426|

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

`association_a=False` 回到 IoU 关联，高分和未确认阶段融合检测分数，低分完整更新，输出当前检测类别。

::: boxmot.trackers.bytetrack.bytetrack.ByteTrack
