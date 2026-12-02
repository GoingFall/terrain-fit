# Day 1 记录：带方向参数的脊谷生成器

协议 v3 的 Day 1 只有一件事：**造一个方向可控、无异常、定性合理的结构源**，并且这个控制是能被测试证明的，
不是靠肉眼看图。本文记录实现、验收数据与两处口径决定。

## 1. 做法

`tools/gen_ridge.py`

```
ridge_field(size, theta_deg, seed=0, lam_along=220.0, lam_cross=55.0,
            octaves=4, relief=240.0, levels=0, base=40.0, mix=0.15)
```

在旋转坐标系里定义 `u`（沿脊）与 `v`（跨脊），用各向异性 ridged 噪声叠加：

```
h = Σ_o a_o · (1 − |noise(u / (λ_along·f_o), v / (λ_cross·f_o))|),  f_o = 2^o
```

`λ_along=220`、`λ_cross=55` 给出 4:1 的脊线拉长比。归一化后缩放到 `relief`，再加 `base` 抬到海平面以上。

两个可选参数都是为后续实验留的口子：

- `mix`（默认 0.15）：混入各向同性 relief。纯 ridged 叠加会退化成"刻出来的台地"——平原区太平、脊线像刀切，
  与参考图那种"坡面连续、脊线圆钝"的地貌不符。混入少量各向同性分量后，脊线仍是各向异性的，但脊间地面有连续坡度。
- `levels`（默认 0 = 连续）：按 `relief/(levels−1)` 量化。协议里离散尖峰这件事的裁决放在 Day 3，这里只提供开关。

`tools/check_theta.py` 做三项验收，**不依赖人眼**：

1. **方位可控性**。用结构张量 `Jxx/Jyy/Jxy` 求梯度主方向 `φ = ½·atan2(2Jxy, Jxx−Jyy)`，
   脊方位 `= φ + 90°` 折到 `[0,180)`。先做 9 点盒式平滑，否则方块量化会把逐像素梯度打散。
   判定：实测方位与请求方位的误差 ≤ 10°。
2. **单调性**。沿 0/15/30/…/150° 的路径 `unwrap` 后每一步的增量必须为正（允许 −2° 的抖动）。
3. **无异常**。有限值、`relief` 与请求值差 ≤ 1、量化后不同高度数 ≤ 130。

## 2. 验收结果

```
  theta  measured   error  relief  finite
    0.0       1.4     1.4   240.0    True
   15.0      13.6     1.4   240.0    True
   30.0      34.9     4.9   240.0    True
   45.0      51.4     6.4   240.0    True
   60.0      64.4     4.4   240.0    True
   75.0      72.3     2.7   240.0    True
   90.0      95.4     5.4   240.0    True
  120.0     123.2     3.2   240.0    True
  150.0     148.9     1.1   240.0    True

monotone along the requested path: True   (min step 7.9 deg)
max azimuth error 6.4 deg (tolerance 10.0)
quantised field: 120 distinct heights over relief 240.0 (expected ~120 levels)

Day 1 acceptance: PASS
```

误差随角度增大而略增（0° 附近 1.4°，45° 附近 6.4°），原因是方形网格上的对角结构在结构张量里被
各向同性平滑拉偏；仍在容差内，且单调性完好。若 Day 6 的 30/45/60° 外推实验发现误差影响结论，
可把容差收紧到 8° 并提高 `lam_along` 再验一次。

定性检查（`preview/gen/day1_grid.png`，四角度 hillshade + 梯度方位玫瑰）：脊线沿 `theta` 拉长，
梯度方向玫瑰的峰落在 `theta+90°`，与预期一致；没有出现拼接缝、方向突变或数值异常。

## 3. 两处口径决定

**生成器输出连续，对比在量化网格上。** 参考图的坡度直方图是方块量化的产物（86 个坡度值、若干离散尖峰），
连续场在结构上不可能复现那个形状。因此：生成器默认输出连续高度场，`--levels` 只是选项；
凡是与拉斐丽做**描述性统计**对比（坡度直方图、geomorphon 占比），一律先量化再算，两条曲线才可比。

**训练数据用连续版还是量化版，留到 Day 3 裁决。** L2（8× SSIM、梯度方向直方图）和 L3（geomorphon 一致度）
对量化稳健，L1 的 RMSE 对量化敏感——量化会把 1 个方块内的误差放大成 1.0。等四模型都在同一口径下跑起来，
看 L1 与 L2/L3 是否给出矛盾排序，再定最终训练表示。

## 4. 交付物

| 文件 | 作用 |
|---|---|
| `tools/gen_ridge.py` | 方向脊谷场，`theta` + `--levels` + `--mix` |
| `tools/check_theta.py` | 方位误差 / 单调性 / 数值异常三项验收 |
| `tools/gen_view.py` | hillshade + 梯度方位玫瑰 |
| `preview/gen/day1_grid.png` | 0/45/90/135° 四角度对照图 |

`geomorphons.py` 保持原样，L3 的类别一致度继续走它，`check_theta.py` 只负责方向可控性，不重复实现。
