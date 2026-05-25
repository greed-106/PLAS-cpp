# 性能对比

本文记录 Python PLAS 与 C++/CUDA PLAS 的公平对比方法和当前 RTX 4090 结果。当前实验只测到 `2048 x 2048`，不再保留单独的大尺度图。

## 计时口径

- Python 计时从 tensor 已经在 CUDA device 上之后开始。
- C++ raw benchmark 不计算 raw input 文件 IO。
- Device API 的 payload 输入输出都在 device 上，但排序会因 L2 reduction scalar 回读而同步 host。
- Native C++ 和 Python 使用相同 seed 数值，但随机流不同；VAD 用于质量参考，不要求完全相等。

测试环境：

```text
GPU: NVIDIA GeForce RTX 4090
Driver: 580.159.03
CUDA: 13.0
Seed: 42
Build: xmake release
```

## README 复现实验命令

```bash
xmake f -m release --tools=y --tests=y
xmake build

.venv/bin/python experiments/python/run_readme_experiments.py \
  --bin-dir build/linux/x86_64/release \
  --output-dir experiments/out \
  --start-pow2 6 --end-pow2 12 \
  --vad-start-step 4 --vad-end-step 15 \
  --seed 42
```

该脚本会生成：

- `runtime_over_size.csv` / `runtime_over_size.png`
- `vad_over_break.csv` / `vad_over_break.png`
- `starry_night_*.png` / `starry_night.csv`

## Starry Night

上游 Python 示例的 square grid 构造方式是 flatten 后截断：原始 `512 x 409` 图片共有 `209408` 个像素，脚本取 `floor(sqrt(209408)) = 457`，再取前 `457 * 457` 个像素 reshape 成 `457 x 457`。这不是保持原始空间结构的 crop，所以截断图视觉上会和原图明显不同。Python 和 C++ 均使用 `border_x=reflect, border_y=reflect`。

| image | side | Python CUDA | C++/CUDA | speedup | Python VAD | C++ VAD | C++ reorders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| starry_night | 457 | 1.648 s | 0.776 s | 2.12x | 1.290009 | 1.291883 | 6495 |

## Runtime Over Size

图表：`experiments/out/runtime_over_size.png`

| size | Python CUDA | C++/CUDA | speedup | Python VAD | C++ VAD | C++ reorders |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.105 s | 0.241 s | 4.59x | 59.042225 | 59.156033 | 3616 |
| 128 | 1.317 s | 0.422 s | 3.12x | 23.100000 | 23.146414 | 5328 |
| 256 | 1.668 s | 0.620 s | 2.69x | 9.287298 | 9.296217 | 6790 |
| 512 | 2.178 s | 1.094 s | 1.99x | 3.805819 | 3.796331 | 8104 |
| 1024 | 6.150 s | 3.305 s | 1.86x | 1.594193 | 1.594645 | 9482 |
| 2048 | 33.786 s | 17.826 s | 1.90x | 0.714120 | 0.713424 | 10601 |

2048 下 C++ 仍然约 `1.90x` 快于 Python。随着规模增大，speedup 下降主要因为耗时被 direct separable Gaussian blur 主导；Python PLAS 的主体也在 CUDA kernel 中，而不是 Python 解释器循环。

## VAD Over Break

图表：`experiments/out/vad_over_break.png`

`improvementBreak` 越小，停止条件越宽松，reorder 次数越多。VAD 通常会继续下降，但收益逐渐变小。

| ib_log | improvementBreak | Python CUDA | C++/CUDA | speedup | Python VAD | C++ VAD | C++ reorders |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -2.0 | 0.01 | 0.417 s | 0.203 s | 2.05x | 6.401236 | 8.093500 | 532 |
| -2.5 | 0.003162278 | 0.490 s | 0.256 s | 1.91x | 5.094856 | 5.126455 | 925 |
| -3.0 | 0.001 | 0.708 s | 0.368 s | 1.93x | 4.368176 | 4.346526 | 1863 |
| -3.5 | 0.0003162278 | 1.158 s | 0.628 s | 1.84x | 3.989916 | 3.970135 | 3972 |
| -4.0 | 0.0001 | 2.213 s | 1.093 s | 2.02x | 3.805819 | 3.796331 | 8104 |
| -4.5 | 3.162278e-05 | 4.059 s | 2.271 s | 1.79x | 3.711313 | 3.701470 | 18001 |
| -5.0 | 1e-05 | 8.373 s | 4.301 s | 1.95x | 3.665050 | 3.676447 | 35313 |
| -5.5 | 3.162278e-06 | 15.211 s | 8.264 s | 1.84x | 3.648808 | 3.633161 | 67594 |
| -6.0 | 1e-06 | 26.958 s | 14.071 s | 1.92x | 3.638771 | 3.636556 | 122291 |
| -6.5 | 3.162278e-07 | 42.857 s | 26.151 s | 1.64x | 3.632825 | 3.630363 | 205246 |
| -7.0 | 1e-07 | 65.095 s | 41.452 s | 1.57x | 3.628513 | 3.636626 | 322838 |

## Native Shuffle

当前版本按维护性要求恢复 Thrust `sequence + shuffle`。这不是单纯换一个随机数生成器，而是把“生成随机映射”改回“生成完整位置数组，然后对它做随机排列”。

PLAS 的局部 assignment 假设 block 内每个位置在一次 shuffle 中恰好出现一次。早期自定义随机置换路径的目标是避免每轮 materialize `[0, blockArea)`，因此速度更好；但这种路径必须同时保证：

- 对任意 `blockArea` 都是严格排列，不能出现重复位置或漏掉位置；
- 随机映射不能在截断或取模时产生明显偏置；
- seed 和 reorder counter 组合后不能让相邻轮次出现相关性过强的序列。

这些性质一旦没有被严格证明和测试，错误就不一定表现为 crash，而可能表现为 VAD 偏移、`gridIndices` 覆盖不完整或少数 seed 下结果异常。当前实现选择 Thrust：

```text
thrust::sequence([0, blockArea))
thrust::shuffle(...)
```

这样 block 内输入明确是一个完整排列，算法语义更直接，也更容易和 replay 验证组合。代价是每次 reorder 多一次 sequence 写入和一次库 shuffle，需要保留 `blockArea` 大小的 device buffer；当 `improvementBreak` 很小、reorder 次数达到数万甚至数十万时，native runtime 会比专用置换 kernel 更慢一些。同 seed 仍然只保证 C++ 自身可重复，不保证和 Python/NumPy/PyTorch CUDA RNG bit-for-bit 一致。

## 已完成优化

- Gaussian blur 权重在较大 kernel size 内放入 CUDA constant memory。
- L2 距离改为 CUB 直接归约 Thrust transform iterator，不再落地完整 squared-difference buffer。
- rolled、blocky、shuffle、reduction buffer 在同一个 radius/block size 下复用，减少反复 device allocation。
- 通用 kernel launch 的 thread block size 调整为 `1024`，改善 1024/2048 大尺度吞吐。
