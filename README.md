# PLAS-cpp

PLAS-cpp 是 Python [PLAS](https://github.com/fraunhoferhhi/PLAS) 的 C++20/CUDA 复刻版本。它把 `C x side x side` 的多维向量网格重新排列成局部更平滑的二维布局，适用于 RGB 像素排序、3D Gaussian Splatting sort key 排序，以及需要输出 `gridIndices` 的 C++/CUDA 工作流。

核心库 target 是 `plas_cuda`。普通使用核心库不需要 Python、Pillow、OpenCV、matplotlib 或 PyTorch；这些只属于实验复现层。

## 能力概览

- Host API：输入输出在 CPU host 内存，可返回 owning result，也可写入调用方 buffer。
- Device API：输入输出 payload 保持在 CUDA device memory，避免整块 tensor 回传 host。
- CUDA 实现：Gaussian low-pass、roll、block-major mapping、4-way assignment、CUB reduction、Thrust native shuffle。
- PLY 工具：读取 3DGS float-property PLY，按 PLAS grid indices 重排完整 vertex rows。
- Benchmark/实验：复现 Python README 中的 Starry Night、runtime-over-size、VAD-over-break 图表；runtime 图覆盖 `64` 到 `2048`。
- Replay 验证：作为测试支持功能独立在 `plas_replay_runner` 中，不暴露在核心 `PlasConfig`。

## 依赖与分层

本项目刻意把“面向使用的核心库”和“面向完整测试/复现的实验环境”分开，避免最终用户为了链接排序库安装 Python 图像处理栈。

| 层级 | 入口 | 适合场景 | 依赖边界 |
| --- | --- | --- | --- |
| Core | `plas_cuda` | C++ 项目直接调用 host/device API | C++20、CUDA runtime、NVIDIA CCCL |
| Tools | `plas_benchmark`、`plas_sort_ply`、`plas_trace_compare`、`plas_replay_runner` | 性能测试、PLY 排序、正确性追踪 | Core 依赖，不需要 Python |
| Experiments | `experiments/python/run_readme_experiments.py` | 复现 README 风格图表，和 Python PLAS 做对照 | Python、NumPy、PyTorch、Kornia、Pillow、matplotlib、pandas、OpenCV、click |

普通 C++ 使用者推荐只构建 Core：

```bash
xmake f -m release --tools=n --tests=n
xmake build plas_cuda
```

需要完整工具和测试时使用 Tools preset：

```bash
xmake f -m release --tools=y --tests=y
xmake build
build/linux/x86_64/release/plas_core_tests
```

需要复现实验时再安装 Python 依赖：

```bash
.venv/bin/pip install -r experiments/python/requirements-repro.txt
```

## 构建方式

核心依赖：

- xmake 3.0+
- C++20 compiler
- CUDA 13
- NVIDIA CCCL

普通开发构建：

```bash
xmake f -m release --tools=y --tests=y
xmake build
build/linux/x86_64/release/plas_core_tests
```

## 快速使用

Host convenience API：

```cpp
#include <plas/core/PlasSorter.h>

plas::TensorShape shape{.channels = 3, .side = 512};
std::vector<float> keys = loadKeys(); // CHW, size = 3 * 512 * 512

plas::PlasConfig config;
config.useSeed = true;
config.seed = 42;

plas::PlasSorter sorter(config);
plas::SortResult result = sorter.sortHost(keys, shape);
```

Device API：

```cpp
plas::SortMetadata info = sorter.sortDevice(
    deviceKeysIn,
    deviceKeysOut,
    deviceGridIndicesOut,
    shape,
    stream);
```

`deviceGridIndicesOut` 的方向是：

```text
gridIndices[outputCell] = originalInputCell
```

Device API 的 payload 输入输出都在 device 上，但当前调用是 host-blocking：PLAS 每轮 reorder 后需要读取一个 L2 reduction 标量决定是否继续，函数返回前会同步传入的 stream。

## 算法停止条件

PLAS 每轮 reorder 后计算相对 L2 改进：

```text
improvementFactor = 1 - currentDistance / previousDistance
```

当 `improvementFactor < improvementBreak` 时，当前 block config 停止。`improvementBreak` 越小，算法越愿意接受很小的改进并继续 reorder，所以通常 VAD 更低、耗时更长。它是局部收敛启发式，不是全局最优证明。

## Python README 风格实验

实验环境：

```text
GPU: NVIDIA GeForce RTX 4090
Driver: 580.159.03
CUDA: 13.0
Seed: 42
```

生成命令：

```bash
.venv/bin/python experiments/python/run_readme_experiments.py \
  --bin-dir build/linux/x86_64/release \
  --output-dir experiments/out \
  --start-pow2 6 --end-pow2 12 \
  --vad-start-step 4 --vad-end-step 15 \
  --seed 42
```

### Starry Night

上游 Python 示例不是按图片宽高保持空间结构裁剪，而是把 `512 x 409` 图片展平成一维数组，取前 `457 * 457` 个像素，再 reshape 成 `457 x 457` square grid。因此截断图的视觉结构和原图会明显不同，这是复现实验口径导致的，不是 C++ 排序错误。Python 和 C++ 都使用 `reflect/reflect` low-pass border。

| 原图截断 | Python PLAS | C++/CUDA PLAS |
| --- | --- | --- |
| ![](experiments/out/starry_night_truncated.png) | ![](experiments/out/starry_night_python_plas.png) | ![](experiments/out/starry_night_cpp_plas.png) |

| image | side | Python CUDA | C++/CUDA | speedup | Python VAD | C++ VAD | C++ reorders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| starry_night | 457 | 1.648 s | 0.776 s | 2.12x | 1.290009 | 1.291883 | 6495 |

### Runtime over size

![](experiments/out/runtime_over_size.png)

| size | Python CUDA | C++/CUDA | speedup | Python VAD | C++ VAD | C++ reorders |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.105 s | 0.241 s | 4.59x | 59.042225 | 59.156033 | 3616 |
| 128 | 1.317 s | 0.422 s | 3.12x | 23.100000 | 23.146414 | 5328 |
| 256 | 1.668 s | 0.620 s | 2.69x | 9.287298 | 9.296217 | 6790 |
| 512 | 2.178 s | 1.094 s | 1.99x | 3.805819 | 3.796331 | 8104 |
| 1024 | 6.150 s | 3.305 s | 1.86x | 1.594193 | 1.594645 | 9482 |
| 2048 | 33.786 s | 17.826 s | 1.90x | 0.714120 | 0.713424 | 10601 |

2048 下 C++ 仍然约 `1.90x` 快于 Python。随着规模增大，speedup 下降主要因为耗时被 direct separable Gaussian blur 主导；Python 版本实际调用 PyTorch/Kornia CUDA kernel，并不是 Python 解释器循环。

### VAD over improvementBreak

![](experiments/out/vad_over_break.png)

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

`ib_log=-2` 时 Python 和 C++ VAD 差距较大，排查结论是高阈值早停和随机计划共同导致的敏感性。`improvementBreak=1e-2` 只做约 500 次 reorder，局部随机 shift/shuffle 对最终 VAD 的影响还没有被后续迭代平均掉；同一个 seed 数值也不代表 Python 和 C++ 使用同一条随机序列。多 seed 检查中 Python 有时更低，C++ 也有时更低；当阈值降到 `1e-3` 及以下，二者 VAD 基本贴合。

## 当前优化

已经完成的性能修复：

- Native shuffle 使用 Thrust `sequence + shuffle`，避免维护自定义随机排列算法。
- Gaussian blur 权重在较大 kernel size 内放入 CUDA constant memory，降低所有线程重复读取同一组权重的开销。
- L2 距离用 CUB 直接归约 transform iterator，避免写出完整 squared-difference buffer。
- rolled、blocky、shuffle、reduction scratch buffers 在同一 radius/block size 下复用，减少反复分配。
- 通用 kernel block size 调整到 `1024` threads，以改善 1024/2048 大尺度场景的吞吐。

Native shuffle 这里的取舍需要单独说明：PLAS 的 `reorderBlockyKernel` 要求 block 内位置是一个完整排列，否则某些位置会重复参与 assignment，某些位置会被漏掉，`gridIndices` 也会随之偏离“输出格子来自哪个原始格子”的语义。早期自定义随机置换路径试图用轻量随机映射直接生成位置序列，速度更好，但需要证明任意 `blockArea` 下都严格无重复、无遗漏，而且随机性不会引入明显偏置。当前版本改成先生成 `[0, blockArea)`，再交给 Thrust 做 shuffle，正确性和可维护性更清晰。代价是每次 reorder 多一次 sequence 初始化和一次库 shuffle，保留一个 `blockArea` 大小的 device buffer；在 reorder 次数非常多时，它会比专用置换 kernel 慢一些。

## PLY 工具

```bash
build/linux/x86_64/release/plas_sort_ply \
  --input data/test-binary.ply \
  --output out/plas_sorted.ply \
  --min-block-size 16 \
  --min-blur-radius 1 \
  --seed 42
```

当前 PLY reader 面向仓库中使用的 3DGS 数据：vertex properties 需要全部是 `float` / `float32`，支持 ASCII 和 binary little-endian。

## xmake 集成

源码树内：

```lua
add_deps("plas_cuda")
```

当前主构建入口是 xmake。

## 同 seed 说明

Native C++ 模式中，同一个 seed 只保证 C++ 实现自身可重复，不保证和 Python 输出完全一致。Python 原版使用 NumPy/PyTorch CUDA RNG；C++ native 模式使用 `std::mt19937` 产生 shift，并用 Thrust 生成 block 内随机排列。严格一致性使用 `experiments/python/compare_replay.py`，它会让 Python 记录随机计划，再由 `plas_replay_runner` 复现。

当前 replay 验证覆盖 focused small/trace cases：

```text
param_max_abs=0
indices_equal=True
stats_equal=True
stats_max_rel=3.49677894e-07
```

长流程 native 跑法不应按 bit-for-bit 对齐解释；随机流、浮点归约顺序和局部 assignment 的 tie/近 tie 都会让最终排列出现合理差异。

## 文档导航

- [中文报告](docs/PLAS_CPP_CUDA_REPORT.md)
- [CUDA 编程入门与本项目实现导读](docs/CUDA_PROGRAMMING_GUIDE.md)
- [PLAS 算法流程与实现细节](docs/PLAS_ALGORITHM_AND_IMPLEMENTATION.md)
- [API 使用说明](docs/API_USAGE.md)
- [正确性验证与复现](docs/VALIDATION_AND_REPRODUCIBILITY.md)
- [性能对比](docs/PERFORMANCE_COMPARISON.md)
- [实现状态快照](docs/IMPLEMENTATION_STATUS.md)

## 重要边界

- 排序输入必须是 contiguous CHW square layout。
- `gridIndices` 方向是输出格子到原始输入格子。
- Device API 当前是 host-blocking。
- Native C++ seed 不等价于 Python/NumPy/PyTorch CUDA 的 bit-for-bit seed。
- 默认 xmake 构建通过 `add_cugencodes("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")` 覆盖常见 NVIDIA 架构；如需改动 CUDA SDK 路径或架构，请在 xmake 配置层调整。
