# PLAS C++/CUDA 实现状态

## 当前状态

已完成 xmake + C++20 + CUDA 13 + NVIDIA CCCL 版本的 PLAS 核心复刻，并完成正确性验证、PLY 数据验证、Python README 风格实验、性能优化和中文文档。

文档入口：

- 根目录 `README.md`
- `docs/PLAS_CPP_CUDA_REPORT.md`
- `docs/CUDA_PROGRAMMING_GUIDE.md`
- `docs/PERFORMANCE_COMPARISON.md`

## 已实现内容

- xmake 构建入口：
  - 根目录 `xmake.lua`；
  - `src/core/xmake.lua` 定义核心库；
  - `src/tools/xmake.lua` 定义命令行工具；
  - `tests/xmake.lua` 定义测试目标。
- 公开 C++ API：
  - Host owning result API；
  - Host caller-owned output buffer API；
  - CUDA device pointer API，支持传入 `cudaStream_t`，返回前同步该 stream。
- CUDA 实现：
  - Kornia 风格 separable Gaussian low-pass filter；
  - Gaussian 权重 constant memory fast path；
  - roll；
  - blocky mapping / unmapping；
  - 4-way assignment，枚举 24 个排列；
  - CUB `DeviceReduce::Sum` L2 距离归约；
  - Thrust `sequence + shuffle` 生成 native 随机排列。
- 命令行工具：
  - `plas_benchmark`
  - `plas_sort_ply`
  - `plas_trace_compare`
  - `plas_replay_runner`

## 分层结果

核心库和实验/测试支持已分层：

| 层级 | 目标 | 说明 | 依赖 |
| --- | --- | --- | --- |
| Core | `plas_cuda` | 公开 C++/CUDA 库，不包含 replay 公开 API | C++20、CUDA runtime、CCCL |
| Replay extension | `plas_replay_runner` + `include/plas/tools/PlasReplay.h` | 测试扩展 runner，继承核心 CUDA runner 的计划钩子 | Core 依赖 |
| Tools | `plas_benchmark` 等 | 命令行工具 | Core 依赖 |
| Experiments | `experiments/python` | 复现 README 图表 | Python、NumPy、PyTorch、Kornia、Pillow、matplotlib、pandas、OpenCV、click |

`PlasConfig` 中没有 replay 字段。普通使用者只看到正常排序配置；严格一致性验证通过 `experiments/python/compare_replay.py` 和 `plas_replay_runner` 完成。

## 代码结构调整

- `src/core/PlasSorter.cu` 聚焦 CUDA runner、kernel launch、排序流程。
- `src/core/PlasTypes.cpp` 承载 `TensorShape`、border string 和 radius sequence 等纯 C++ 类型函数。
- `src/core/PlasUtilities.cpp` 承载 `computeVad` 和随机 grid 生成。
- replay 逻辑从排序主循环的宏分支移动到 `ReplayCudaPlasRunner` 派生类，核心 runner 只暴露 block plan 钩子。

## 最新实验快照

Runtime over size：

| size | Python CUDA | C++/CUDA | speedup | C++ reorders |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 1.105 s | 0.241 s | 4.59x | 3616 |
| 128 | 1.317 s | 0.422 s | 3.12x | 5328 |
| 256 | 1.668 s | 0.620 s | 2.69x | 6790 |
| 512 | 2.178 s | 1.094 s | 1.99x | 8104 |
| 1024 | 6.150 s | 3.305 s | 1.86x | 9482 |
| 2048 | 33.786 s | 17.826 s | 1.90x | 10601 |

Starry Night：

| side | Python CUDA | C++/CUDA | speedup | Python VAD | C++ VAD |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 457 | 1.648 s | 0.776 s | 2.12x | 1.290009 | 1.291883 |

## 正确性验证

构建与单测：

```text
xmake build
build/linux/x86_64/release/plas_core_tests
All PLAS core tests passed.
```

低通滤波：

```text
experiments/python/compare_lowpass.py --side 8 --channels 3 --filter-x 3 --filter-y 5
count=192
max_abs=1.52587891e-05
mean_abs=1.86543912e-06
```

Replay focused 精确一致性：

```text
experiments/python/compare_replay.py --bin-dir build/linux/x86_64/release --side 16 --min-block-size 4 --min-blur-radius 6 \
  --max-radius-count 0 --max-reorders-per-block-config 0 --seed 42 --atol 0 \
  --stats-atol 1e-2 --stats-rtol 1e-6
plan_block_configs=33
plan_reorders=128
param_max_abs=0
param_mean_abs=0
indices_equal=True
stats_equal=True
stats_max_rel=3.49677894e-07
```

## 同 seed 结论

Native C++ 模式在同一个 seed 下不保证和 Python 输出完全一致。原因是 Python 原版使用 NumPy 和 PyTorch CUDA RNG，C++ native 模式使用 `std::mt19937` 产生 shift，并用 Thrust 生成 block 内随机排列。seed 数值相同不代表随机序列相同。

## 已知边界

- native 模式结果可重复，但不是 PyTorch/NumPy RNG bit-for-bit 复刻。
- direct separable Gaussian blur 仍有进一步优化空间，尤其是大半径。
- 当前测试到 `2048 x 2048`，不再保留更大规模数据作为默认文档口径。
- PLY parser 当前面向仓库提供的 3DGS float-property PLY 数据，不支持 arbitrary property type。
