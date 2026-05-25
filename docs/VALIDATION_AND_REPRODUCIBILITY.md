# 正确性验证与复现

本文记录如何验证 C++/CUDA 实现与 Python PLAS 的一致性，以及如何复现实验。

## 基础构建和单测

```bash
xmake f -m release --tools=y --tests=y
xmake build
build/linux/x86_64/release/plas_core_tests
```

当前 `plas_core_tests` 覆盖：

- radius sequence；
- low-pass 输出形状和有限值；
- host owning API；
- host caller-owned buffer API；
- device pointer API；
- non-default CUDA stream；
- `gridIndices` permutation；
- invalid config rejection。

核心库最小构建：

```bash
xmake f -m release --tools=n --tests=n
xmake build plas_cuda
```

需要 benchmark、PLY 和 replay runner 时打开 tools：

```bash
xmake f -m release --tools=y --tests=y
xmake build
```

## Low-pass 对齐

```bash
.venv/bin/python experiments/python/compare_lowpass.py \
  --side 8 --channels 3 --filter-x 3 --filter-y 5
```

已验证结果：

```text
count=192
max_abs=1.52587891e-05
mean_abs=1.86543912e-06
```

## Replay 精确一致性

Replay 验证流程：

1. Python 原版 PLAS 运行并记录随机 shift 和 `torch.randperm`。
2. `plas_replay_runner` 读取 replay plan。
3. C++ 执行同样的低通、roll、block mapping、assignment、unmapping。
4. 对比最终参数、索引和每轮统计。

命令：

```bash
.venv/bin/python experiments/python/compare_replay.py \
  --bin-dir build/linux/x86_64/release \
  --side 16 --min-block-size 4 --min-blur-radius 6 \
  --max-radius-count 0 --max-reorders-per-block-config 0 \
  --seed 42 --atol 0 --stats-atol 1e-2 --stats-rtol 1e-6
```

结果：

```text
plan_block_configs=33
plan_reorders=128
param_max_abs=0
param_mean_abs=0
indices_equal=True
stats_equal=True
stats_max_rel=3.49677894e-07
```

Replay 的定位是 focused small/trace correctness check。长流程 full-radius 运行会经过更多浮点归约和更多局部 assignment tie/近 tie；即使算法等价，也可能因为最后几位差异导致后续局部选择分叉。因此 native benchmark 不应该要求 Python 和 C++ bit-for-bit 一致，应该看 VAD、耗时和 replay focused case 的组合证据。

## PLY smoke

```bash
build/linux/x86_64/release/plas_sort_ply \
  --input data/test-binary.ply \
  --output out/plas_sorted_subset.ply \
  --max-vertices 4096 \
  --min-block-size 16 \
  --min-blur-radius 16 \
  --max-radius-count 1 \
  --max-reorders-per-block-config 1
```

期望输出形态：

```text
Loaded 4096 vertices with 14 float properties
Sorted side=64 vertices=4096 ...
Wrote "out/plas_sorted_subset.ply"
```

## 同 seed 结论

Native C++ 模式中，同一个 seed 只能保证 C++ 实现自身可重复，不能保证和 Python 输出完全一致。Python 原版使用 NumPy 和 PyTorch CUDA RNG；C++ native 模式使用 `std::mt19937` 产生 shift，并用 Thrust 生成 block 内随机排列。严格一致性请使用 replay。

Replay 是测试支持能力，不属于核心公开 API：

- 核心 `plas::PlasConfig` 没有 replay 字段；
- 普通 `plas_cuda` 不公开 replay API；
- `plas_replay_runner` 通过测试扩展 runner 使用 replay plan；
- Python 脚本 `experiments/python/compare_replay.py` 负责生成 replay plan 并调用该 runner。

## README 实验复现

```bash
.venv/bin/python experiments/python/run_readme_experiments.py \
  --bin-dir build/linux/x86_64/release \
  --output-dir experiments/out \
  --start-pow2 6 --end-pow2 12 \
  --vad-start-step 4 --vad-end-step 15 \
  --seed 42
```

该脚本复现三类实验：

- Starry Night 主观图；
- runtime-over-size，覆盖 `64` 到 `2048`；
- VAD-over-break。
