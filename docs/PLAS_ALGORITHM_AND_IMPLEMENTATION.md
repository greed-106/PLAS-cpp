# PLAS 算法流程与实现细节

PLAS 是 Parallel Linear Assignment Sorting。它要解决的问题是：把一批高维向量重新排列到二维网格上，让相邻位置的向量尽量相似。对 3DGS 数据来说，每个 Gaussian 可以用位置、颜色等特征组成 sort key，PLAS 输出一个更适合纹理式访问的二维顺序。

## 核心直觉

PLAS 不直接比较两个元素谁大谁小，而是构造一个“平滑目标”：

1. 当前网格是 `params`。
2. 对 `params` 做 Gaussian low-pass，得到 `target`。
3. 如果一个局部 block 中的元素排列更接近 `target`，说明布局更平滑。
4. 在 block 内不断交换元素，降低 `sum((params - target)^2)`。
5. blur radius 从大到小，先优化全局结构，再优化局部细节。

## 主流程

```text
初始化 gridIndices = [0, 1, ..., side*side-1]

for radius in radiusSequence:
  target = GaussianBlur(params, radius)
  blockSize = clampAndAlign(filterSize + 1)

  for blockConfig in repeated random shifts:
    shift params / target / gridIndices
    map shifted tensors to block-major layout

    while improvement >= improvementBreak:
      shuffle block positions
      split shuffled positions into groups of 4
      solve 4-way assignment for every group in every block
      compute new L2 distance

    map block-major layout back to grid
    inverse shift
```

## 4-way assignment

每组 4 个位置会形成一个小的线性分配问题。对 4 个元素来说，所有排列只有 `4! = 24` 种，因此实现直接枚举 24 种排列：

```text
best = argmin_perm sum distance(candidate[i], target[perm[i]])
```

这样做的好处：

- 逻辑简单；
- 不需要通用 Hungarian solver；
- 每个 CUDA thread 可以独立处理一个 group；
- 和 Python 版本的 `solve_assignments_batch_dim` 容易对齐。

## `gridIndices` 的含义

`gridIndices` 跟踪每个输出位置来自哪个原始输入位置：

```text
gridIndices[outputCell] = originalInputCell
```

每次 `params` 在 block 内重排时，`gridIndices` 同步重排。最终 PLY 工具用这个索引去重排原始 PLY vertex rows，而不是只输出 sort key。

## Native 模式和 replay 模式

Native 模式：

- shift 由 C++ `std::mt19937` 生成；
- block 内 shuffle 由 Thrust `sequence + shuffle` 生成；
- 性能更好，结果在同一 C++ 实现中可重复；
- 不保证与 Python/NumPy/PyTorch CUDA 同 seed bit-for-bit 一致。

Replay 模式：

- Python 原版执行时记录所有 shift 和 `torch.randperm`；
- `plas_replay_runner` 读取 replay plan；
- 用同一随机计划执行 CUDA 实现；
- 用于验证最终输出和中间统计是否和 Python 对齐。

当前 replay 验证结果证明：

- final `params` 精确一致；
- final `gridIndices` 精确一致；
- radius、filter size、block size、shift、inner iteration 等整数统计一致；
- L2 distance 和 improvement factor 在浮点归约相对误差范围内一致。

Replay 主要用于 focused small/trace case。长流程 full-radius native 运行会累积更多浮点归约差异和局部 assignment tie/近 tie，最终排列不应按 bit-for-bit 等价要求。

## CUDA 文件导览

`src/core/PlasSorter.cu` 中的主要组件：

- `CudaPlasRunner`：内部执行器，连接 host/device API 和 CUDA kernels。
- `horizontalBlurKernel` / `verticalBlurKernel`：separable Gaussian low-pass。
- `rollKernel`：循环平移网格。
- `blockyFromRolledKernel`：二维布局到 block-major 布局。
- `reorderBlockyKernel`：4-way assignment 核心 kernel。
- `rolledFromBlockyKernel`：block-major 布局写回二维布局。
- `l2Distance`：通过 CUB reduction 计算全局 L2 距离。

## 停止条件

每轮 reorder 后计算：

```text
improvement = 1 - currentDistance / previousDistance
```

当 `improvement < config.improvementBreak` 时，当前 block config 停止。更小的 `improvementBreak` 会做更多轮，通常 VAD 更低，但耗时更高。

直观例子：

```text
previousDistance = 100
currentDistance = 99.99
improvement = 1 - 99.99 / 100 = 0.0001
```

如果阈值是 `1e-3`，`0.0001 < 0.001`，算法认为这轮改进太小，停止当前 block config。如果阈值是 `1e-5`，`0.0001 >= 0.00001`，算法会继续做下一次 reorder。这个停止条件判断的是“继续在当前 block partition 上局部优化是否还值得”，不是全局最优证明。

## Device API 同步行为

Device API 的输入输出 payload 都留在 CUDA device memory，避免把完整 tensor 拷回 host。但当前 API 是 host-blocking：函数返回前会同步传入 stream。

原因是停止条件依赖每轮 L2 reduction 的一个标量结果。这个标量在 device 上由 CUB 归约得到，随后读回 host 计算 `improvement`，决定是否继续下一轮 reorder。因此同步需求来自算法控制流；当前实现又选择在返回 `SortMetadata` 前同步 stream，保证调用者拿到 metadata 时输出和统计都已完成。

如果将来要做异步 API，需要改变 API 契约，例如固定 reorder 轮数、把停止判断搬到 device 侧，或返回可查询的异步句柄。

## 当前边界

- 只支持 contiguous CHW square layout。
- `minBlockSize` 必须是正偶数，排序时不能大于 `side`。
- `minBlurRadius` 必须为正数。
- native seed 不等价于 Python seed；精确一致性使用 replay。
- 低通滤波是 direct separable convolution，仍有进一步优化空间。
