# CUDA 编程入门与本项目实现导读

本文面向刚接触 CUDA 的读者，目标是帮助你看懂本项目的 CUDA 实现。它不会覆盖 CUDA 的所有语法细节，而是先建立必要概念，再把这些概念对应到 `src/core/PlasSorter.cu` 中的 PLAS 排序流程、kernel、CUB reduction、Thrust shuffle、constant memory 和性能优化点。

如果你已经熟悉 CUDA，可以直接阅读“本项目的 CUDA 执行流程”和“性能优化点”。

## 1. CUDA 在解决什么问题

CPU 擅长复杂控制逻辑和少量强线程，GPU 擅长把同一种简单计算同时应用到大量数据上。PLAS 排序中有很多“对每个像素、每个通道、每个 block、每组 4 个位置重复做相同计算”的步骤，很适合放到 GPU 上并行执行。

CUDA C++ 的基本写法是：

```text
CPU 端准备数据和参数
CPU 启动一个 GPU kernel
GPU 上很多 thread 同时执行这个 kernel
CPU 检查错误、读取结果或继续启动下一个 kernel
```

在本项目中，公开 API 仍然是普通 C++ 类 `PlasSorter`。真正的 CUDA 执行器是 `src/core/PlasSorter.cu` 内部的 `CudaPlasRunner`。

## 2. 必须先理解的 CUDA 概念

### 2.1 Host 和 device

CUDA 文档通常把 CPU 侧叫 host，把 GPU 侧叫 device。

- host memory：普通 C++ `std::vector` 等对象所在内存。
- device memory：GPU 可直接访问的内存，本项目主要用 `thrust::device_vector` 管理。
- host-to-device：把输入从 CPU 拷到 GPU。
- device-to-host：把 GPU 结果拷回 CPU。

本项目同时提供 host API 和 device API。host API 会把输入从 CPU 拷到内部 device buffer，排序都在 device 上做，最后把 `params` 和 `gridIndices` 拷回 host。device API 接受调用者已经分配好的 CUDA device pointers，输入和输出 payload 都留在 device 上，只返回少量 metadata 到 host。

### 2.2 Kernel

带 `__global__` 的函数是 CUDA kernel。它由 host 启动，在 device 上并行执行。例如：

```text
horizontalBlurKernel<<<gridSize, blockSize>>>(...)
```

尖括号里的两个参数不是模板参数，而是 CUDA kernel launch 配置：

- `blockSize`：每个 CUDA block 里有多少 thread。
- `gridSize`：启动多少个 CUDA block。

本项目中常见写法是：

```text
kernel<<<divUp(count, kThreadCount), kThreadCount>>>(...)
```

意思是：一共要处理 `count` 个元素，每个 block 放 `kThreadCount` 个 thread，需要多少个 block 就向上取整。

### 2.3 Thread 的编号方式

kernel 里经常出现：

```text
idx = blockIdx.x * blockDim.x + threadIdx.x
```

这行把二维的“第几个 block、block 内第几个 thread”转换成全局一维编号。之后每个 thread 只处理 `idx` 对应的数据。超过有效范围的 thread 会直接返回：

```text
if (idx >= count) return
```

这个模式在本项目的 blur、roll、block mapping 和 reorder kernel 中都能看到。

### 2.4 Grid、block 和 warp

CUDA 的层次可以简单理解为：

- grid：一次 kernel launch 产生的所有线程。
- CUDA block：grid 中的一组线程，同一个 block 内线程更容易协作。
- thread：实际执行代码的最小单位。
- warp：硬件调度单位，通常 32 个 thread 一组。

本项目没有写复杂的 shared memory 协作逻辑，主要使用“每个 thread 独立处理一个元素或一个小 assignment”的模型。这样代码更容易验证，也更适合教学阅读。

### 2.5 同步和错误检查

CUDA kernel launch 通常是异步的：host 发出任务后不会立刻等待它执行完。常见同步点包括：

- `cudaDeviceSynchronize()`：等待 device 上已提交工作完成。
- device-to-host 拷贝：读取 GPU 结果时通常会等待相关计算完成。
- 某些内存分配或释放：可能引入隐式同步。

本项目每次 kernel launch 后都会调用 `cudaGetLastError()` 检查启动错误，并通过 `PLAS_CHECK_CUDA` 把 CUDA 错误转换成 C++ 异常。

## 3. PLAS 排序和 CUDA 的对应关系

PLAS 的目标不是按数值大小排序一维数组，而是把高维参数重新排列到二维网格上，让相邻位置尽量平滑。直觉流程是：

```text
当前网格 params
  -> 高斯模糊得到 target
  -> 随机 roll，避免固定 block 边界
  -> 切成 block-major 布局
  -> block 内反复做 4-way assignment
  -> 写回二维网格
  -> 半径逐步变小，继续优化局部细节
```

`CudaPlasRunner` 负责外层流程：

1. 从 host input 或 device input 准备内部 device 参数 buffer。
2. 初始化 `gridIndices`，记录每个网格位置当前对应的原始元素编号。
3. 根据图像边长生成 blur radius 序列。
4. 对每个 radius 调用 `reorderPlas`。
5. 按 API 类型写回 host 输出或 device 输出。

核心 CUDA 工作都发生在 `reorderPlas` 和它调用的 helper 中。

## 4. 本项目中的主要 kernel

### 4.1 `generateGridIndicesKernel`

这个 kernel 初始化二维网格索引：

```text
gridIndices[idx] = idx
```

它只处理 `side * side` 个位置，不按 channel 展开，因为索引描述的是网格位置，不是每个通道的值。

### 4.2 `horizontalBlurKernel` 和 `verticalBlurKernel`

这两个 kernel 实现 separable Gaussian blur：

1. `horizontalBlurKernel` 先对每个通道的每一行做横向一维卷积。
2. `verticalBlurKernel` 再对中间结果做纵向一维卷积。

直接做二维卷积时，一个像素需要访问 `kernelX * kernelY` 个邻域点；拆成两次一维卷积后，只需要 `kernelX + kernelY` 次访问。这个优化对大半径 blur 很重要。

边界处理通过 `borderIndexDevice` 完成，支持 constant、reflect、replicate、circular 等模式。每个 thread 负责输出 tensor 中的一个 `(channel, y, x)` 元素。

### 4.3 `rollKernel`

`rollKernel` 对应 PyTorch 中的 `torch.roll`。它把二维网格按 `shiftY` 和 `shiftX` 循环平移。

PLAS 每轮会随机平移当前网格，再切 block。这样做的目的不是改变数据本身，而是改变 block 边界落在哪里，避免算法总是在同一批邻域内交换元素。

这个 kernel 是模板函数，因此同一套逻辑可以用于：

- `float` 参数数据；
- `std::int32_t` 网格索引。

### 4.4 `blockyFromRolledKernel`

PLAS 后续要在每个 block 内做局部 assignment。为了让数据按 block 连续存放，`blockyFromRolledKernel` 会把 rolled 后的二维布局转换成 block-major 布局。

可以把它理解为：

```text
二维网格布局:
  [block0 的一部分][block1 的一部分]...

block-major 布局:
  [block0 的所有元素][block1 的所有元素]...
```

这样 `reorderBlockyKernel` 访问一个 block 内的数据时，地址更集中，索引计算也更直接。

### 4.5 `reorderBlockyKernel`

这是 PLAS 排序的核心 kernel。每个 thread 处理一个 block 内的一组 4 个位置。

对这 4 个位置，它会：

1. 从 `shuffledIndices` 中取出这一组位置。
2. 计算 4 个候选参数到 4 个 target 位置的平方 L2 距离。
3. 枚举 `4! = 24` 个排列。
4. 选择总代价最小的排列。
5. 同时重排 `paramsBlocky` 和 `indicesBlocky`。

因为每组只有 4 个位置，直接枚举 24 种排列比引入复杂 assignment 算法更简单，也很适合 GPU 上大量 thread 并行执行。

### 4.6 `rolledFromBlockyKernel`

这个 kernel 是 `blockyFromRolledKernel` 的反向操作。block 内重排完成后，它把 block-major 布局写回 rolled 后的二维网格。

随后 `reorderPlas` 会再次调用 `rollKernel`，用负的 shift 把网格平移回原坐标系。

## 5. CUB reduction：为什么不用手写求和

每次 block 内重排后，代码都要计算当前 `paramsBlocky` 和 `targetBlocky` 的平方 L2 距离：

```text
sum((paramsBlocky - targetBlocky)^2)
```

这个结果用于判断本轮改进是否足够。如果改进比例小于 `improvementBreak`，native 模式会停止当前 block config 的内部迭代。

这是典型的 reduction：大量元素先各自计算平方差，再把它们累加成一个标量。手写 reduction 容易写出能跑但不够快、边界处理复杂或数值行为难解释的版本。因此本项目使用 CCCL 的 CUB：

```text
cub::DeviceReduce::Sum(...)
```

当前实现还有一个关键点：没有先写出完整的 `squaredBuffer`。代码使用：

```text
thrust::make_zip_iterator(...)
thrust::make_transform_iterator(...)
```

transform iterator 在 CUB 读取元素时即时计算平方差，CUB 直接对这些临时值求和。这样少了一次额外 kernel launch，也少了一整块全局内存写入和读取。

CUB reduction 需要临时存储。第一次调用时传入 `nullptr` 查询需要多少 bytes，然后 resize `tempStorage`，后续重复复用这块空间。这个模式比每轮重新分配更稳定。

需要注意：GPU 并行归约的加法顺序和 CPU/PyTorch 不一定相同。浮点加法不满足严格结合律，因此 L2 距离的最后几位可能不同，但这不代表算法错误。

## 6. Thrust shuffle：native 模式的随机排列

`reorderBlockyKernel` 每次处理 block 内位置时，需要先得到一个随机排列。当前 native 模式使用 Thrust 的通用库算法完成这一步：

```text
thrust::sequence(...)
thrust::shuffle(...)
```

流程是：

1. host 侧用 `std::mt19937` 产生 block shift。
2. `thrust::sequence` 生成 `[0, 1, 2, ..., blockArea - 1]`。
3. `thrust::shuffle` 用 Thrust random engine 打乱这些位置。
4. `reorderBlockyKernel` 每 4 个位置取一组，执行 4-way assignment。

本项目还支持 replay 模式。replay 模式不会重新生成随机排列，而是读取 Python 原版记录下来的 shuffle 序列。这样可以验证 C++/CUDA 实现与 Python 算法在同一随机计划下完全一致。

native 模式和 Python 使用相同 seed 时不承诺 bit-for-bit 一致。原因是 Python 原版使用 NumPy 和 PyTorch CUDA RNG，而本项目 native 模式使用 `std::mt19937` 和 Thrust random engine。seed 数值相同不代表随机序列相同。

## 7. 性能优化点

### 7.1 使用 separable Gaussian blur

高斯模糊被拆成横向和纵向两个 kernel，避免直接二维卷积的乘法级邻域访问。这是当前 blur 阶段最直接的优化。

### 7.2 用 constant memory 存 Gaussian 权重

Gaussian blur 的所有 thread 会反复读取同一组卷积权重。对这种“小数组、只读、所有线程共享”的数据，CUDA constant memory 很合适。当前实现会在权重数组不超过内部上限时，把权重拷到 `__constant__` 数组 `kBlurKernel`，然后调用 `horizontalBlurConstantKernel` / `verticalBlurConstantKernel`。

这不会改变算法结果，只是改变权重读取路径。当前 benchmark 测到 `2048`，该路径可以覆盖当前测试范围。

### 7.3 用 block-major 布局提升局部访问

PLAS 的核心操作发生在 block 内。如果一直使用普通二维布局，一个 block 内的元素可能被二维 stride 分散。转换到 block-major 后，一个 block 的数据连续存放，更适合后续局部重排。

### 7.4 用 CUB + transform iterator 避免中间 buffer

L2 距离计算没有先把每个平方差写入 `squaredBuffer`，而是通过 transform iterator 边读边算，再交给 CUB reduction。这样减少了：

- 一个写中间结果的 kernel；
- 一次全局内存写；
- 一次全局内存读；
- 一块临时 device buffer。

### 7.5 复用 reduction 临时存储

CUB reduction 需要 temporary storage。如果每轮都分配和释放，可能引入同步和 allocator 开销。本项目会在第一次查询后保留 `tempStorage`，后续迭代复用。

### 7.6 减少 host/device 往返

排序主体尽量保持在 GPU 上执行。只有输入上传、最终结果下载，以及每次 L2 reduction 后读取一个 float 标量用于控制逻辑。读取标量仍然会形成同步点，所以这类 host/device 往返要谨慎控制。

### 7.7 让每个 thread 做固定且小的工作

`reorderBlockyKernel` 中每个 thread 只处理 4 个位置的 assignment。它会枚举 24 个排列，但这个规模固定、分支少、数据局部，适合大量 thread 并行。

## 8. 阅读代码的建议顺序

如果你是 CUDA 初学者，建议按下面顺序阅读：

1. `CudaPlasRunner::sort`：先理解外层生命周期。
2. `reorderPlas`：理解一次 radius 下如何 roll、blockify、reorder、unblockify。
3. `horizontalBlurKernel` / `verticalBlurKernel`：从最简单的逐元素 kernel 入手。
4. `rollKernel`：看一维 thread id 如何还原成 `(channel, y, x)`。
5. `blockyFromRolledKernel` / `rolledFromBlockyKernel`：理解布局转换。
6. `reorderBlockyKernel`：最后看核心 assignment。
7. `l2Distance` 和 `reorderBlocky` helper：理解 CUB reduction 和 Thrust shuffle 如何接入自定义 kernel。

不要一开始就从 `reorderBlockyKernel` 读起。它涉及 block-major 布局、shuffle 后的位置分组、4-way assignment 和索引同步更新，先理解前面的数据布局会轻松很多。

## 9. 常见疑问

### 为什么不用一个巨大 kernel 完成所有事情

PLAS 的阶段之间有明确的数据依赖：blur 结果要先生成，roll 后才能 blockify，block 内重排后还要重新计算 L2 距离来决定是否继续。拆成多个 kernel 和库算法调用更容易验证，也便于替换单个阶段做优化。

### 为什么 reduction 和 shuffle 都使用通用库

CUB 和 Thrust 是 NVIDIA CCCL 的组成部分，覆盖了高性能 reduction 和 shuffle 这类基础并行原语。项目内曾经尝试过自定义 permutation kernel，速度更好，但 PLAS 对 shuffle 的要求不是“看起来随机”，而是“block 内每个位置恰好出现一次”。如果随机映射在某些 `blockArea` 下出现重复或遗漏，assignment 会在错误的位置集合上运行，`gridIndices` 也会失去完整排列语义。

当前版本按正确性和维护性优先，恢复 Thrust `sequence + shuffle`。它的代价是每轮 reorder 需要写出 `[0, blockArea)` 并调用一次库 shuffle，性能不如专用置换 kernel；收益是随机输入序列的排列性质清晰，后续 replay 和 VAD 对比更容易解释。

### 为什么 replay 模式还需要存在

native 模式更适合实际运行和性能测试，但它的随机序列不等于 Python 原版。replay 模式把随机计划固定下来，用来证明 CUDA kernel 的算法行为和 Python 版本一致。它是正确性验证工具，不是主要性能路径。

### 下一步还能怎么优化

可以考虑的方向包括：

- blur 阶段使用 shared memory tile 缓存邻域；
- 对通道数固定的场景使用向量化加载；
- 减少每次 L2 scalar 回读造成的同步；
- 对大半径 blur 使用更适合长卷积的近似算法；
- 更系统地用 profiler 分析 memory throughput、occupancy 和 kernel launch 开销。

这些优化都需要用 benchmark 和 replay 验证共同约束，避免为了局部性能破坏算法一致性。
