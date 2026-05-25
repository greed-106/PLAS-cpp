# PLAS-cpp 中文报告

本文面向第一次接触 PLAS 和 CUDA 实现的读者，解释算法目标、停止条件、CUDA 同步行为、随机数一致性、依赖分层、优化过程和 RTX 4090 实测结果。

## 1. PLAS 在做什么

PLAS 是 Parallel Linear Assignment Sorting。它不是传统意义上的“按大小排序”，而是把一批多维向量重新放到二维网格上，使网格相邻位置的向量尽量相似。

以 RGB 图片为例，每个像素是一个 3 维向量 `(R, G, B)`。输入图片本来有自己的空间结构，但如果我们只关心“把所有像素重新排列成局部颜色平滑的二维图”，PLAS 会输出一个新的像素网格：像素值没变，只是位置变了。对 3D Gaussian Splatting 数据，sort key 可以由位置、颜色等特征组成，排序后的二维顺序更适合纹理式或块状访问。

上游 Python 项目对 PLAS 的核心目标是把 multi-dimensional data 排到 locally smooth 2D grids。我们的 C++/CUDA 版本复刻这个目标，并额外提供 C++ 库 API、device pointer API、PLY 工具和可复现实验脚本。

## 2. 算法直觉

PLAS 每一轮都会先构造一个“目标图”：

1. 当前排列叫 `params`。
2. 对 `params` 做 Gaussian low-pass filter，得到更平滑的 `target`。
3. 如果一个局部 block 内的元素换一种排列后更接近 `target`，说明这个排列更平滑。
4. CUDA kernel 在很多 block 上并行做局部 assignment。
5. blur radius 从大到小：大 radius 先建立粗粒度全局结构，小 radius 再修局部细节。

核心伪代码：

```text
gridIndices = [0, 1, ..., side*side-1]

for radius in coarse_to_fine_radius_sequence:
  target = gaussian_blur(params, radius)
  blockSize = even_clamped(filterSize + 1)

  for blockConfig in random_shifted_block_partitions:
    roll params / target / gridIndices
    convert rolled tensors to block-major layout

    while relative_improvement >= improvementBreak:
      generate a random order of positions inside each block
      split shuffled positions into groups of 4
      solve each 4-way assignment by enumerating 24 permutations
      compute new L2 distance to target

    convert block-major layout back
    inverse roll
```

这里的 `gridIndices[outputCell] = originalInputCell`，也就是“输出网格这个位置来自原始输入哪个位置”。PLY 工具用它重排完整 vertex row，而不是只输出 sort key。

## 3. 为什么是 4-way assignment

局部 assignment 的目标是让 block 内的元素更匹配 block 内的目标向量。通用线性分配问题可以用 Hungarian/LAPJV 一类算法，但 PLAS 这里把问题拆成固定大小的 4 元组：

```text
best_perm = argmin over 24 permutations:
  sum distance(candidate[i], target[perm[i]])
```

4 个元素只有 `4! = 24` 种排列，CUDA thread 可以直接枚举。这比在 GPU 上调用通用 assignment solver 简单得多，分支和内存访问也更可控。代价是它是局部启发式算法，不保证全局最优；PLAS 通过多轮 random shift、coarse-to-fine blur radius 和 repeated reorder 逐步逼近平滑布局。

## 4. 排序什么时候停止

当前实现每次 `reorderBlocky` 后都会计算排序结果与 `target` 的全局 L2 距离：

```text
previousDistance = sum((old_params - target)^2)
currentDistance  = sum((new_params - target)^2)
improvementFactor = 1 - currentDistance / previousDistance
```

停止条件是：

```text
if improvementFactor < improvementBreak:
  stop current block config
```

所以 `improvementBreak` 越小，算法越愿意继续做更多 reorder。例子：

```text
previousDistance = 100
currentDistance  = 99.99
improvementFactor = 0.0001
```

如果 `improvementBreak = 1e-3`，`0.0001 < 0.001`，停止。如果 `improvementBreak = 1e-5`，`0.0001 >= 0.00001`，继续。也就是说，小阈值允许“很小但仍为正”的改进继续触发下一轮。最新实验中 `improvementBreak` 从 `1e-2` 降到 `1e-7` 时，C++ reorder 次数从 `534` 增长到 `307847`。

这不是“已经完全排好序”的数学证明，而是一个收敛启发式：当当前 block partition 下继续局部重排带来的相对 L2 改进低于阈值，就换下一个 random shift / radius，或者结束当前 radius。

## 5. Device API 是同步的吗

当前 `sortDevice` 是 host-blocking API：输入和输出 payload 都留在 CUDA device memory，但函数返回前会同步传入的 `cudaStream_t`。

这件事有两层原因：

- 算法层面：PLAS 每轮 reorder 后要读一个 L2 reduction 标量，决定是否继续。这个控制流依赖让 host 需要看到 `improvementFactor`。
- API 层面：当前 API 承诺返回 `SortMetadata`，其中包含耗时、reorder 次数和每轮 stats。为了让调用者拿到 metadata 时结果已经完成，当前实现会在函数返回前同步 stream。

因此，更准确的说法是：同步需求来自算法的停止条件，当前 device API 又选择了同步返回的实现语义。未来如果要提供完全异步 API，需要改变契约，例如固定 reorder 轮数、把停止判断搬到 device 侧，或只返回一个需要调用者后续查询的异步句柄。

## 6. 同一个 seed 下 Python 和 C++ 完全一致吗

Native 模式下不完全一致。

原因不是 seed 参数没有生效，而是 Python 和 C++ 使用的随机数来源不同：

- Python PLAS 使用 NumPy 和 PyTorch CUDA RNG。
- C++ native 模式使用 `std::mt19937` 产生 shift，并用 Thrust `sequence + shuffle` 在 GPU 上生成 block 内随机排列。

同样的 seed 数值只能保证“各自实现内部可复现”，不能保证 Python 和 C++ 的随机序列 bit-for-bit 一样。因此 native 模式下最终排列、VAD 和 reorder 次数应当接近，但不承诺完全一致。

严格一致性通过 replay 验证：Python 先记录每个 random shift 和每次 `torch.randperm`，C++ 的 `plas_replay_runner` 读取这个 replay plan。当前 focused replay 结果：

```text
plan_block_configs=33
plan_reorders=128
param_max_abs=0
param_mean_abs=0
indices_equal=True
stats_equal=True
stats_max_rel=3.49677894e-07
```

这说明在同输入、同随机选择、同算法步骤的小规模追踪用例下，最终 `params` 和 `gridIndices` 完全一致；L2 distance 统计只允许极小相对误差，因为 PyTorch 和 CUB 的浮点归约顺序不同。长流程 full-radius native 跑法不应该按 bit-for-bit 对齐解释，随机流、浮点归约顺序和局部 assignment 的 tie/近 tie 都可能让最终排列合理分叉。

## 7. Starry Night 为什么截断图不像原图

上游 Python 示例为了把任意图片变成 square grid，采用的是 flatten 后截断：

```text
flat_hwc = image.reshape(-1, 3)
side = int(sqrt(pixel_count))
truncated = flat_hwc[:side * side].reshape(side, side, 3)
```

当前 Starry Night 输入是 `512 x 409`，总像素数 `209408`，所以 `side = 457`。脚本取前 `457 * 457` 个 row-major 像素，再 reshape 成 `457 x 457`。因为原始每行有 `512` 个像素，reshape 后每行变成 `457` 个像素，原来的二维空间关系被重新折行，所以截断图视觉上和原图没有明显关系。这是复现实验口径导致的，不是 C++ 实现问题。

## 8. `ib_log=-2` 的 VAD 差距

`ib_log=-2` 对应 `improvementBreak=1e-2`。这是一个很高的早停阈值，C++ 只做 `534` 次 reorder。此时算法还没有运行足够多的 random shift/shuffle，随机计划对最终 VAD 的影响很大。

多 seed 检查显示差距不是单向偏差：

| seed | Python VAD | C++ VAD |
| ---: | ---: | ---: |
| 0 | 6.445882 | 8.050937 |
| 1 | 8.317033 | 8.284161 |
| 2 | 8.214441 | 6.362604 |
| 3 | 8.360229 | 8.479206 |
| 4 | 8.548640 | 8.172955 |
| 5 | 6.395043 | 8.217859 |
| 6 | 8.278513 | 6.345678 |
| 7 | 8.276909 | 7.948631 |
| 8 | 8.402206 | 6.449481 |
| 9 | 8.223814 | 6.304504 |

Python 有时更好，C++ 有时更好。结论是：高阈值早停下的 VAD 差距主要来自随机计划敏感性，而不是发现了某个固定算法错误。当阈值降低到 `1e-3` 及以下，reorder 次数增加，Python 和 C++ 的 VAD 会快速贴合。

## 9. 大尺度为什么 speedup 会下降

直觉上“C++ 应该比 Python 更快”只在 Python 代码真的执行大量解释器循环时成立。这里的 Python PLAS 主体调用 PyTorch/Kornia CUDA kernel，实际计算同样在 GPU 上。C++ native 的优势主要来自减少框架调度、避免额外 tensor 临时对象、减少 host/device 往返和更直接地复用 scratch buffer。

当 side 变大时，PLAS 的 direct separable Gaussian blur 会成为主导项：

```text
horizontal blur cost ~ channels * side * side * filterSizeX
vertical blur cost   ~ channels * side * side * filterSizeY
```

当前重新测试只覆盖到 `2048 x 2048`，并把小尺度和大尺度合并到同一张 runtime 图中：

| size | Python CUDA | C++/CUDA | speedup | C++ reorders |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 1.105 s | 0.241 s | 4.59x | 3616 |
| 128 | 1.317 s | 0.422 s | 3.12x | 5328 |
| 256 | 1.668 s | 0.620 s | 2.69x | 6790 |
| 512 | 2.178 s | 1.094 s | 1.99x | 8104 |
| 1024 | 6.150 s | 3.305 s | 1.86x | 9482 |
| 2048 | 33.786 s | 17.826 s | 1.90x | 10601 |

2048 下 C++ 仍然约 `1.90x` 快于 Python。

## 10. 已完成优化

排查后确认主要实现开销来自：

- 每个 block config 重复创建/释放多组 `thrust::device_vector`，GPU allocation 可能带来额外同步和调度成本。
- L2 距离先写完整 squared-difference buffer，再调用 CUB reduce，多了一次 kernel launch 和一次全局内存读写。
- Blur kernel 每个 thread 重复从 global memory 读取同一组 Gaussian 权重。

修复后：

- rolled、blocky、shuffle、reduction buffer 在同一 radius/block size 下复用；
- CUB 直接对 Thrust transform iterator 做 reduction，不再落地 squared buffer；
- native shuffle 恢复为 Thrust `sequence + shuffle`，避免维护自定义随机排列算法；
- Gaussian 权重在较大 kernel size 内使用 CUDA constant memory；
- 通用 kernel block size 调整为 `1024` threads，改善 1024/2048 大尺度吞吐。

native shuffle 的改动是一次正确性优先的取舍。PLAS 的 4-way assignment 要求 block 内 shuffle 后的位置序列是完整排列：每个位置恰好出现一次。早期自定义随机映射路径减少了 sequence 初始化和库 shuffle，速度更好，但必须额外证明任意 `blockArea` 下都不会重复、不会漏项，并且取模/截断不会引入明显偏置。否则问题不一定表现成崩溃，而可能表现成少数 seed 的 VAD 异常或 `gridIndices` 覆盖不完整。当前实现用 Thrust 先生成 `[0, blockArea)`，再做 shuffle，排列性质由库算法保证；代价是每次 reorder 多一次 device buffer 写入和一次 shuffle 调用，在极小 `improvementBreak`、reorder 次数很高时会损失一部分 native 性能。

## 11. 依赖分层

核心库保持轻量：

| 层级 | xmake 入口 | 内容 | 依赖 |
| --- | --- | --- | --- |
| Core | `src/core/xmake.lua` | `plas_cuda` C++ library，公开头文件在 `include/plas/core` | C++20、CUDA runtime、CCCL |
| Tools | `src/tools/xmake.lua` | benchmark、PLY、trace、replay runner，工具头文件在 `include/plas/tools` | Core 依赖 |
| Tests | `tests/xmake.lua` | core tests | Core 依赖 |
| Experiments | `experiments/python` | README 图表、Python/C++ 对比 | Python、NumPy、PyTorch、Kornia、Pillow、matplotlib、pandas、OpenCV、click |

Replay 现在不在公开 `PlasConfig` 中。测试/验证工具通过 `CudaPlasRunner` 的虚函数钩子派生出 `ReplayCudaPlasRunner`，公开给工具层的入口是 `include/plas/tools/PlasReplay.h`。

推荐核心库构建：

```bash
xmake f -m release --tools=n --tests=n
xmake build plas_cuda
```

完整工具构建：

```bash
xmake f -m release --tools=y --tests=y
xmake build
```

复现实验：

```bash
.venv/bin/python experiments/python/run_readme_experiments.py \
  --bin-dir build/linux/x86_64/release \
  --output-dir experiments/out \
  --start-pow2 6 --end-pow2 12 \
  --vad-start-step 4 --vad-end-step 15 \
  --seed 42
```

## 12. 实验汇总

Starry Night：

| side | Python CUDA | C++/CUDA | speedup | Python VAD | C++ VAD | C++ reorders |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 457 | 1.648 s | 0.776 s | 2.12x | 1.290009 | 1.291883 | 6495 |

Runtime over size：

| size | Python CUDA | C++/CUDA | speedup | Python VAD | C++ VAD | C++ reorders |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.105 s | 0.241 s | 4.59x | 59.042225 | 59.156033 | 3616 |
| 128 | 1.317 s | 0.422 s | 3.12x | 23.100000 | 23.146414 | 5328 |
| 256 | 1.668 s | 0.620 s | 2.69x | 9.287298 | 9.296217 | 6790 |
| 512 | 2.178 s | 1.094 s | 1.99x | 3.805819 | 3.796331 | 8104 |
| 1024 | 6.150 s | 3.305 s | 1.86x | 1.594193 | 1.594645 | 9482 |
| 2048 | 33.786 s | 17.826 s | 1.90x | 0.714120 | 0.713424 | 10601 |

VAD over improvementBreak：

| ib_log | Python CUDA | C++/CUDA | speedup | Python VAD | C++ VAD |
| ---: | ---: | ---: | ---: | ---: | ---: |
| -2.0 | 0.417 s | 0.203 s | 2.05x | 6.401236 | 8.093500 |
| -3.0 | 0.708 s | 0.368 s | 1.93x | 4.368176 | 4.346526 |
| -4.0 | 2.213 s | 1.093 s | 2.02x | 3.805819 | 3.796331 |
| -5.0 | 8.373 s | 4.301 s | 1.95x | 3.665050 | 3.676447 |
| -6.0 | 26.958 s | 14.071 s | 1.92x | 3.638771 | 3.636556 |
| -7.0 | 65.095 s | 41.452 s | 1.57x | 3.628513 | 3.636626 |

## 13. 参考资料

- NVIDIA CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html
- CUDA Runtime stream API: https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html
- NVIDIA CCCL CUB `DeviceReduce`: https://nvidia.github.io/cccl/cub/api/structcub_1_1DeviceReduce.html
- 上游 Python PLAS: https://github.com/fraunhoferhhi/PLAS
- Self-Organizing Gaussian Grids paper: https://arxiv.org/abs/2312.13299
