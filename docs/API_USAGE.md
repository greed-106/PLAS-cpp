# API 使用说明

本文说明 PLAS-cpp 作为 C++ 库时的公开接口、数据布局、配置项和命令行工具。

## 数据布局

排序输入是 contiguous CHW square tensor：

```text
params[(channel * side + y) * side + x]
```

总元素数为 `channels * side * side`。`gridIndices` 的元素数为 `side * side`，含义是：

```text
gridIndices[outputCell] = originalInputCell
```

也就是说，它描述“输出网格中的这个位置来自原始输入的哪个 cell”。PLY 工具正是用这个方向去重排原始 vertex rows。

## 主要类型

### `plas::TensorShape`

```cpp
struct TensorShape {
  int channels;
  int side;
};
```

当前只支持 square grid，不支持任意 stride。常见 channel 数：

- `3`：RGB sort key；
- `6`：3DGS 示例中的位置 + 颜色 sort key。

### `plas::PlasConfig`

常用字段：

- `minBlockSize`：最小 block size，必须是正偶数，排序时不能大于 `side`。
- `minBlurRadius`：最小 blur radius，必须为正数。
- `improvementBreak`：当前 block config 的相对 L2 改进小于该值时停止内部 reorder。值越小，越愿意继续接受微小改进，因此通常 reorder 更多、耗时更长。
- `borderTypeX` / `borderTypeY`：低通滤波边界模式。
- `useSeed` / `seed`：native C++ 随机流的 seed。

Python replay plan 是测试支持功能，不属于公开核心配置。需要精确一致性验证时使用仓库里的 `experiments/python/compare_replay.py`。

### `plas::SortMetadata`

buffer API 和 device API 返回 metadata：

- `elapsedMilliseconds`：排序主体耗时。
- `totalReorders`：总 reorder 次数。
- `stats`：每轮 reorder 的调试/验证统计。

### `plas::SortResult`

owning host API 返回 `SortResult`，它继承 `SortMetadata`，并额外持有：

- `params`：排序后的 CHW 参数；
- `gridIndices`：输出格子到原始输入格子的映射。

## Host API

### Owning result

```cpp
plas::PlasSorter sorter(config);
plas::SortResult result = sorter.sortHost(params, shape);
```

适合简单使用。输入在 host，输出也在 host，由 `SortResult` 自己分配。

### Caller-owned buffer

```cpp
std::vector<float> output(shape.elementCount());
std::vector<std::int32_t> indices(shape.gridElementCount());

plas::SortMetadata info = sorter.sortHost(
    params,
    output,
    indices,
    shape);
```

适合调用方复用输出内存，减少反复分配。

`output` 可以和 `params` 指向同一块 float 内存；`indices` 必须是单独的 `int32_t` 缓冲。

## Device API

```cpp
cudaStream_t stream = nullptr;
plas::SortMetadata info = sorter.sortDevice(
    deviceParams,
    deviceOutputParams,
    deviceOutputGridIndices,
    shape,
    stream);
```

要求：

- `deviceParams` 指向 CUDA device memory，大小为 `shape.elementCount()` 个 `float`。
- `deviceOutputParams` 指向 CUDA device memory，大小相同。
- `deviceOutputGridIndices` 指向 CUDA device memory，大小为 `shape.gridElementCount()` 个 `int32_t`。
- 指针不能为空。

语义：

- 输入和输出 payload 不会整块回传 host。
- 当前实现内部仍会使用 scratch device buffers。
- 调用是 host-blocking：每轮 L2 reduction 后需要读取一个 float 标量决定是否停止。这个同步需求来自 PLAS 的算法控制流；当前 API 也选择在返回 metadata 前同步 stream。
- `stream` 会用于主要 kernel、CUB reduction 和 device copy；函数返回前会同步该 stream。
- `deviceOutputParams` 可以和 `deviceParams` alias；`deviceOutputGridIndices` 必须是单独的 `int32_t` device buffer。

## Low-pass API

Host：

```cpp
std::vector<float> target = sorter.lowPassFilterHost(params, shape, filterX, filterY);
```

Device：

```cpp
sorter.lowPassFilterDevice(deviceParams, deviceTarget, shape, filterX, filterY, stream);
```

这些接口主要用于验证低通滤波是否与 Python/Kornia 对齐。

## 辅助函数

```cpp
float vad = plas::computeVad(result.params, shape);
std::vector<float> random = plas::generateRandomColorGrid(side, 3, 42);
std::vector<int> radii = plas::radiusSequence(side, minBlurRadius);
```

## xmake 集成

源码树内：

```lua
add_deps("plas_cuda")
```

当前主构建入口是 xmake：

```bash
xmake f -m release --tools=y --tests=y
xmake build
```

新文档和测试优先使用 xmake。

## 命令行工具

### `plas_sort_ply`

```bash
plas_sort_ply --input in.ply --output out.ply \
  --min-block-size 16 --min-blur-radius 1 --seed 42
```

支持参数：

- `--max-vertices N`
- `--max-radius-count N`
- `--max-reorders-per-block-config N`
- `--no-shuffle`

### `plas_benchmark`

支持：

- runtime-over-size；
- raw float32 input；
- VAD-over-break。

常用参数：

- `--border-x constant|reflect|replicate|circular`
- `--border-y constant|reflect|replicate|circular`
- `--output-f32 PATH`
- `--output-indices-i32 PATH`
- `--output-stats-csv PATH`

Replay 不属于 `plas_benchmark` 的公开路径。需要 Python 精确随机计划复现时，使用测试/验证工具 `plas_replay_runner`，或直接运行 `experiments/python/compare_replay.py`。

### `plas_trace_compare`

用于导出低通滤波和小规模 trace，对齐 Python 调试脚本。

### `plas_replay_runner`

测试支持工具，只在 `xmake f --tools=y` 时构建。它通过 `include/plas/tools/PlasReplay.h` 调用 replay 扩展入口，不会出现在核心 `PlasConfig` 中。
