#include "plas/core/PlasSorter.h"
#include "plas/tools/PlasReplay.h"

#include <cub/device/device_reduce.cuh>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/random.h>
#include <thrust/sequence.h>
#include <thrust/shuffle.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/tuple.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace plas {
namespace {

constexpr int kThreadCount = 1024;
constexpr int kMaxConstantBlurKernelSize = 8192;

constexpr int kPermutations[24][4] = {
    {0, 1, 2, 3}, {0, 1, 3, 2}, {0, 2, 1, 3}, {0, 2, 3, 1},
    {0, 3, 1, 2}, {0, 3, 2, 1}, {1, 0, 2, 3}, {1, 0, 3, 2},
    {1, 2, 0, 3}, {1, 2, 3, 0}, {1, 3, 0, 2}, {1, 3, 2, 0},
    {2, 0, 1, 3}, {2, 0, 3, 1}, {2, 1, 0, 3}, {2, 1, 3, 0},
    {2, 3, 0, 1}, {2, 3, 1, 0}, {3, 0, 1, 2}, {3, 0, 2, 1},
    {3, 1, 0, 2}, {3, 1, 2, 0}, {3, 2, 0, 1}, {3, 2, 1, 0},
};

__constant__ int kDevicePermutations[24][4];
__constant__ float kBlurKernel[kMaxConstantBlurKernelSize];

struct ReplayBlockConfig {
  int radius = 0;
  int filterSizeX = 0;
  int filterSizeY = 0;
  int blockSize = 0;
  int blockConfig = 0;
  int shiftY = 0;
  int shiftX = 0;
  std::vector<std::vector<int>> shuffles;
};

struct ReplayPlan {
  int side = 0;
  int channels = 0;
  std::vector<ReplayBlockConfig> blockConfigs;
};

struct ReplayOptions {
  std::string planPath;
  bool strict = true;
};

struct SquaredDifferenceFunctor {
  __host__ __device__ float operator()(const thrust::tuple<float, float>& values) const {
    const float diff = thrust::get<0>(values) - thrust::get<1>(values);
    return diff * diff;
  }
};

struct BlockConfigPlan {
  bool stopRadius = false;
  bool replay = false;
  int shiftY = 0;
  int shiftX = 0;
  int replayReorderCount = -1;
  const std::vector<std::vector<int>>* replayShuffles = nullptr;
};

[[nodiscard]] std::string cudaErrorMessage(cudaError_t status, const char* expression) {
  return std::string(expression) + " failed: " + cudaGetErrorString(status);
}

void checkCuda(cudaError_t status, const char* expression) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaErrorMessage(status, expression));
  }
}

#define PLAS_CHECK_CUDA(expr) ::plas::checkCuda((expr), #expr)

[[nodiscard]] int divUp(int value, int divisor) {
  return (value + divisor - 1) / divisor;
}

[[nodiscard]] ReplayPlan loadReplayPlan(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Failed to open PLAS replay plan: " + path);
  }

  ReplayPlan plan;
  std::string line;
  bool sawHeader = false;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream stream(line);
    std::string token;
    stream >> token;
    if (token == "PLAS_REPLAY_V1") {
      sawHeader = true;
    } else if (token == "shape") {
      stream >> plan.channels >> plan.side;
    } else if (token == "block") {
      ReplayBlockConfig entry;
      int shuffleCount = 0;
      stream >> entry.radius >> entry.filterSizeX >> entry.filterSizeY >> entry.blockSize >> entry.blockConfig >>
          entry.shiftY >> entry.shiftX >> shuffleCount;
      if (!stream || shuffleCount < 0) {
        throw std::runtime_error("Invalid replay block line: " + line);
      }
      entry.shuffles.reserve(static_cast<std::size_t>(shuffleCount));
      for (int shuffleIndex = 0; shuffleIndex < shuffleCount; ++shuffleIndex) {
        if (!std::getline(file, line)) {
          throw std::runtime_error("Unexpected end of replay plan while reading shuffle");
        }
        std::istringstream shuffleStream(line);
        std::string shuffleToken;
        int shuffleSize = 0;
        shuffleStream >> shuffleToken >> shuffleSize;
        if (shuffleToken != "shuffle" || shuffleSize <= 0) {
          throw std::runtime_error("Invalid replay shuffle line: " + line);
        }
        std::vector<int> shuffle(static_cast<std::size_t>(shuffleSize));
        for (int& value : shuffle) {
          shuffleStream >> value;
        }
        if (!shuffleStream) {
          throw std::runtime_error("Replay shuffle line has fewer values than declared");
        }
        entry.shuffles.push_back(std::move(shuffle));
      }
      plan.blockConfigs.push_back(std::move(entry));
    } else {
      throw std::runtime_error("Unknown replay plan token: " + token);
    }
  }

  if (!sawHeader) {
    throw std::runtime_error("Replay plan missing PLAS_REPLAY_V1 header");
  }
  if (plan.blockConfigs.empty()) {
    throw std::runtime_error("Replay plan has no block configs");
  }
  return plan;
}

[[nodiscard]] std::vector<float> gaussianKernel(int kernelSize, float sigma) {
  if (kernelSize <= 0) {
    throw std::invalid_argument("Gaussian kernel size must be positive");
  }
  if (sigma <= 0.0F) {
    throw std::invalid_argument("Gaussian sigma must be positive");
  }

  std::vector<float> kernel(static_cast<std::size_t>(kernelSize));
  const float mean = static_cast<float>(kernelSize / 2);
  float sum = 0.0F;
  for (int i = 0; i < kernelSize; ++i) {
    float x = static_cast<float>(i) - mean;
    if (kernelSize % 2 == 0) {
      x += 0.5F;
    }
    const float value = std::exp(-(x * x) / (2.0F * sigma * sigma));
    kernel[static_cast<std::size_t>(i)] = value;
    sum += value;
  }
  for (float& value : kernel) {
    value /= sum;
  }
  return kernel;
}

__device__ int reflectIndexDevice(int index, int size) {
  if (size <= 1) {
    return 0;
  }
  while (index < 0 || index >= size) {
    if (index < 0) {
      index = -index;
    }
    if (index >= size) {
      index = 2 * size - 2 - index;
    }
  }
  return index;
}

__device__ int borderIndexDevice(int index, int size, int borderType) {
  if (borderType == static_cast<int>(BorderType::Circular)) {
    int value = index % size;
    return value < 0 ? value + size : value;
  }
  if (borderType == static_cast<int>(BorderType::Reflect)) {
    return reflectIndexDevice(index, size);
  }
  if (borderType == static_cast<int>(BorderType::Replicate)) {
    return min(max(index, 0), size - 1);
  }
  return (index < 0 || index >= size) ? -1 : index;
}

__global__ void generateGridIndicesKernel(std::int32_t* gridIndices, int side) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = side * side;
  if (idx < count) {
    gridIndices[idx] = idx;
  }
}

__global__ void horizontalBlurKernel(
    const float* input,
    float* output,
    const float* kernel,
    int kernelSize,
    int borderType,
    int channels,
    int side) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = channels * side * side;
  if (idx >= count) {
    return;
  }
  const int x = idx % side;
  const int y = (idx / side) % side;
  const int channel = idx / (side * side);
  const int radius = kernelSize / 2;

  float sum = 0.0F;
  for (int k = 0; k < kernelSize; ++k) {
    const int sourceX = borderIndexDevice(x + k - radius, side, borderType);
    if (sourceX >= 0) {
      sum += input[(channel * side + y) * side + sourceX] * kernel[k];
    }
  }
  output[idx] = sum;
}

__global__ void horizontalBlurConstantKernel(
    const float* input,
    float* output,
    int kernelSize,
    int borderType,
    int channels,
    int side) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = channels * side * side;
  if (idx >= count) {
    return;
  }
  const int x = idx % side;
  const int y = (idx / side) % side;
  const int channel = idx / (side * side);
  const int radius = kernelSize / 2;

  float sum = 0.0F;
  for (int k = 0; k < kernelSize; ++k) {
    const int sourceX = borderIndexDevice(x + k - radius, side, borderType);
    if (sourceX >= 0) {
      sum += input[(channel * side + y) * side + sourceX] * kBlurKernel[k];
    }
  }
  output[idx] = sum;
}

__global__ void verticalBlurKernel(
    const float* input,
    float* output,
    const float* kernel,
    int kernelSize,
    int borderType,
    int channels,
    int side) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = channels * side * side;
  if (idx >= count) {
    return;
  }
  const int x = idx % side;
  const int y = (idx / side) % side;
  const int channel = idx / (side * side);
  const int radius = kernelSize / 2;

  float sum = 0.0F;
  for (int k = 0; k < kernelSize; ++k) {
    const int sourceY = borderIndexDevice(y + k - radius, side, borderType);
    if (sourceY >= 0) {
      sum += input[(channel * side + sourceY) * side + x] * kernel[k];
    }
  }
  output[idx] = sum;
}

__global__ void verticalBlurConstantKernel(
    const float* input,
    float* output,
    int kernelSize,
    int borderType,
    int channels,
    int side) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = channels * side * side;
  if (idx >= count) {
    return;
  }
  const int x = idx % side;
  const int y = (idx / side) % side;
  const int channel = idx / (side * side);
  const int radius = kernelSize / 2;

  float sum = 0.0F;
  for (int k = 0; k < kernelSize; ++k) {
    const int sourceY = borderIndexDevice(y + k - radius, side, borderType);
    if (sourceY >= 0) {
      sum += input[(channel * side + sourceY) * side + x] * kBlurKernel[k];
    }
  }
  output[idx] = sum;
}

template <typename T>
__global__ void rollKernel(const T* input, T* output, int channels, int side, int shiftY, int shiftX) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = channels * side * side;
  if (idx >= count) {
    return;
  }
  const int x = idx % side;
  const int y = (idx / side) % side;
  const int channel = idx / (side * side);
  int sourceY = (y - shiftY) % side;
  int sourceX = (x - shiftX) % side;
  if (sourceY < 0) {
    sourceY += side;
  }
  if (sourceX < 0) {
    sourceX += side;
  }
  output[idx] = input[(channel * side + sourceY) * side + sourceX];
}

template <typename T>
__global__ void blockyFromRolledKernel(
    const T* rolled,
    T* blocky,
    int channels,
    int side,
    int blockSize,
    int numPixelBlocks) {
  const int blockArea = blockSize * blockSize;
  const int numBlocks = numPixelBlocks * numPixelBlocks;
  const int count = numBlocks * channels * blockArea;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }

  const int element = idx % blockArea;
  const int channel = (idx / blockArea) % channels;
  const int blockIndex = idx / (blockArea * channels);
  const int blockY = blockIndex / numPixelBlocks;
  const int blockX = blockIndex % numPixelBlocks;
  const int innerY = element / blockSize;
  const int innerX = element % blockSize;
  const int y = blockY * blockSize + innerY;
  const int x = blockX * blockSize + innerX;
  blocky[idx] = rolled[(channel * side + y) * side + x];
}

template <typename T>
__global__ void rolledFromBlockyKernel(
    const T* blocky,
    T* rolled,
    int channels,
    int side,
    int blockSize,
    int numPixelBlocks) {
  const int blockArea = blockSize * blockSize;
  const int numBlocks = numPixelBlocks * numPixelBlocks;
  const int count = numBlocks * channels * blockArea;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) {
    return;
  }

  const int element = idx % blockArea;
  const int channel = (idx / blockArea) % channels;
  const int blockIndex = idx / (blockArea * channels);
  const int blockY = blockIndex / numPixelBlocks;
  const int blockX = blockIndex % numPixelBlocks;
  const int innerY = element / blockSize;
  const int innerX = element % blockSize;
  const int y = blockY * blockSize + innerY;
  const int x = blockX * blockSize + innerX;
  rolled[(channel * side + y) * side + x] = blocky[idx];
}

__global__ void reorderBlockyKernel(
    float* paramsBlocky,
    std::int32_t* indicesBlocky,
    const float* targetBlocky,
    const int* shuffledIndices,
    int channels,
    int blockArea,
    int numBlocks,
    int groupCount) {
  const int sample = blockIdx.x * blockDim.x + threadIdx.x;
  const int totalSamples = numBlocks * groupCount;
  if (sample >= totalSamples) {
    return;
  }

  const int blockIndex = sample / groupCount;
  const int groupIndex = sample % groupCount;
  int positions[4];
  for (int i = 0; i < 4; ++i) {
    positions[i] = shuffledIndices[groupIndex * 4 + i];
  }

  float distances[4][4];
  for (int candidate = 0; candidate < 4; ++candidate) {
    for (int target = 0; target < 4; ++target) {
      float distance = 0.0F;
      for (int channel = 0; channel < channels; ++channel) {
        const int base = (blockIndex * channels + channel) * blockArea;
        const float diff = paramsBlocky[base + positions[candidate]] - targetBlocky[base + positions[target]];
        distance += diff * diff;
      }
      distances[candidate][target] = distance;
    }
  }

  int bestPermutation = 0;
  float bestDistance = 3.4028234663852886e+38F;
  for (int permutation = 0; permutation < 24; ++permutation) {
    float distance = 0.0F;
    for (int candidate = 0; candidate < 4; ++candidate) {
      distance += distances[candidate][kDevicePermutations[permutation][candidate]];
    }
    if (distance < bestDistance) {
      bestDistance = distance;
      bestPermutation = permutation;
    }
  }

  std::int32_t indices[4];
  for (int outputSlot = 0; outputSlot < 4; ++outputSlot) {
    const int sourcePosition = positions[kDevicePermutations[bestPermutation][outputSlot]];
    indices[outputSlot] = indicesBlocky[blockIndex * blockArea + sourcePosition];
  }

  for (int outputSlot = 0; outputSlot < 4; ++outputSlot) {
    const int destinationPosition = positions[outputSlot];
    indicesBlocky[blockIndex * blockArea + destinationPosition] = indices[outputSlot];
  }

  for (int channel = 0; channel < channels; ++channel) {
    const int base = (blockIndex * channels + channel) * blockArea;
    const float value0 = paramsBlocky[base + positions[kDevicePermutations[bestPermutation][0]]];
    const float value1 = paramsBlocky[base + positions[kDevicePermutations[bestPermutation][1]]];
    const float value2 = paramsBlocky[base + positions[kDevicePermutations[bestPermutation][2]]];
    const float value3 = paramsBlocky[base + positions[kDevicePermutations[bestPermutation][3]]];
    paramsBlocky[base + positions[0]] = value0;
    paramsBlocky[base + positions[1]] = value1;
    paramsBlocky[base + positions[2]] = value2;
    paramsBlocky[base + positions[3]] = value3;
  }
}

class CudaPlasRunner {
public:
  CudaPlasRunner(PlasConfig config, TensorShape shape, cudaStream_t stream = nullptr)
      : config_(std::move(config)),
        shape_(shape),
        stream_(stream),
        nativeSeed_(config_.useSeed ? config_.seed : static_cast<std::uint64_t>(std::random_device{}())),
        rng_(static_cast<std::mt19937::result_type>(nativeSeed_)) {
    validateAndInitialize();
  }

  virtual ~CudaPlasRunner() = default;

  [[nodiscard]] SortResult sortHost(std::span<const float> hostParams) {
    validateHostInput(hostParams);
    thrust::device_vector<float> params(hostParams.begin(), hostParams.end());
    thrust::device_vector<std::int32_t> gridIndices;
    SortMetadata metadata = sortDeviceVector(params, gridIndices);

    SortResult result;
    static_cast<SortMetadata&>(result) = std::move(metadata);
    result.params.resize(shape_.elementCount());
    result.gridIndices.resize(shape_.gridElementCount());
    thrust::copy(params.begin(), params.end(), result.params.begin());
    thrust::copy(gridIndices.begin(), gridIndices.end(), result.gridIndices.begin());
    return result;
  }

  [[nodiscard]] SortMetadata sortHost(
      std::span<const float> hostParams,
      std::span<float> outputParams,
      std::span<std::int32_t> outputGridIndices) {
    validateHostInput(hostParams);
    validateHostOutput(outputParams, outputGridIndices);
    SortResult result = sortHost(hostParams);
    std::copy(result.params.begin(), result.params.end(), outputParams.begin());
    std::copy(result.gridIndices.begin(), result.gridIndices.end(), outputGridIndices.begin());
    SortMetadata metadata;
    metadata.stats = std::move(result.stats);
    metadata.elapsedMilliseconds = result.elapsedMilliseconds;
    metadata.totalReorders = result.totalReorders;
    return metadata;
  }

  [[nodiscard]] SortMetadata sortDevice(
      const float* deviceParams,
      float* deviceOutputParams,
      std::int32_t* deviceOutputGridIndices) {
    validateDevicePointers(deviceParams, deviceOutputParams, deviceOutputGridIndices);

    thrust::device_vector<float> params(shape_.elementCount());
    PLAS_CHECK_CUDA(cudaMemcpyAsync(
        thrust::raw_pointer_cast(params.data()),
        deviceParams,
        shape_.elementCount() * sizeof(float),
        cudaMemcpyDeviceToDevice,
        stream_));
    thrust::device_vector<std::int32_t> gridIndices;
    SortMetadata metadata = sortDeviceVector(params, gridIndices);
    PLAS_CHECK_CUDA(cudaMemcpyAsync(
        deviceOutputParams,
        thrust::raw_pointer_cast(params.data()),
        shape_.elementCount() * sizeof(float),
        cudaMemcpyDeviceToDevice,
        stream_));
    PLAS_CHECK_CUDA(cudaMemcpyAsync(
        deviceOutputGridIndices,
        thrust::raw_pointer_cast(gridIndices.data()),
        shape_.gridElementCount() * sizeof(std::int32_t),
        cudaMemcpyDeviceToDevice,
        stream_));
    PLAS_CHECK_CUDA(cudaStreamSynchronize(stream_));
    return metadata;
  }

  [[nodiscard]] std::vector<float> lowPassFilterHost(std::span<const float> hostParams, int filterSizeX, int filterSizeY) {
    validateHostInput(hostParams);
    thrust::device_vector<float> params(hostParams.begin(), hostParams.end());
    thrust::device_vector<float> target(shape_.elementCount());
    lowPassFilterDevice(params, target, filterSizeX, filterSizeY);
    std::vector<float> output(shape_.elementCount());
    thrust::copy(target.begin(), target.end(), output.begin());
    return output;
  }

  void lowPassFilterHost(
      std::span<const float> hostParams,
      std::span<float> outputParams,
      int filterSizeX,
      int filterSizeY) {
    validateHostInput(hostParams);
    if (outputParams.size() != shape_.elementCount()) {
      throw std::invalid_argument("Low-pass output span size does not match TensorShape");
    }
    std::vector<float> output = lowPassFilterHost(hostParams, filterSizeX, filterSizeY);
    std::copy(output.begin(), output.end(), outputParams.begin());
  }

  void lowPassFilterDevice(const float* deviceParams, float* deviceOutputParams, int filterSizeX, int filterSizeY) {
    if (deviceParams == nullptr || deviceOutputParams == nullptr) {
      throw std::invalid_argument("Device low-pass pointers must not be null");
    }
    thrust::device_vector<float> params(shape_.elementCount());
    thrust::device_vector<float> target(shape_.elementCount());
    PLAS_CHECK_CUDA(cudaMemcpyAsync(
        thrust::raw_pointer_cast(params.data()),
        deviceParams,
        shape_.elementCount() * sizeof(float),
        cudaMemcpyDeviceToDevice,
        stream_));
    lowPassFilterDevice(params, target, filterSizeX, filterSizeY);
    PLAS_CHECK_CUDA(cudaMemcpyAsync(
        deviceOutputParams,
        thrust::raw_pointer_cast(target.data()),
        shape_.elementCount() * sizeof(float),
        cudaMemcpyDeviceToDevice,
        stream_));
    PLAS_CHECK_CUDA(cudaStreamSynchronize(stream_));
  }

protected:
  void validateAndInitialize() {
    if (shape_.channels <= 0 || shape_.side <= 0) {
      throw std::invalid_argument("PLAS input shape must be positive");
    }
    if (config_.minBlurRadius <= 0) {
      throw std::invalid_argument("minBlurRadius must be positive");
    }
    if (config_.minBlockSize <= 0 || config_.minBlockSize % 2 != 0) {
      throw std::invalid_argument("minBlockSize must be a positive even value");
    }
    PLAS_CHECK_CUDA(cudaMemcpyToSymbolAsync(kDevicePermutations, kPermutations, sizeof(kPermutations), 0, cudaMemcpyHostToDevice, stream_));
  }

  void validateHostInput(std::span<const float> hostParams) const {
    if (hostParams.size() != shape_.elementCount()) {
      throw std::invalid_argument("Input size does not match TensorShape");
    }
  }

  void validateHostOutput(
      std::span<float> outputParams,
      std::span<std::int32_t> outputGridIndices) const {
    if (outputParams.size() != shape_.elementCount()) {
      throw std::invalid_argument("Output parameter span size does not match TensorShape");
    }
    if (outputGridIndices.size() != shape_.gridElementCount()) {
      throw std::invalid_argument("Output grid-index span size does not match TensorShape");
    }
  }

  void validateDevicePointers(
      const float* deviceParams,
      const float* deviceOutputParams,
      const std::int32_t* deviceOutputGridIndices) const {
    if (deviceParams == nullptr || deviceOutputParams == nullptr || deviceOutputGridIndices == nullptr) {
      throw std::invalid_argument("Device sort pointers must not be null");
    }
  }

  [[nodiscard]] virtual int radiusIterationCount(
      const std::vector<int>& /*radii*/,
      int configuredRadiusCount) const {
    return configuredRadiusCount;
  }

  [[nodiscard]] virtual bool shouldStopAfterRadius() const {
    return false;
  }

  virtual void validatePlanConsumed() const {}

  [[nodiscard]] virtual BlockConfigPlan nextBlockConfigPlan(
      int /*radius*/,
      int /*filterSizeX*/,
      int /*filterSizeY*/,
      int /*blockConfig*/,
      int /*blockSize*/,
      std::uniform_int_distribution<int>& shiftDistribution) {
    return BlockConfigPlan{
        .shiftY = shiftDistribution(rng_),
        .shiftX = shiftDistribution(rng_),
    };
  }

  virtual void finishBlockConfig(const BlockConfigPlan& /*plan*/) {}

  [[nodiscard]] SortMetadata sortDeviceVector(
      thrust::device_vector<float>& params,
      thrust::device_vector<std::int32_t>& gridIndices) {
    if (config_.minBlockSize > shape_.side) {
      throw std::invalid_argument("minBlockSize must not exceed TensorShape::side");
    }
    PLAS_CHECK_CUDA(cudaStreamSynchronize(stream_));
    auto start = std::chrono::steady_clock::now();
    gridIndices.resize(shape_.gridElementCount());
    generateGridIndices(gridIndices);

    // PLAS works coarse-to-fine: large blur radii establish global structure,
    // then smaller radii refine local neighborhoods.
    const std::vector<int> radii = radiusSequence(shape_.side, config_.minBlurRadius);
    const int radiusCount = config_.maxRadiusCount > 0
                                ? std::min<int>(static_cast<int>(radii.size()), config_.maxRadiusCount)
                                : static_cast<int>(radii.size());

    SortMetadata metadata;
    const int effectiveRadiusCount = radiusIterationCount(radii, radiusCount);
    for (int radiusIndex = 0; radiusIndex < effectiveRadiusCount; ++radiusIndex) {
      const int radius = radii[static_cast<std::size_t>(radiusIndex)];
      const int filterSizeX = std::min(shape_.side - 1, 2 * radius + 1);
      const int filterSizeY = std::min(shape_.side - 1, 2 * radius + 1);
      reorderPlas(params, gridIndices, metadata, radius, filterSizeX, filterSizeY);
      if (shouldStopAfterRadius()) {
        break;
      }
    }
    validatePlanConsumed();

    auto end = std::chrono::steady_clock::now();
    metadata.elapsedMilliseconds = std::chrono::duration<double, std::milli>(end - start).count();
    return metadata;
  }

  void generateGridIndices(thrust::device_vector<std::int32_t>& gridIndices) const {
    const int count = shape_.side * shape_.side;
    generateGridIndicesKernel<<<divUp(count, kThreadCount), kThreadCount, 0, stream_>>>(
        thrust::raw_pointer_cast(gridIndices.data()), shape_.side);
    PLAS_CHECK_CUDA(cudaGetLastError());
  }

  void lowPassFilterDevice(
      const thrust::device_vector<float>& params,
      thrust::device_vector<float>& target,
      int filterSizeX,
      int filterSizeY) const {
    const std::vector<float> kernelXHost = gaussianKernel(filterSizeX, static_cast<float>(filterSizeX));
    const std::vector<float> kernelYHost = gaussianKernel(filterSizeY, static_cast<float>(filterSizeY));
    thrust::device_vector<float> blurredX(shape_.elementCount());

    const int count = static_cast<int>(shape_.elementCount());
    if (filterSizeX <= kMaxConstantBlurKernelSize) {
      PLAS_CHECK_CUDA(cudaMemcpyToSymbolAsync(
          kBlurKernel,
          kernelXHost.data(),
          kernelXHost.size() * sizeof(float),
          0,
          cudaMemcpyHostToDevice,
          stream_));
      horizontalBlurConstantKernel<<<divUp(count, kThreadCount), kThreadCount, 0, stream_>>>(
          thrust::raw_pointer_cast(params.data()),
          thrust::raw_pointer_cast(blurredX.data()),
          filterSizeX,
          static_cast<int>(config_.borderTypeX),
          shape_.channels,
          shape_.side);
    } else {
      thrust::device_vector<float> kernelX(kernelXHost.begin(), kernelXHost.end());
      horizontalBlurKernel<<<divUp(count, kThreadCount), kThreadCount, 0, stream_>>>(
          thrust::raw_pointer_cast(params.data()),
          thrust::raw_pointer_cast(blurredX.data()),
          thrust::raw_pointer_cast(kernelX.data()),
          filterSizeX,
          static_cast<int>(config_.borderTypeX),
          shape_.channels,
          shape_.side);
    }
    PLAS_CHECK_CUDA(cudaGetLastError());
    if (filterSizeY <= kMaxConstantBlurKernelSize) {
      PLAS_CHECK_CUDA(cudaMemcpyToSymbolAsync(
          kBlurKernel,
          kernelYHost.data(),
          kernelYHost.size() * sizeof(float),
          0,
          cudaMemcpyHostToDevice,
          stream_));
      verticalBlurConstantKernel<<<divUp(count, kThreadCount), kThreadCount, 0, stream_>>>(
          thrust::raw_pointer_cast(blurredX.data()),
          thrust::raw_pointer_cast(target.data()),
          filterSizeY,
          static_cast<int>(config_.borderTypeY),
          shape_.channels,
          shape_.side);
    } else {
      thrust::device_vector<float> kernelY(kernelYHost.begin(), kernelYHost.end());
      verticalBlurKernel<<<divUp(count, kThreadCount), kThreadCount, 0, stream_>>>(
          thrust::raw_pointer_cast(blurredX.data()),
          thrust::raw_pointer_cast(target.data()),
          thrust::raw_pointer_cast(kernelY.data()),
          filterSizeY,
          static_cast<int>(config_.borderTypeY),
          shape_.channels,
          shape_.side);
    }
    PLAS_CHECK_CUDA(cudaGetLastError());
  }

  template <typename T>
  void roll(
      const thrust::device_vector<T>& input,
      thrust::device_vector<T>& output,
      int channels,
      int shiftY,
      int shiftX) const {
    const int count = channels * shape_.side * shape_.side;
    rollKernel<<<divUp(count, kThreadCount), kThreadCount, 0, stream_>>>(
        thrust::raw_pointer_cast(input.data()),
        thrust::raw_pointer_cast(output.data()),
        channels,
        shape_.side,
        shiftY,
        shiftX);
    PLAS_CHECK_CUDA(cudaGetLastError());
  }

  template <typename T>
  void blockyFromRolled(
      const thrust::device_vector<T>& rolled,
      thrust::device_vector<T>& blocky,
      int channels,
      int blockSize,
      int numPixelBlocks) const {
    const int count = static_cast<int>(blocky.size());
    blockyFromRolledKernel<<<divUp(count, kThreadCount), kThreadCount, 0, stream_>>>(
        thrust::raw_pointer_cast(rolled.data()),
        thrust::raw_pointer_cast(blocky.data()),
        channels,
        shape_.side,
        blockSize,
        numPixelBlocks);
    PLAS_CHECK_CUDA(cudaGetLastError());
  }

  template <typename T>
  void rolledFromBlocky(
      const thrust::device_vector<T>& blocky,
      thrust::device_vector<T>& rolled,
      int channels,
      int blockSize,
      int numPixelBlocks) const {
    const int count = static_cast<int>(blocky.size());
    rolledFromBlockyKernel<<<divUp(count, kThreadCount), kThreadCount, 0, stream_>>>(
        thrust::raw_pointer_cast(blocky.data()),
        thrust::raw_pointer_cast(rolled.data()),
        channels,
        shape_.side,
        blockSize,
        numPixelBlocks);
    PLAS_CHECK_CUDA(cudaGetLastError());
  }

  [[nodiscard]] float l2Distance(
      const thrust::device_vector<float>& lhs,
      const thrust::device_vector<float>& rhs,
      thrust::device_vector<float>& reductionOutput,
      thrust::device_vector<std::uint8_t>& tempStorage,
      std::size_t& tempBytes) const {
    const int count = static_cast<int>(lhs.size());
    // CUB reads this transform iterator directly, so we avoid writing a full
    // squared-difference buffer to global memory before the reduction.
    auto zipped = thrust::make_zip_iterator(thrust::make_tuple(lhs.begin(), rhs.begin()));
    auto squaredDifferences = thrust::make_transform_iterator(zipped, SquaredDifferenceFunctor{});

    if (tempBytes == 0) {
      PLAS_CHECK_CUDA(cub::DeviceReduce::Sum(
          nullptr,
          tempBytes,
          squaredDifferences,
          thrust::raw_pointer_cast(reductionOutput.data()),
          count,
          stream_));
      tempStorage.resize(tempBytes);
    }
    PLAS_CHECK_CUDA(cub::DeviceReduce::Sum(
        thrust::raw_pointer_cast(tempStorage.data()),
        tempBytes,
        squaredDifferences,
        thrust::raw_pointer_cast(reductionOutput.data()),
        count,
        stream_));
    float hostOutput = 0.0F;
    PLAS_CHECK_CUDA(cudaMemcpyAsync(
        &hostOutput,
        thrust::raw_pointer_cast(reductionOutput.data()),
        sizeof(float),
        cudaMemcpyDeviceToHost,
        stream_));
    PLAS_CHECK_CUDA(cudaStreamSynchronize(stream_));
    return hostOutput;
  }

  void reorderBlocky(
      thrust::device_vector<float>& paramsBlocky,
      thrust::device_vector<std::int32_t>& gridIndicesBlocky,
      const thrust::device_vector<float>& targetBlocky,
      int blockSize,
      int numPixelBlocks,
      thrust::device_vector<int>& shuffledDevice,
      const std::vector<int>* replayShuffle = nullptr
  ) {
    const int blockArea = blockSize * blockSize;
    const int groupCount = blockArea / 4;
    const int numBlocks = numPixelBlocks * numPixelBlocks;
    if (static_cast<int>(shuffledDevice.size()) != blockArea) {
      shuffledDevice.resize(blockArea);
    }
    if (replayShuffle == nullptr) {
      const auto seed = static_cast<thrust::default_random_engine::result_type>(nativeSeed_ + shuffleCounter_);
      ++shuffleCounter_;
      thrust::sequence(thrust::cuda::par.on(stream_), shuffledDevice.begin(), shuffledDevice.end());
      thrust::default_random_engine engine(seed);
      thrust::shuffle(thrust::cuda::par.on(stream_), shuffledDevice.begin(), shuffledDevice.end(), engine);
    } else {
      if (static_cast<int>(replayShuffle->size()) != blockArea) {
        throw std::runtime_error("Replay shuffle size does not match block area");
      }
      PLAS_CHECK_CUDA(cudaMemcpyAsync(
          thrust::raw_pointer_cast(shuffledDevice.data()),
          replayShuffle->data(),
          replayShuffle->size() * sizeof(int),
          cudaMemcpyHostToDevice,
          stream_));
    }

    const int totalSamples = numBlocks * groupCount;
    reorderBlockyKernel<<<divUp(totalSamples, kThreadCount), kThreadCount, 0, stream_>>>(
        thrust::raw_pointer_cast(paramsBlocky.data()),
        thrust::raw_pointer_cast(gridIndicesBlocky.data()),
        thrust::raw_pointer_cast(targetBlocky.data()),
        thrust::raw_pointer_cast(shuffledDevice.data()),
        shape_.channels,
        blockArea,
        numBlocks,
        groupCount);
    PLAS_CHECK_CUDA(cudaGetLastError());
  }

  void reorderPlas(
      thrust::device_vector<float>& params,
      thrust::device_vector<std::int32_t>& gridIndices,
      SortMetadata& result,
      int radius,
      int filterSizeX,
      int filterSizeY) {
    // Each radius builds a blurred target, then repeatedly rearranges local
    // blocks until the relative distance improvement falls below the threshold.
    thrust::device_vector<float> target(shape_.elementCount());
    lowPassFilterDevice(params, target, filterSizeX, filterSizeY);

    int blockSize = filterSizeX + 1;
    blockSize = std::min(blockSize, shape_.side);
    blockSize = (blockSize / 2) * 2;
    blockSize = std::max(blockSize, config_.minBlockSize);
    if (blockSize <= 0) {
      throw std::runtime_error("Computed PLAS block size is invalid");
    }

    const int numPixelBlocks = shape_.side / blockSize;
    if (numPixelBlocks <= 0) {
      return;
    }
    const int blockArea = blockSize * blockSize;
    const int numBlocks = numPixelBlocks * numPixelBlocks;
    const int paramsBlockyCount = numBlocks * shape_.channels * blockArea;
    const int indexBlockyCount = numBlocks * blockArea;

    std::uniform_int_distribution<int> shiftDistribution(0, blockSize - 1);
    thrust::device_vector<float> paramsRolled(shape_.elementCount());
    thrust::device_vector<float> targetRolled(shape_.elementCount());
    thrust::device_vector<std::int32_t> gridIndicesRolled(shape_.gridElementCount());
    thrust::device_vector<float> paramsBlocky(static_cast<std::size_t>(paramsBlockyCount));
    thrust::device_vector<float> targetBlocky(static_cast<std::size_t>(paramsBlockyCount));
    thrust::device_vector<std::int32_t> gridIndicesBlocky(static_cast<std::size_t>(indexBlockyCount));
    thrust::device_vector<float> reductionOutput(1);
    thrust::device_vector<std::uint8_t> tempStorage;
    thrust::device_vector<int> shuffledDevice(blockArea);
    std::size_t reductionTempBytes = 0;

    int blockConfig = 0;
    while (true) {
      const BlockConfigPlan plan =
          nextBlockConfigPlan(radius, filterSizeX, filterSizeY, blockConfig, blockSize, shiftDistribution);
      if (plan.stopRadius) {
        break;
      }
      const int shiftY = plan.shiftY;
      const int shiftX = plan.shiftX;

      // Random shifts move block boundaries between passes; this avoids
      // permanently optimizing only the same fixed grid neighborhoods.
      roll(params, paramsRolled, shape_.channels, shiftY, shiftX);
      roll(target, targetRolled, shape_.channels, shiftY, shiftX);
      roll(gridIndices, gridIndicesRolled, 1, shiftY, shiftX);

      blockyFromRolled(paramsRolled, paramsBlocky, shape_.channels, blockSize, numPixelBlocks);
      blockyFromRolled(targetRolled, targetBlocky, shape_.channels, blockSize, numPixelBlocks);
      blockyFromRolled(gridIndicesRolled, gridIndicesBlocky, 1, blockSize, numPixelBlocks);

      float previousDistance = l2Distance(
          paramsBlocky,
          targetBlocky,
          reductionOutput,
          tempStorage,
          reductionTempBytes);

      int innerIteration = 0;
      bool hasImproved = false;
      while (true) {
        if (plan.replay && innerIteration >= plan.replayReorderCount) {
          break;
        }
        ++result.totalReorders;
        const std::vector<int>* replayShuffle =
            plan.replay ? &plan.replayShuffles->at(static_cast<std::size_t>(innerIteration)) : nullptr;
        reorderBlocky(
            paramsBlocky,
            gridIndicesBlocky,
            targetBlocky,
            blockSize,
            numPixelBlocks,
            shuffledDevice,
            replayShuffle);
        const float currentDistance = l2Distance(
            paramsBlocky,
            targetBlocky,
            reductionOutput,
            tempStorage,
            reductionTempBytes);
        const float improvementFactor = previousDistance == 0.0F ? 0.0F : 1.0F - (currentDistance / previousDistance);
        result.stats.push_back(ReorderStats{
            .radius = radius,
            .filterSizeX = filterSizeX,
            .filterSizeY = filterSizeY,
            .blockSize = blockSize,
            .blockConfig = blockConfig,
            .innerIteration = innerIteration,
            .shiftY = shiftY,
            .shiftX = shiftX,
            .previousDistance = previousDistance,
            .currentDistance = currentDistance,
            .improvementFactor = improvementFactor,
        });

        if (!plan.replay && improvementFactor < config_.improvementBreak) {
          break;
        }
        previousDistance = currentDistance;
        ++innerIteration;
        hasImproved = true;
        if (!plan.replay && config_.maxReordersPerBlockConfig > 0 && innerIteration >= config_.maxReordersPerBlockConfig) {
          break;
        }
      }

      rolledFromBlocky(paramsBlocky, paramsRolled, shape_.channels, blockSize, numPixelBlocks);
      rolledFromBlocky(gridIndicesBlocky, gridIndicesRolled, 1, blockSize, numPixelBlocks);
      roll(paramsRolled, params, shape_.channels, -shiftY, -shiftX);
      roll(gridIndicesRolled, gridIndices, 1, -shiftY, -shiftX);

      finishBlockConfig(plan);
      if (!plan.replay && !hasImproved && blockConfig >= 3) {
        break;
      }
      ++blockConfig;
    }
  }

  PlasConfig config_;
  TensorShape shape_;
  cudaStream_t stream_ = nullptr;
  std::uint64_t nativeSeed_ = 0;
  std::uint64_t shuffleCounter_ = 0;
  std::mt19937 rng_;
};

class ReplayCudaPlasRunner final : public CudaPlasRunner {
public:
  ReplayCudaPlasRunner(
      PlasConfig config,
      TensorShape shape,
      cudaStream_t stream,
      ReplayOptions replayOptions)
      : CudaPlasRunner(std::move(config), shape, stream),
        strictReplay_(replayOptions.strict) {
    if (!replayOptions.planPath.empty()) {
      replayPlan_ = loadReplayPlan(replayOptions.planPath);
      if ((replayPlan_.side != 0 && replayPlan_.side != shape_.side) ||
          (replayPlan_.channels != 0 && replayPlan_.channels != shape_.channels)) {
        throw std::runtime_error("Replay plan shape does not match input shape");
      }
    }
  }

private:
  [[nodiscard]] int radiusIterationCount(
      const std::vector<int>& radii,
      int configuredRadiusCount) const override {
    return replayPlan_.blockConfigs.empty() ? configuredRadiusCount : static_cast<int>(radii.size());
  }

  [[nodiscard]] bool shouldStopAfterRadius() const override {
    return !replayPlan_.blockConfigs.empty() && replayCursor_ >= replayPlan_.blockConfigs.size();
  }

  void validatePlanConsumed() const override {
    if (!replayPlan_.blockConfigs.empty() && strictReplay_ && replayCursor_ != replayPlan_.blockConfigs.size()) {
      throw std::runtime_error("Replay plan was not fully consumed");
    }
  }

  [[nodiscard]] BlockConfigPlan nextBlockConfigPlan(
      int radius,
      int filterSizeX,
      int filterSizeY,
      int blockConfig,
      int blockSize,
      std::uniform_int_distribution<int>& shiftDistribution) override {
    if (replayPlan_.blockConfigs.empty()) {
      return CudaPlasRunner::nextBlockConfigPlan(radius, filterSizeX, filterSizeY, blockConfig, blockSize, shiftDistribution);
    }
    const ReplayBlockConfig* entry = nextReplayEntry(radius, filterSizeX, filterSizeY, blockConfig);
    if (entry == nullptr) {
      return BlockConfigPlan{.stopRadius = true};
    }
    if (entry->blockSize != blockSize) {
      throw std::runtime_error("Replay block size does not match computed block size");
    }
    return BlockConfigPlan{
        .replay = true,
        .shiftY = entry->shiftY,
        .shiftX = entry->shiftX,
        .replayReorderCount = static_cast<int>(entry->shuffles.size()),
        .replayShuffles = &entry->shuffles,
    };
  }

  void finishBlockConfig(const BlockConfigPlan& plan) override {
    if (plan.replay) {
      ++replayCursor_;
    }
  }

  [[nodiscard]] const ReplayBlockConfig* nextReplayEntry(
      int radius,
      int filterSizeX,
      int filterSizeY,
      int blockConfig) const {
    if (replayPlan_.blockConfigs.empty() || replayCursor_ >= replayPlan_.blockConfigs.size()) {
      return nullptr;
    }
    const ReplayBlockConfig& entry = replayPlan_.blockConfigs[replayCursor_];
    if (entry.radius == radius && entry.filterSizeX == filterSizeX && entry.filterSizeY == filterSizeY &&
        entry.blockConfig == blockConfig) {
      return &entry;
    }
    return nullptr;
  }

  bool strictReplay_ = true;
  ReplayPlan replayPlan_;
  std::size_t replayCursor_ = 0;
};

}  // namespace

PlasSorter::PlasSorter(PlasConfig config) : config_(config) {}

const PlasConfig& PlasSorter::config() const {
  return config_;
}

SortResult PlasSorter::sortHost(std::span<const float> params, TensorShape shape) const {
  CudaPlasRunner runner(config_, shape);
  return runner.sortHost(params);
}

SortMetadata PlasSorter::sortHost(
    std::span<const float> params,
    std::span<float> outputParams,
    std::span<std::int32_t> outputGridIndices,
    TensorShape shape) const {
  CudaPlasRunner runner(config_, shape);
  return runner.sortHost(params, outputParams, outputGridIndices);
}

SortMetadata PlasSorter::sortDevice(
    const float* deviceParams,
    float* deviceOutputParams,
    std::int32_t* deviceOutputGridIndices,
    TensorShape shape,
    cudaStream_t stream) const {
  CudaPlasRunner runner(config_, shape, stream);
  return runner.sortDevice(deviceParams, deviceOutputParams, deviceOutputGridIndices);
}

std::vector<float> PlasSorter::lowPassFilterHost(
    std::span<const float> params,
    TensorShape shape,
    int filterSizeX,
    int filterSizeY) const {
  CudaPlasRunner runner(config_, shape);
  return runner.lowPassFilterHost(params, filterSizeX, filterSizeY);
}

void PlasSorter::lowPassFilterHost(
    std::span<const float> params,
    std::span<float> outputParams,
    TensorShape shape,
    int filterSizeX,
    int filterSizeY) const {
  CudaPlasRunner runner(config_, shape);
  runner.lowPassFilterHost(params, outputParams, filterSizeX, filterSizeY);
}

void PlasSorter::lowPassFilterDevice(
    const float* deviceParams,
    float* deviceOutputParams,
    TensorShape shape,
    int filterSizeX,
    int filterSizeY,
    cudaStream_t stream) const {
  CudaPlasRunner runner(config_, shape, stream);
  runner.lowPassFilterDevice(deviceParams, deviceOutputParams, filterSizeX, filterSizeY);
}

SortResult tools::sortHostWithReplay(
    std::span<const float> params,
    TensorShape shape,
    PlasConfig config,
    const std::string& replayPlanPath,
    bool strictReplay) {
  ReplayCudaPlasRunner runner(std::move(config), shape, nullptr, ReplayOptions{
                                                                    .planPath = replayPlanPath,
                                                                    .strict = strictReplay,
                                                                });
  return runner.sortHost(params);
}

SortResult PlasSorter::sort(const std::vector<float>& params, TensorShape shape) const {
  return sortHost(std::span<const float>(params.data(), params.size()), shape);
}

std::vector<float> PlasSorter::lowPassFilter(
    const std::vector<float>& params,
    TensorShape shape,
    int filterSizeX,
    int filterSizeY) const {
  return lowPassFilterHost(std::span<const float>(params.data(), params.size()), shape, filterSizeX, filterSizeY);
}

}  // namespace plas
