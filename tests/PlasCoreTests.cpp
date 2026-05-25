#include "plas/core/PlasSorter.h"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void checkCuda(cudaError_t status, const std::string& message) {
  if (status != cudaSuccess) {
    throw std::runtime_error(message + ": " + cudaGetErrorString(status));
  }
}

void testRadiusSequence() {
  const std::vector<int> radii = plas::radiusSequence(16, 1);
  require(!radii.empty(), "radius sequence must not be empty");
  require(radii.front() == 7, "radius sequence first value must match Python int(side / 2 - 1)");
  require(radii.back() >= 1, "radius sequence last value must be at least min radius");
}

void testLowPassShapeAndFiniteValues() {
  plas::PlasConfig config;
  config.useSeed = true;
  config.seed = 42;
  plas::PlasSorter sorter(config);
  const plas::TensorShape shape{.channels = 3, .side = 8};
  const std::vector<float> input = plas::generateRandomColorGrid(shape.side, shape.channels, 3);
  const std::vector<float> filtered = sorter.lowPassFilter(input, shape, 3, 3);
  require(filtered.size() == input.size(), "lowPassFilter must preserve tensor size");
  for (float value : filtered) {
    require(std::isfinite(value), "lowPassFilter produced a non-finite value");
  }
}

void testSortPreservesMultisetSumAndIndices() {
  plas::PlasConfig config;
  config.minBlockSize = 4;
  config.minBlurRadius = 6;
  config.improvementBreak = 1.0e-4F;
  config.useSeed = true;
  config.seed = 123;
  config.maxRadiusCount = 1;
  config.maxReordersPerBlockConfig = 3;

  plas::PlasSorter sorter(config);
  const plas::TensorShape shape{.channels = 3, .side = 16};
  const std::vector<float> input = plas::generateRandomColorGrid(shape.side, shape.channels, 3);
  const plas::SortResult result = sorter.sort(input, shape);
  require(result.params.size() == input.size(), "sort must preserve tensor size");
  require(result.gridIndices.size() == shape.gridElementCount(), "sort must return one grid index per cell");
  require(result.totalReorders > 0, "sort must perform at least one block reorder");

  double inputSum = 0.0;
  double outputSum = 0.0;
  for (std::size_t i = 0; i < input.size(); ++i) {
    inputSum += input[i];
    outputSum += result.params[i];
  }
  require(std::abs(inputSum - outputSum) < 1.0e-3, "sort must preserve the parameter sum");

  std::vector<int> seen(shape.gridElementCount(), 0);
  for (std::int32_t index : result.gridIndices) {
    require(index >= 0 && static_cast<std::size_t>(index) < seen.size(), "grid index out of range");
    ++seen[static_cast<std::size_t>(index)];
  }
  for (int count : seen) {
    require(count == 1, "grid indices must be a permutation");
  }
}

void testHostBufferApiMatchesOwningApi() {
  plas::PlasConfig config;
  config.minBlockSize = 4;
  config.minBlurRadius = 6;
  config.improvementBreak = 1.0e-4F;
  config.useSeed = true;
  config.seed = 123;
  config.maxRadiusCount = 1;
  config.maxReordersPerBlockConfig = 3;

  plas::PlasSorter sorter(config);
  const plas::TensorShape shape{.channels = 3, .side = 16};
  const std::vector<float> input = plas::generateRandomColorGrid(shape.side, shape.channels, 5);
  const plas::SortResult owning = sorter.sortHost(input, shape);

  std::vector<float> output(shape.elementCount());
  std::vector<std::int32_t> indices(shape.gridElementCount());
  const plas::SortMetadata metadata = sorter.sortHost(input, output, indices, shape);

  require(output == owning.params, "host buffer API must match owning host API params");
  require(indices == owning.gridIndices, "host buffer API must match owning host API indices");
  require(metadata.totalReorders == owning.totalReorders, "host buffer API must return matching metadata");
}

void testDeviceApiMatchesHostApiOnNonDefaultStream() {
  plas::PlasConfig config;
  config.minBlockSize = 4;
  config.minBlurRadius = 6;
  config.improvementBreak = 1.0e-4F;
  config.useSeed = true;
  config.seed = 321;
  config.maxRadiusCount = 1;
  config.maxReordersPerBlockConfig = 3;

  plas::PlasSorter sorter(config);
  const plas::TensorShape shape{.channels = 3, .side = 16};
  const std::vector<float> input = plas::generateRandomColorGrid(shape.side, shape.channels, 7);
  const plas::SortResult host = sorter.sortHost(input, shape);

  cudaStream_t stream = nullptr;
  float* deviceInput = nullptr;
  float* deviceOutput = nullptr;
  std::int32_t* deviceIndices = nullptr;
  checkCuda(cudaStreamCreate(&stream), "failed to create CUDA stream");
  checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceInput), shape.elementCount() * sizeof(float)), "failed to allocate device input");
  checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceOutput), shape.elementCount() * sizeof(float)), "failed to allocate device output");
  checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceIndices), shape.gridElementCount() * sizeof(std::int32_t)), "failed to allocate device indices");
  checkCuda(cudaMemcpyAsync(
                deviceInput,
                input.data(),
                shape.elementCount() * sizeof(float),
                cudaMemcpyHostToDevice,
                stream),
            "failed to copy input to device");

  const plas::SortMetadata metadata = sorter.sortDevice(deviceInput, deviceOutput, deviceIndices, shape, stream);
  std::vector<float> output(shape.elementCount());
  std::vector<std::int32_t> indices(shape.gridElementCount());
  checkCuda(cudaMemcpy(output.data(), deviceOutput, output.size() * sizeof(float), cudaMemcpyDeviceToHost), "failed to copy params");
  checkCuda(cudaMemcpy(indices.data(), deviceIndices, indices.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "failed to copy indices");

  checkCuda(cudaFree(deviceInput), "failed to free device input");
  checkCuda(cudaFree(deviceOutput), "failed to free device output");
  checkCuda(cudaFree(deviceIndices), "failed to free device indices");
  checkCuda(cudaStreamDestroy(stream), "failed to destroy CUDA stream");

  require(output == host.params, "device API must match host API params for same native seed");
  require(indices == host.gridIndices, "device API must match host API indices for same native seed");
  require(metadata.totalReorders == host.totalReorders, "device API must return matching metadata");
}

void testInvalidConfigRejected() {
  const std::vector<float> input = plas::generateRandomColorGrid(8, 3, 9);
  const plas::TensorShape shape{.channels = 3, .side = 8};

  bool rejectedBlockSize = false;
  try {
    plas::PlasConfig config;
    config.minBlockSize = 16;
    config.minBlurRadius = 1;
    (void)plas::PlasSorter(config).sortHost(input, shape);
  } catch (const std::invalid_argument&) {
    rejectedBlockSize = true;
  }
  require(rejectedBlockSize, "minBlockSize greater than side must be rejected");

  bool rejectedRadius = false;
  try {
    plas::PlasConfig config;
    config.minBlockSize = 4;
    config.minBlurRadius = 0;
    (void)plas::PlasSorter(config).sortHost(input, shape);
  } catch (const std::invalid_argument&) {
    rejectedRadius = true;
  }
  require(rejectedRadius, "non-positive minBlurRadius must be rejected");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--help") {
    std::cout << "plas_core_tests\n";
    return 0;
  }

  try {
    testRadiusSequence();
    testLowPassShapeAndFiniteValues();
    testSortPreservesMultisetSumAndIndices();
    testHostBufferApiMatchesOwningApi();
    testDeviceApiMatchesHostApiOnNonDefaultStream();
    testInvalidConfigRejected();
  } catch (const std::exception& error) {
    std::cerr << "Test failure: " << error.what() << '\n';
    return EXIT_FAILURE;
  }

  std::cout << "All PLAS core tests passed.\n";
  return EXIT_SUCCESS;
}
