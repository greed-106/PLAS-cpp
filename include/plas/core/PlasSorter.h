#pragma once

#include "plas/core/PlasTypes.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <span>
#include <vector>

namespace plas {

class PlasSorter {
public:
  explicit PlasSorter(PlasConfig config = {});

  [[nodiscard]] const PlasConfig& config() const;

  /// Host-to-host convenience API. Input and output live in CPU memory.
  /// `params` must be CHW contiguous with shape.channels * shape.side * shape.side elements.
  [[nodiscard]] SortResult sortHost(std::span<const float> params, TensorShape shape) const;

  /// Host-to-host buffer API for callers that want to own output allocation.
  /// `outputParams` may alias `params`; `outputGridIndices` must be a separate int32 buffer.
  [[nodiscard]] SortMetadata sortHost(
      std::span<const float> params,
      std::span<float> outputParams,
      std::span<std::int32_t> outputGridIndices,
      TensorShape shape) const;

  /// Device-to-device API. Pointers must refer to CUDA device memory.
  /// The call is host-blocking because PLAS reads an L2 reduction scalar after each reorder.
  /// No host copy of the full tensor is performed; input/output payloads stay on device.
  /// `deviceOutputParams` may alias `deviceParams`; `deviceOutputGridIndices` must not alias either float buffer.
  [[nodiscard]] SortMetadata sortDevice(
      const float* deviceParams,
      float* deviceOutputParams,
      std::int32_t* deviceOutputGridIndices,
      TensorShape shape,
      cudaStream_t stream = nullptr) const;

  /// Host low-pass convenience API used for validation against Python/Kornia.
  [[nodiscard]] std::vector<float> lowPassFilterHost(
      std::span<const float> params,
      TensorShape shape,
      int filterSizeX,
      int filterSizeY) const;

  /// Host low-pass buffer API.
  void lowPassFilterHost(
      std::span<const float> params,
      std::span<float> outputParams,
      TensorShape shape,
      int filterSizeX,
      int filterSizeY) const;

  /// Device low-pass API. The call synchronizes `stream` before returning.
  void lowPassFilterDevice(
      const float* deviceParams,
      float* deviceOutputParams,
      TensorShape shape,
      int filterSizeX,
      int filterSizeY,
      cudaStream_t stream = nullptr) const;

  /// Backward-compatible alias for sortHost.
  [[nodiscard]] SortResult sort(const std::vector<float>& params, TensorShape shape) const;

  /// Backward-compatible alias for lowPassFilterHost.
  [[nodiscard]] std::vector<float> lowPassFilter(
      const std::vector<float>& params,
      TensorShape shape,
      int filterSizeX,
      int filterSizeY) const;

private:
  PlasConfig config_;
};

[[nodiscard]] float computeVad(const std::vector<float>& values, TensorShape shape);
[[nodiscard]] std::vector<float> generateRandomColorGrid(int side, int channels = 3, std::uint64_t seed = 3);

}  // namespace plas
