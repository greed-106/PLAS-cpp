#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace plas {

enum class BorderType {
  Constant,
  Reflect,
  Replicate,
  Circular,
};

/// Shape of a contiguous CHW square tensor: C x side x side.
struct TensorShape {
  /// Number of channels per grid cell. Common values are 3 for RGB and 6 for 3DGS sort keys.
  int channels = 0;
  /// Width and height of the square grid. Total cells are side * side.
  int side = 0;

  [[nodiscard]] std::size_t elementCount() const;
  [[nodiscard]] std::size_t gridElementCount() const;
};

/// Runtime options for PLAS sorting.
struct PlasConfig {
  /// Minimum even block size. Must be positive and no larger than TensorShape::side for sorting.
  int minBlockSize = 16;
  /// Smallest blur radius in the coarse-to-fine radius sequence. Must be positive.
  int minBlurRadius = 1;
  /// Stop a block-config iteration when relative L2 improvement falls below this value.
  float improvementBreak = 1.0e-5F;
  BorderType borderTypeX = BorderType::Circular;
  BorderType borderTypeY = BorderType::Reflect;
  /// Native-mode seed. It is deterministic for this C++ implementation, but not PyTorch/NumPy bit-equivalent.
  std::uint64_t seed = 0;
  bool useSeed = false;
  /// Optional test/debug limit for the number of blur radii. Zero means no limit.
  int maxRadiusCount = 0;
  /// Optional test/debug limit for reorders per block config. Zero means no limit.
  int maxReordersPerBlockConfig = 0;
};

/// Per-reorder trace entry. Enable/use this mainly for validation and debugging.
struct ReorderStats {
  int radius = 0;
  int filterSizeX = 0;
  int filterSizeY = 0;
  int blockSize = 0;
  int blockConfig = 0;
  int innerIteration = 0;
  int shiftY = 0;
  int shiftX = 0;
  float previousDistance = 0.0F;
  float currentDistance = 0.0F;
  float improvementFactor = 0.0F;
};

/// Metadata returned by buffer-oriented APIs.
struct SortMetadata {
  std::vector<ReorderStats> stats;
  double elapsedMilliseconds = 0.0;
  std::int64_t totalReorders = 0;
};

/// Owning host result returned by the convenience host API.
struct SortResult : SortMetadata {
  /// Sorted parameters in CHW contiguous layout.
  std::vector<float> params;
  /// Mapping from output grid cell to original input grid cell.
  std::vector<std::int32_t> gridIndices;
};

[[nodiscard]] std::string toString(BorderType borderType);
[[nodiscard]] BorderType borderTypeFromString(const std::string& value);
[[nodiscard]] std::vector<int> radiusSequence(int side, int minBlurRadius, float radiusUpdate = 0.95F);

}  // namespace plas
