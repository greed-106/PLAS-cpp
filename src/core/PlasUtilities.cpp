#include "plas/core/PlasSorter.h"

#include <cmath>
#include <random>
#include <stdexcept>

namespace plas {
namespace {

[[nodiscard]] std::size_t tensorIndex(int channel, int y, int x, int side) {
  return (static_cast<std::size_t>(channel) * side + y) * side + x;
}

}  // namespace

float computeVad(const std::vector<float>& values, TensorShape shape) {
  if (values.size() != shape.elementCount()) {
    throw std::invalid_argument("VAD input size does not match TensorShape");
  }
  const int side = shape.side;
  const int channels = shape.channels;
  const auto valueAt = [&](int y, int x, int channel) {
    return values[tensorIndex(channel, y, x, side)];
  };

  auto variance = [](const std::vector<float>& data) {
    if (data.empty()) {
      return 0.0F;
    }
    double sum = 0.0;
    for (float value : data) {
      sum += value;
    }
    const double mean = sum / static_cast<double>(data.size());
    double squared = 0.0;
    for (float value : data) {
      const double diff = static_cast<double>(value) - mean;
      squared += diff * diff;
    }
    return static_cast<float>(squared / static_cast<double>(data.size()));
  };

  std::vector<float> diffX;
  std::vector<float> diffY;
  diffX.reserve(static_cast<std::size_t>(side) * (side - 1) * channels);
  diffY.reserve(static_cast<std::size_t>(side - 1) * side * channels);
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side - 1; ++x) {
      for (int channel = 0; channel < channels; ++channel) {
        diffX.push_back(std::abs(valueAt(y, x + 1, channel) - valueAt(y, x, channel)));
      }
    }
  }
  for (int y = 0; y < side - 1; ++y) {
    for (int x = 0; x < side; ++x) {
      for (int channel = 0; channel < channels; ++channel) {
        diffY.push_back(std::abs(valueAt(y + 1, x, channel) - valueAt(y, x, channel)));
      }
    }
  }
  return (variance(diffX) + variance(diffY)) * 0.5F;
}

std::vector<float> generateRandomColorGrid(int side, int channels, std::uint64_t seed) {
  if (side <= 0 || channels <= 0) {
    throw std::invalid_argument("Random grid shape must be positive");
  }
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int> distribution(0, 255);
  std::vector<float> values(static_cast<std::size_t>(channels) * side * side);
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side; ++x) {
      for (int channel = 0; channel < channels; ++channel) {
        values[tensorIndex(channel, y, x, side)] = static_cast<float>(distribution(rng));
      }
    }
  }
  return values;
}

}  // namespace plas
