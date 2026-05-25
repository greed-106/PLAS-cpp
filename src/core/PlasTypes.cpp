#include "plas/core/PlasTypes.h"

#include <stdexcept>

namespace plas {

std::size_t TensorShape::elementCount() const {
  return static_cast<std::size_t>(channels) * side * side;
}

std::size_t TensorShape::gridElementCount() const {
  return static_cast<std::size_t>(side) * side;
}

std::string toString(BorderType borderType) {
  switch (borderType) {
    case BorderType::Constant:
      return "constant";
    case BorderType::Reflect:
      return "reflect";
    case BorderType::Replicate:
      return "replicate";
    case BorderType::Circular:
      return "circular";
  }
  return "unknown";
}

BorderType borderTypeFromString(const std::string& value) {
  if (value == "constant") {
    return BorderType::Constant;
  }
  if (value == "reflect") {
    return BorderType::Reflect;
  }
  if (value == "replicate") {
    return BorderType::Replicate;
  }
  if (value == "circular") {
    return BorderType::Circular;
  }
  throw std::invalid_argument("Unsupported border type: " + value);
}

std::vector<int> radiusSequence(int side, int minBlurRadius, float radiusUpdate) {
  if (side <= 1) {
    throw std::invalid_argument("side must be greater than 1");
  }
  if (minBlurRadius <= 0) {
    throw std::invalid_argument("minBlurRadius must be positive");
  }
  if (radiusUpdate <= 0.0F || radiusUpdate >= 1.0F) {
    throw std::invalid_argument("radiusUpdate must be in the open interval (0, 1)");
  }

  std::vector<int> radii;
  float radius = static_cast<float>(side) / 2.0F - 1.0F;
  while (true) {
    radii.push_back(static_cast<int>(radius));
    radius *= radiusUpdate;
    if (radius < static_cast<float>(minBlurRadius)) {
      break;
    }
  }
  return radii;
}

}  // namespace plas
