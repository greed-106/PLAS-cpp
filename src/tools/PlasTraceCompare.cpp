#include "plas/core/PlasSorter.h"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> generateTraceInput(plas::TensorShape shape) {
  std::vector<float> values(shape.elementCount());
  for (int channel = 0; channel < shape.channels; ++channel) {
    for (int y = 0; y < shape.side; ++y) {
      for (int x = 0; x < shape.side; ++x) {
        const auto index = (static_cast<std::size_t>(channel) * shape.side + y) * shape.side + x;
        values[index] = static_cast<float>(channel * 1000 + y * shape.side + x) / 17.0F;
      }
    }
  }
  return values;
}

int runLowPassDump(int argc, char** argv) {
  int side = 8;
  int channels = 3;
  int filterSizeX = 3;
  int filterSizeY = 5;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    auto requireValue = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string("Missing value for ") + name);
      }
      return argv[++i];
    };
    if (arg == "--side") {
      side = std::stoi(requireValue("--side"));
    } else if (arg == "--channels") {
      channels = std::stoi(requireValue("--channels"));
    } else if (arg == "--filter-x") {
      filterSizeX = std::stoi(requireValue("--filter-x"));
    } else if (arg == "--filter-y") {
      filterSizeY = std::stoi(requireValue("--filter-y"));
    } else {
      throw std::invalid_argument("Unknown lowpass argument: " + arg);
    }
  }

  plas::TensorShape shape{.channels = channels, .side = side};
  plas::PlasConfig config;
  config.borderTypeX = plas::BorderType::Circular;
  config.borderTypeY = plas::BorderType::Reflect;
  plas::PlasSorter sorter(config);
  const std::vector<float> params = generateTraceInput(shape);
  const std::vector<float> filtered = sorter.lowPassFilter(params, shape, filterSizeX, filterSizeY);
  std::cout << std::setprecision(9);
  for (float value : filtered) {
    std::cout << value << '\n';
  }
  return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--help") {
    std::cout << "Usage: plas_trace_compare [side]\n"
              << "       plas_trace_compare --lowpass [--side N] [--channels C] [--filter-x K] [--filter-y K]\n"
              << "Runs deterministic C++/CUDA PLAS trace helpers.\n";
    return EXIT_SUCCESS;
  }

  try {
    if (argc > 1 && std::string(argv[1]) == "--lowpass") {
      return runLowPassDump(argc, argv);
    }

    const int side = argc > 1 ? std::stoi(argv[1]) : 16;
    plas::TensorShape shape{.channels = 3, .side = side};
    plas::PlasConfig config;
    config.minBlockSize = std::min(16, side);
    if (config.minBlockSize % 2 != 0) {
      --config.minBlockSize;
    }
    config.minBlurRadius = std::max(1, side / 4);
    config.improvementBreak = 1.0e-4F;
    config.useSeed = true;
    config.seed = 42;
    config.maxRadiusCount = 1;
    config.maxReordersPerBlockConfig = 4;

    plas::PlasSorter sorter(config);
    const std::vector<float> params = plas::generateRandomColorGrid(side, shape.channels, 3);
    const plas::SortResult result = sorter.sort(params, shape);
    std::cout << "side=" << side << '\n';
    std::cout << "total_reorders=" << result.totalReorders << '\n';
    std::cout << "stats_count=" << result.stats.size() << '\n';
    if (!result.stats.empty()) {
      const auto& first = result.stats.front();
      const auto& last = result.stats.back();
      std::cout << "first_shift=" << first.shiftY << ',' << first.shiftX << '\n';
      std::cout << "first_dist=" << first.previousDistance << "->" << first.currentDistance << '\n';
      std::cout << "last_dist=" << last.previousDistance << "->" << last.currentDistance << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << "plas_trace_compare: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
