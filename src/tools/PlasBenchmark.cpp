#include "plas/core/PlasSorter.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
  int startPow2 = 4;
  int endPow2 = 10;
  int step = 1;
  float improvementBreak = 1.0e-4F;
  int minBlockSize = 16;
  int minBlurRadius = 1;
  int maxRadiusCount = 0;
  plas::BorderType borderTypeX = plas::BorderType::Circular;
  plas::BorderType borderTypeY = plas::BorderType::Reflect;
  bool includeReorders = false;
  std::filesystem::path inputF32;
  std::filesystem::path outputF32;
  std::filesystem::path outputIndicesI32;
  std::filesystem::path outputStatsCsv;
  int side = 0;
  int size = 512;
  int channels = 3;
  std::uint64_t seed = 42;
  bool vadOverBreak = false;
  int vadStartStep = 4;
  int vadEndStep = 15;
};

Options parseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto requireValue = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string("Missing value for ") + name);
      }
      return argv[++i];
    };
    if (arg == "--help") {
      std::cout << "Usage: plas_benchmark [--start-pow2 N] [--end-pow2 N] [--step N] "
                   "[--improvement-break X] [--min-block-size N] [--min-blur-radius N] "
                   "[--max-radius-count N] [--border-x TYPE] [--border-y TYPE] [--include-reorders]\n"
                   "       plas_benchmark --input-f32 PATH --side N [--channels C] [--seed N]\n"
                   "                      [--output-f32 PATH] [--output-indices-i32 PATH]\n"
                   "                      [--output-stats-csv PATH]\n"
                   "                      [same sort options]\n"
                   "       plas_benchmark --vad-over-break [--size N] [--vad-start-step N] [--vad-end-step N]\n";
      std::exit(EXIT_SUCCESS);
    }
    if (arg == "--start-pow2") {
      options.startPow2 = std::stoi(requireValue("--start-pow2"));
    } else if (arg == "--end-pow2") {
      options.endPow2 = std::stoi(requireValue("--end-pow2"));
    } else if (arg == "--step") {
      options.step = std::stoi(requireValue("--step"));
    } else if (arg == "--improvement-break") {
      options.improvementBreak = std::stof(requireValue("--improvement-break"));
    } else if (arg == "--min-block-size") {
      options.minBlockSize = std::stoi(requireValue("--min-block-size"));
    } else if (arg == "--min-blur-radius") {
      options.minBlurRadius = std::stoi(requireValue("--min-blur-radius"));
    } else if (arg == "--max-radius-count") {
      options.maxRadiusCount = std::stoi(requireValue("--max-radius-count"));
    } else if (arg == "--border-x") {
      options.borderTypeX = plas::borderTypeFromString(requireValue("--border-x"));
    } else if (arg == "--border-y") {
      options.borderTypeY = plas::borderTypeFromString(requireValue("--border-y"));
    } else if (arg == "--include-reorders") {
      options.includeReorders = true;
    } else if (arg == "--input-f32") {
      options.inputF32 = requireValue("--input-f32");
    } else if (arg == "--output-f32") {
      options.outputF32 = requireValue("--output-f32");
    } else if (arg == "--output-indices-i32") {
      options.outputIndicesI32 = requireValue("--output-indices-i32");
    } else if (arg == "--output-stats-csv") {
      options.outputStatsCsv = requireValue("--output-stats-csv");
    } else if (arg == "--side") {
      options.side = std::stoi(requireValue("--side"));
    } else if (arg == "--size") {
      options.size = std::stoi(requireValue("--size"));
    } else if (arg == "--channels") {
      options.channels = std::stoi(requireValue("--channels"));
    } else if (arg == "--seed") {
      options.seed = static_cast<std::uint64_t>(std::stoull(requireValue("--seed")));
    } else if (arg == "--vad-over-break") {
      options.vadOverBreak = true;
    } else if (arg == "--vad-start-step") {
      options.vadStartStep = std::stoi(requireValue("--vad-start-step"));
    } else if (arg == "--vad-end-step") {
      options.vadEndStep = std::stoi(requireValue("--vad-end-step"));
    } else {
      throw std::invalid_argument("Unknown argument: " + arg);
    }
  }
  return options;
}

std::vector<float> readInputF32(const std::filesystem::path& path, plas::TensorShape shape) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Failed to open input raw float32 file: " + path.string());
  }
  std::vector<float> values(shape.elementCount());
  file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
  if (!file) {
    throw std::runtime_error("Failed to read expected raw float32 payload");
  }
  return values;
}

template <typename T>
void writeBinaryVector(const std::filesystem::path& path, const std::vector<T>& values) {
  if (path.empty()) {
    return;
  }
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Failed to open output file: " + path.string());
  }
  file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
}

void writeStatsCsv(const std::filesystem::path& path, const std::vector<plas::ReorderStats>& stats) {
  if (path.empty()) {
    return;
  }
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream file(path);
  if (!file) {
    throw std::runtime_error("Failed to open stats CSV: " + path.string());
  }
  file << "radius,filter_size_x,filter_size_y,block_size,block_config,inner_iteration,shift_y,shift_x,"
          "previous_distance,current_distance,improvement_factor\n";
  file << std::setprecision(9);
  for (const plas::ReorderStats& stat : stats) {
    file << stat.radius << ',' << stat.filterSizeX << ',' << stat.filterSizeY << ',' << stat.blockSize << ','
         << stat.blockConfig << ',' << stat.innerIteration << ',' << stat.shiftY << ',' << stat.shiftX << ','
         << stat.previousDistance << ',' << stat.currentDistance << ',' << stat.improvementFactor << '\n';
  }
}

int log2IfPowerOfTwo(int value) {
  if (value <= 0 || (value & (value - 1)) != 0) {
    return -1;
  }
  int exponent = 0;
  while (value > 1) {
    value >>= 1;
    ++exponent;
  }
  return exponent;
}

void printHeader(bool includeReorders) {
  if (includeReorders) {
    std::cout << "i,size,duration,vad,total_reorders\n";
  } else {
    std::cout << "i,size,duration,vad\n";
  }
}

void printRow(int exponent, int side, const plas::SortResult& result, float vad, bool includeReorders) {
  std::cout << exponent << ',' << side << ',' << std::fixed << std::setprecision(6)
            << result.elapsedMilliseconds / 1000.0 << ',' << std::setprecision(6) << vad;
  if (includeReorders) {
    std::cout << ',' << result.totalReorders;
  }
  std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parseOptions(argc, argv);
    if (options.vadOverBreak) {
      const int side = options.inputF32.empty() ? options.size : options.side;
      if (side <= 0) {
        throw std::invalid_argument("--vad-over-break requires positive --size or --side with --input-f32");
      }
      plas::TensorShape shape{.channels = options.channels, .side = side};
      const std::vector<float> params = options.inputF32.empty()
                                            ? plas::generateRandomColorGrid(side, shape.channels, 3)
                                            : readInputF32(options.inputF32, shape);
      if (options.includeReorders) {
        std::cout << "ib_log,imp,duration,vad,total_reorders\n";
      } else {
        std::cout << "ib_log,imp,duration,vad\n";
      }
      for (int step = options.vadStartStep; step < options.vadEndStep; ++step) {
        const float ibLog = -static_cast<float>(step) / 2.0F;
        const float improvementBreak = std::pow(10.0F, ibLog);
        plas::PlasConfig config;
        config.minBlockSize = options.minBlockSize;
        config.minBlurRadius = options.minBlurRadius;
        config.improvementBreak = improvementBreak;
        config.borderTypeX = options.borderTypeX;
        config.borderTypeY = options.borderTypeY;
        config.useSeed = true;
        config.seed = options.seed;
        config.maxRadiusCount = options.maxRadiusCount;
        plas::PlasSorter sorter(config);
        const plas::SortResult result = sorter.sort(params, shape);
        const float vad = plas::computeVad(result.params, shape);
        std::cout << std::fixed << std::setprecision(6) << ibLog << ',' << improvementBreak << ','
                  << result.elapsedMilliseconds / 1000.0 << ',' << vad;
        if (options.includeReorders) {
          std::cout << ',' << result.totalReorders;
        }
        std::cout << '\n';
      }
      return EXIT_SUCCESS;
    }

    printHeader(options.includeReorders);
    if (!options.inputF32.empty()) {
      if (options.side <= 0 || options.channels <= 0) {
        throw std::invalid_argument("--input-f32 requires positive --side and --channels");
      }
      plas::TensorShape shape{.channels = options.channels, .side = options.side};
      plas::PlasConfig config;
      config.minBlockSize = options.minBlockSize;
      config.minBlurRadius = options.minBlurRadius;
      config.improvementBreak = options.improvementBreak;
      config.borderTypeX = options.borderTypeX;
      config.borderTypeY = options.borderTypeY;
      config.useSeed = true;
      config.seed = options.seed;
      config.maxRadiusCount = options.maxRadiusCount;

      const std::vector<float> params = readInputF32(options.inputF32, shape);
      plas::PlasSorter sorter(config);
      const plas::SortResult result = sorter.sort(params, shape);
      writeBinaryVector(options.outputF32, result.params);
      writeBinaryVector(options.outputIndicesI32, result.gridIndices);
      writeStatsCsv(options.outputStatsCsv, result.stats);
      const float vad = plas::computeVad(result.params, shape);
      printRow(log2IfPowerOfTwo(options.side), options.side, result, vad, options.includeReorders);
      return EXIT_SUCCESS;
    }

    for (int i = options.startPow2; i < options.endPow2; i += options.step) {
      const int side = 1 << i;
      plas::TensorShape shape{.channels = 3, .side = side};
      plas::PlasConfig config;
      config.minBlockSize = options.minBlockSize;
      config.minBlurRadius = options.minBlurRadius;
      config.improvementBreak = options.improvementBreak;
      config.borderTypeX = options.borderTypeX;
      config.borderTypeY = options.borderTypeY;
      config.useSeed = true;
      config.seed = options.seed;
      config.maxRadiusCount = options.maxRadiusCount;

      const std::vector<float> params = plas::generateRandomColorGrid(side, shape.channels, 3);
      plas::PlasSorter sorter(config);
      const plas::SortResult result = sorter.sort(params, shape);
      const float vad = plas::computeVad(result.params, shape);
      printRow(i, side, result, vad, options.includeReorders);
    }
  } catch (const std::exception& error) {
    std::cerr << "plas_benchmark: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
