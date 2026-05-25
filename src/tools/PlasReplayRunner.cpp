#include "plas/tools/PlasReplay.h"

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
  std::filesystem::path inputF32;
  std::filesystem::path replayPlan;
  std::filesystem::path outputF32;
  std::filesystem::path outputIndicesI32;
  std::filesystem::path outputStatsCsv;
  int side = 0;
  int channels = 3;
  int minBlockSize = 16;
  int minBlurRadius = 1;
  float improvementBreak = 1.0e-4F;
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
      std::cout << "Usage: plas_replay_runner --input-f32 PATH --replay-plan PATH --side N [--channels C]\n"
                   "                          [--min-block-size N] [--min-blur-radius N]\n"
                   "                          [--improvement-break X] [--output-f32 PATH]\n"
                   "                          [--output-indices-i32 PATH] [--output-stats-csv PATH]\n";
      std::exit(EXIT_SUCCESS);
    }
    if (arg == "--input-f32") {
      options.inputF32 = requireValue("--input-f32");
    } else if (arg == "--replay-plan") {
      options.replayPlan = requireValue("--replay-plan");
    } else if (arg == "--output-f32") {
      options.outputF32 = requireValue("--output-f32");
    } else if (arg == "--output-indices-i32") {
      options.outputIndicesI32 = requireValue("--output-indices-i32");
    } else if (arg == "--output-stats-csv") {
      options.outputStatsCsv = requireValue("--output-stats-csv");
    } else if (arg == "--side") {
      options.side = std::stoi(requireValue("--side"));
    } else if (arg == "--channels") {
      options.channels = std::stoi(requireValue("--channels"));
    } else if (arg == "--min-block-size") {
      options.minBlockSize = std::stoi(requireValue("--min-block-size"));
    } else if (arg == "--min-blur-radius") {
      options.minBlurRadius = std::stoi(requireValue("--min-blur-radius"));
    } else if (arg == "--improvement-break") {
      options.improvementBreak = std::stof(requireValue("--improvement-break"));
    } else {
      throw std::invalid_argument("Unknown argument: " + arg);
    }
  }
  if (options.inputF32.empty() || options.replayPlan.empty() || options.side <= 0 || options.channels <= 0) {
    throw std::invalid_argument("--input-f32, --replay-plan, positive --side, and positive --channels are required");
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

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parseOptions(argc, argv);
    const plas::TensorShape shape{.channels = options.channels, .side = options.side};
    plas::PlasConfig config;
    config.minBlockSize = options.minBlockSize;
    config.minBlurRadius = options.minBlurRadius;
    config.improvementBreak = options.improvementBreak;

    const std::vector<float> params = readInputF32(options.inputF32, shape);
    const plas::SortResult result = plas::tools::sortHostWithReplay(params, shape, config, options.replayPlan.string());
    writeBinaryVector(options.outputF32, result.params);
    writeBinaryVector(options.outputIndicesI32, result.gridIndices);
    writeStatsCsv(options.outputStatsCsv, result.stats);
    std::cout << "duration_ms,total_reorders\n" << std::fixed << std::setprecision(6) << result.elapsedMilliseconds << ','
              << result.totalReorders << '\n';
  } catch (const std::exception& error) {
    std::cerr << "plas_replay_runner: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
