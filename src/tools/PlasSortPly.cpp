#include "plas/core/PlasSorter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr float kC0 = 0.28209479177387814F;

struct PlyData {
  bool isBinary = false;
  std::size_t vertexCount = 0;
  std::vector<std::string> properties;
  std::vector<float> values;
};

struct Options {
  std::filesystem::path input;
  std::filesystem::path output;
  int minBlockSize = 16;
  int minBlurRadius = 1;
  float improvementBreak = 1.0e-4F;
  std::uint64_t seed = 42;
  std::size_t maxVertices = 0;
  int maxRadiusCount = 0;
  int maxReordersPerBlockConfig = 0;
  bool shuffle = true;
};

void printHelp() {
  std::cout << "Usage: plas_sort_ply --input PATH --output PATH [options]\n"
            << "Options:\n"
            << "  --min-block-size N\n"
            << "  --min-blur-radius N\n"
            << "  --improvement-break X\n"
            << "  --seed N\n"
            << "  --max-vertices N\n"
            << "  --max-radius-count N\n"
            << "  --max-reorders-per-block-config N\n"
            << "  --no-shuffle\n";
}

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
      printHelp();
      std::exit(EXIT_SUCCESS);
    }
    if (arg == "--input") {
      options.input = requireValue("--input");
    } else if (arg == "--output") {
      options.output = requireValue("--output");
    } else if (arg == "--min-block-size") {
      options.minBlockSize = std::stoi(requireValue("--min-block-size"));
    } else if (arg == "--min-blur-radius") {
      options.minBlurRadius = std::stoi(requireValue("--min-blur-radius"));
    } else if (arg == "--improvement-break") {
      options.improvementBreak = std::stof(requireValue("--improvement-break"));
    } else if (arg == "--seed") {
      options.seed = static_cast<std::uint64_t>(std::stoull(requireValue("--seed")));
    } else if (arg == "--max-vertices") {
      options.maxVertices = static_cast<std::size_t>(std::stoull(requireValue("--max-vertices")));
    } else if (arg == "--max-radius-count") {
      options.maxRadiusCount = std::stoi(requireValue("--max-radius-count"));
    } else if (arg == "--max-reorders-per-block-config") {
      options.maxReordersPerBlockConfig = std::stoi(requireValue("--max-reorders-per-block-config"));
    } else if (arg == "--no-shuffle") {
      options.shuffle = false;
    } else {
      throw std::invalid_argument("Unknown argument: " + arg);
    }
  }
  if (options.input.empty() || options.output.empty()) {
    throw std::invalid_argument("--input and --output are required");
  }
  return options;
}

PlyData readPly(const std::filesystem::path& path, std::size_t maxVertices) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Failed to open input PLY: " + path.string());
  }

  PlyData ply;
  std::string line;
  bool inVertex = false;
  while (std::getline(file, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    std::istringstream stream(line);
    std::string keyword;
    stream >> keyword;
    if (keyword == "format") {
      std::string format;
      stream >> format;
      if (format == "binary_little_endian") {
        ply.isBinary = true;
      } else if (format == "ascii") {
        ply.isBinary = false;
      } else {
        throw std::runtime_error("Unsupported PLY format: " + format);
      }
    } else if (keyword == "element") {
      std::string name;
      stream >> name;
      inVertex = name == "vertex";
      if (inVertex) {
        stream >> ply.vertexCount;
      }
    } else if (keyword == "property" && inVertex) {
      std::string type;
      std::string name;
      stream >> type >> name;
      if (type != "float" && type != "float32") {
        throw std::runtime_error("Only float vertex properties are supported");
      }
      ply.properties.push_back(name);
    } else if (keyword == "end_header") {
      break;
    }
  }

  if (ply.vertexCount == 0 || ply.properties.empty()) {
    throw std::runtime_error("PLY file has no supported vertex data");
  }
  if (maxVertices > 0) {
    ply.vertexCount = std::min(ply.vertexCount, maxVertices);
  }

  const std::size_t propertyCount = ply.properties.size();
  ply.values.resize(ply.vertexCount * propertyCount);
  if (ply.isBinary) {
    file.read(reinterpret_cast<char*>(ply.values.data()), static_cast<std::streamsize>(ply.values.size() * sizeof(float)));
    if (!file) {
      throw std::runtime_error("Failed to read binary PLY vertex payload");
    }
  } else {
    for (std::size_t row = 0; row < ply.vertexCount; ++row) {
      for (std::size_t property = 0; property < propertyCount; ++property) {
        if (!(file >> ply.values[row * propertyCount + property])) {
          throw std::runtime_error("Failed to read ASCII PLY vertex payload");
        }
      }
    }
  }
  return ply;
}

void writeBinaryPly(const std::filesystem::path& path, const PlyData& ply, const std::vector<float>& values) {
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Failed to open output PLY: " + path.string());
  }
  file << "ply\n";
  file << "format binary_little_endian 1.0\n";
  file << "element vertex " << values.size() / ply.properties.size() << "\n";
  for (const std::string& property : ply.properties) {
    file << "property float " << property << "\n";
  }
  file << "end_header\n";
  file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
}

std::unordered_map<std::string, std::size_t> propertyMap(const PlyData& ply) {
  std::unordered_map<std::string, std::size_t> indices;
  for (std::size_t i = 0; i < ply.properties.size(); ++i) {
    indices.emplace(ply.properties[i], i);
  }
  return indices;
}

std::size_t requireProperty(const std::unordered_map<std::string, std::size_t>& map, const std::string& name) {
  const auto it = map.find(name);
  if (it == map.end()) {
    throw std::runtime_error("Missing PLY property: " + name);
  }
  return it->second;
}

std::vector<std::size_t> pruneOrder(const PlyData& ply, const std::unordered_map<std::string, std::size_t>& indices, std::size_t keepCount) {
  const std::size_t propertyCount = ply.properties.size();
  const std::size_t opacity = requireProperty(indices, "opacity");
  const std::size_t scale0 = requireProperty(indices, "scale_0");
  const std::size_t scale1 = requireProperty(indices, "scale_1");
  const std::size_t scale2 = requireProperty(indices, "scale_2");

  std::vector<std::size_t> order(ply.vertexCount);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
    const float* left = &ply.values[lhs * propertyCount];
    const float* right = &ply.values[rhs * propertyCount];
    const double leftImpact = std::exp(static_cast<double>(left[scale0] + left[scale1] + left[scale2])) /
                              (1.0 + std::exp(-static_cast<double>(left[opacity])));
    const double rightImpact = std::exp(static_cast<double>(right[scale0] + right[scale1] + right[scale2])) /
                               (1.0 + std::exp(-static_cast<double>(right[opacity])));
    return leftImpact > rightImpact;
  });
  order.resize(keepCount);
  return order;
}

std::vector<float> gatherRows(const PlyData& ply, const std::vector<std::size_t>& rowOrder) {
  const std::size_t propertyCount = ply.properties.size();
  std::vector<float> rows(rowOrder.size() * propertyCount);
  for (std::size_t outputRow = 0; outputRow < rowOrder.size(); ++outputRow) {
    const std::size_t inputRow = rowOrder[outputRow];
    std::copy_n(
        ply.values.begin() + static_cast<std::ptrdiff_t>(inputRow * propertyCount),
        propertyCount,
        rows.begin() + static_cast<std::ptrdiff_t>(outputRow * propertyCount));
  }
  return rows;
}

std::vector<float> makeSortParams(
    const std::vector<float>& rows,
    std::size_t propertyCount,
    const std::unordered_map<std::string, std::size_t>& indices,
    int side) {
  const std::size_t x = requireProperty(indices, "x");
  const std::size_t y = requireProperty(indices, "y");
  const std::size_t z = requireProperty(indices, "z");
  const std::size_t fdc0 = requireProperty(indices, "f_dc_0");
  const std::size_t fdc1 = requireProperty(indices, "f_dc_1");
  const std::size_t fdc2 = requireProperty(indices, "f_dc_2");
  const std::size_t count = static_cast<std::size_t>(side) * side;

  float coordMin = std::numeric_limits<float>::infinity();
  float coordMax = -std::numeric_limits<float>::infinity();
  for (std::size_t row = 0; row < count; ++row) {
    const float* values = &rows[row * propertyCount];
    coordMin = std::min({coordMin, values[x], values[y], values[z]});
    coordMax = std::max({coordMax, values[x], values[y], values[z]});
  }
  const float coordRange = coordMax - coordMin;
  if (coordRange <= 0.0F) {
    throw std::runtime_error("Coordinate range is not positive");
  }

  std::vector<float> params(6 * count);
  for (std::size_t row = 0; row < count; ++row) {
    const int gridY = static_cast<int>(row / side);
    const int gridX = static_cast<int>(row % side);
    const float* values = &rows[row * propertyCount];
    const float channels[6] = {
        (values[x] - coordMin) / coordRange * 255.0F,
        (values[y] - coordMin) / coordRange * 255.0F,
        (values[z] - coordMin) / coordRange * 255.0F,
        std::clamp(values[fdc0] * kC0 + 0.5F, 0.0F, 1.0F) * 255.0F,
        std::clamp(values[fdc1] * kC0 + 0.5F, 0.0F, 1.0F) * 255.0F,
        std::clamp(values[fdc2] * kC0 + 0.5F, 0.0F, 1.0F) * 255.0F,
    };
    for (int channel = 0; channel < 6; ++channel) {
      params[(static_cast<std::size_t>(channel) * side + gridY) * side + gridX] = channels[channel];
    }
  }
  return params;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parseOptions(argc, argv);
    PlyData ply = readPly(options.input, options.maxVertices);
    const auto indices = propertyMap(ply);
    std::cout << "Loaded " << ply.vertexCount << " vertices with " << ply.properties.size() << " float properties\n";

    int side = static_cast<int>(std::sqrt(static_cast<double>(ply.vertexCount)));
    side = side / options.minBlockSize * options.minBlockSize;
    if (side <= 0) {
      throw std::runtime_error("Not enough vertices for the requested min block size");
    }
    const std::size_t keepCount = static_cast<std::size_t>(side) * side;
    std::vector<std::size_t> order = pruneOrder(ply, indices, keepCount);
    std::vector<float> rows = gatherRows(ply, order);

    if (options.shuffle) {
      std::mt19937 rng(static_cast<std::mt19937::result_type>(options.seed));
      std::vector<std::size_t> shuffled(keepCount);
      std::iota(shuffled.begin(), shuffled.end(), 0);
      std::shuffle(shuffled.begin(), shuffled.end(), rng);
      PlyData tmp = ply;
      tmp.vertexCount = keepCount;
      tmp.values = rows;
      rows = gatherRows(tmp, shuffled);
    }

    std::vector<float> params = makeSortParams(rows, ply.properties.size(), indices, side);
    plas::PlasConfig config;
    config.minBlockSize = options.minBlockSize;
    config.minBlurRadius = options.minBlurRadius;
    config.improvementBreak = options.improvementBreak;
    config.useSeed = true;
    config.seed = options.seed;
    config.maxRadiusCount = options.maxRadiusCount;
    config.maxReordersPerBlockConfig = options.maxReordersPerBlockConfig;

    plas::PlasSorter sorter(config);
    const plas::TensorShape shape{.channels = 6, .side = side};
    const plas::SortResult sorted = sorter.sort(params, shape);
    std::cout << "Sorted side=" << side << " vertices=" << keepCount << " duration_ms=" << sorted.elapsedMilliseconds
              << " reorders=" << sorted.totalReorders << "\n";

    std::vector<float> sortedRows(rows.size());
    const std::size_t propertyCount = ply.properties.size();
    for (std::size_t outputRow = 0; outputRow < keepCount; ++outputRow) {
      const std::size_t sourceRow = static_cast<std::size_t>(sorted.gridIndices[outputRow]);
      std::copy_n(
          rows.begin() + static_cast<std::ptrdiff_t>(sourceRow * propertyCount),
          propertyCount,
          sortedRows.begin() + static_cast<std::ptrdiff_t>(outputRow * propertyCount));
    }
    PlyData outputPly = ply;
    outputPly.vertexCount = keepCount;
    writeBinaryPly(options.output, outputPly, sortedRows);
    std::cout << "Wrote " << options.output << "\n";
  } catch (const std::exception& error) {
    std::cerr << "plas_sort_ply: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
