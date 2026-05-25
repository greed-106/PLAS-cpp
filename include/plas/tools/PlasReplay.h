#pragma once

#include "plas/core/PlasSorter.h"

#include <span>
#include <string>

namespace plas::tools {

/// Test-only replay entry point. It keeps Python random-plan parity checks out
/// of the installed public API while allowing validation tools to exercise the
/// exact same CUDA sorting implementation with recorded shifts/shuffles.
[[nodiscard]] SortResult sortHostWithReplay(
    std::span<const float> params,
    TensorShape shape,
    PlasConfig config,
    const std::string& replayPlanPath,
    bool strictReplay = true);

}  // namespace plas::tools
