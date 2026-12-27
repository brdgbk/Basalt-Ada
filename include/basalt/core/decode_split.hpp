// include/basalt/core/decode_split.hpp - the `basalt decode split` line: where a request's decode windows spent their
// verify, from the counters the serve path reads before and after them. Host only.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::core {

/// One request's decode windows: `verify_ms` as the serve loop timed them (the `basalt decode timing` line's verify),
/// `wait_ms` the host waiting for the GPU to reach each layer's CPU experts, `pool_ms` the CPU computing them (the GPU
/// runs the layer's VRAM experts beside it, so this is the most the CPU can have cost), and the experts counted on the
/// CPU, in VRAM and over PCIe, over `windows` windows of `layers` layers.
struct DecodeSplit {
    int64_t windows = 0, layers = 0;
    double verify_ms = 0, wait_ms = 0, pool_ms = 0;
    int64_t cpu = 0, hits = 0, pcie = 0;
};

/// The line after `basalt decode split: `; empty with no windows.
inline std::string decode_split_line(const DecodeSplit& s) {
    if (s.windows <= 0 || s.layers <= 0) return {};
    const double w = (double) s.windows, wl = w * (double) s.layers;
    const double v = std::max(0.0, s.verify_ms), wait = std::max(0.0, s.wait_ms), pool = std::max(0.0, s.pool_ms);
    char b[400];
    std::snprintf(b, sizeof b,
                  "%lld windows, verify %.2f ms a window: GPU up to the CPU's experts %.2f, CPU experts %.2f (at most "
                  "%.0f%% of the verify), the rest %.2f; per layer: %.2f CPU experts, %.2f VRAM hits, %.2f over PCIe",
                  (long long) s.windows, v / w, wait / w, pool / w, v > 0 ? std::min(100.0, 100.0 * pool / v) : 0.0,
                  std::max(0.0, v - wait - pool) / w, (double) s.cpu / wl, (double) s.hits / wl, (double) s.pcie / wl);
    return b;
}

}  // namespace basalt::core
