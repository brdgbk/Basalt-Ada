// src/models/qwen4exp/prefill/cpu_split.hpp - which of a layer's non-resident experts the CPU computes and which cross
// the link, when the split is balanced (--exp prefill_cpu_rows=N) and not a fixed share of the experts with few rows.
#pragma once

#include "basalt/kernels/cpu/expert.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::prefill {

/// What the balance weighs, in units of one row of one expert on the CPU pool. Constants of the run and no clock: the CPU
/// and the GPU round an expert differently, so a split that moved with timing would change the output from run to run.
struct CpuSplitCost {
    double copy = 0;       ///< one expert copied over the link (N of --exp prefill_cpu_rows=N)
    double job = 5;        ///< reading an expert's weights from RAM, once per job of at most MAXT rows
    double row = 0;        ///< one row of floats on the link: `copy` times its bytes over an expert's
    double quantize = 0.2; ///< quantizing one token's input for the pool
    /// The part of a copy still to be waited for when it was issued ahead of the routing (ahead.cpp).
    static constexpr double kAhead = 0.5;
};

/// The pool's jobs for one expert's `rows`.
inline int32_t cpu_jobs_for(int32_t rows) { return (rows + kernels::cpu::MAXT - 1) / kernels::cpu::MAXT; }

/// How many of `cand` (rows, expert; fewest rows first) the CPU takes so that the later of the two ends earliest: the CPU
/// with the rows it took and the inputs of their tokens (`tokens` at most), the link with the other candidates, the
/// results and `on_link` copies that cross it either way. The fewest such experts on a tie.
inline size_t cpu_take(const std::vector<std::pair<int32_t, int32_t>>& cand, int64_t tokens, double on_link,
                       const CpuSplitCost& c) {
    int64_t rows_taken = 0;
    double jobs = 0, link = c.copy * (on_link + (double) cand.size()), best = link;
    size_t take = 0;
    for (size_t i = 0; i < cand.size(); ++i) {
        const int32_t rows = cand[i].first;
        rows_taken += rows;
        jobs += cpu_jobs_for(rows);
        link += c.row * rows - c.copy;
        const double cpu = (double) rows_taken + c.job * jobs + (c.row + c.quantize) * (double) std::min(tokens, rows_taken);
        const double t = std::max(cpu, link);
        if (t < best) {
            best = t;
            take = i + 1;
        }
        if (cpu >= link) break;   // from here on only the CPU's time grows
    }
    return take;
}

}  // namespace basalt::prefill
