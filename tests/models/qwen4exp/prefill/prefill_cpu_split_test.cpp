// The balanced CPU share of a prompt layer's experts (cpu_split.hpp): the rule against every possible split.
#include "models/qwen4exp/prefill/cpu_split.hpp"

#include <cstdio>
#include <random>

using namespace basalt::prefill;
using Cand = std::vector<std::pair<int32_t, int32_t>>;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAILED: %s\n", what);
    ++failures;
}

// the later end when the CPU takes the first k
static double end_time(const Cand& c, size_t k, int64_t tokens, double on_link, const CpuSplitCost& w) {
    int64_t rows = 0;
    double jobs = 0;
    for (size_t i = 0; i < k; ++i) {
        rows += c[i].first;
        jobs += (c[i].first + 7) / 8;
    }
    const double cpu = (double) rows + w.job * jobs + (w.row + w.quantize) * (double) std::min(tokens, rows);
    return std::max(cpu, w.copy * (on_link + (double) (c.size() - k)) + w.row * (double) rows);
}

int main() {
    static_assert(basalt::kernels::cpu::MAXT == 8);
    check(cpu_jobs_for(1) == 1 && cpu_jobs_for(8) == 1 && cpu_jobs_for(9) == 2 && cpu_jobs_for(64) == 8, "jobs of at most 8 rows");

    CpuSplitCost w;
    w.copy = 48;
    w.row = 48 * 10240 / 1.77e6;
    check(cpu_take({}, 100, 3, w) == 0, "no candidate");
    check(cpu_take({{1, 0}}, 100, 0, w) == 1, "one row is cheaper than a copy");
    check(cpu_take({{400, 0}}, 1000, 0, w) == 0, "400 rows are not");
    check(cpu_take({{20, 0}, {400, 1}}, 1000, 0, w) == 1, "an expert with more than 8 rows goes to the CPU beside a copy");

    std::mt19937 rng(1);
    for (int run = 0; run < 2000; ++run) {
        Cand c;
        const int n = 1 + (int) (rng() % 200), most = 1 + (int) (rng() % 300);
        for (int i = 0; i < n; ++i) c.emplace_back(1 + (int) (rng() % (unsigned) most), i);
        std::sort(c.begin(), c.end());
        w.copy = 1 + (double) (rng() % 200);
        w.row = w.copy * 10240 / 1.77e6;
        const int64_t tokens = 1 + (int64_t) (rng() % 4000);
        const double on_link = (double) (rng() % 40) / 2;
        const size_t got = cpu_take(c, tokens, on_link, w);
        double best = end_time(c, 0, tokens, on_link, w);
        for (size_t k = 1; k <= c.size(); ++k) best = std::min(best, end_time(c, k, tokens, on_link, w));
        if (end_time(c, got, tokens, on_link, w) > best * (1 + 1e-9)) {
            check(false, "the split that ends first");
            break;
        }
    }
    if (failures == 0) std::puts("prefill_cpu_split_test: OK");
    return failures != 0;
}
