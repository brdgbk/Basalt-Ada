// tests/core/decode_split_test.cpp - the `basalt decode split` line (core/decode_split.hpp): its per-window figures, the
// CPU share capped at the verify, the rest never below zero, and no line without windows. CPU only.
#include "basalt/core/decode_split.hpp"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what, const std::string& got) {
    std::printf("decode_split %-44s -> %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}
}  // namespace

int main() {
    using basalt::core::DecodeSplit;
    using basalt::core::decode_split_line;
    // 383 windows of 40 layers, as a 2080 Ti's chat reply: 22.25 ms of verify a window
    const std::string a = decode_split_line({383, 40, 383 * 22.25, 383 * 12.0, 383 * 7.0, 383 * 40 * 5, 383 * 40 * 3, 0});
    check(a.find("383 windows, verify 22.25 ms a window") == 0, "the windows and the verify a window", a);
    check(a.find("GPU up to the CPU's experts 12.00, CPU experts 7.00 (at most 31% of the verify), the rest 3.25") !=
              std::string::npos, "the split and the CPU's share", a);
    check(a.find("per layer: 5.00 CPU experts, 3.00 VRAM hits, 0.00 over PCIe") != std::string::npos, "per layer", a);
    // counters that ran past the verify (a window timed elsewhere): the share stops at 100%, the rest at 0
    const std::string b = decode_split_line({2, 40, 10.0, 8.0, 14.0, 0, 0, 0});
    check(b.find("(at most 100% of the verify), the rest 0.00") != std::string::npos, "capped", b);
    check(decode_split_line({0, 40, 1.0, 1.0, 1.0, 0, 0, 0}).empty(), "no windows, no line", "");
    return failures;
}
