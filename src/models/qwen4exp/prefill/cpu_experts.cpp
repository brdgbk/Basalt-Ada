#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>
#include <future>

namespace basalt::prefill {
using namespace detail;

// --exp prefill_cpu_rows=N: a copy over this link costs the time of N rows on the CPU pool, and each layer is split so
// that the two end together, whatever an expert's rows. 0 (the default): the share of the experts with few rows, below.
CpuSplitCost Prefill::Run::Chunk::cpu_split_cost() const {
    static const double copy = std::max(0.0, core::exp_flag("prefill_cpu_rows", 0));
    CpuSplitCost c;
    c.copy = copy;
    c.row = copy * (double) ((size_t) N * sizeof(float)) / (double) MAXBLOB();
    return c;
}

// The balanced split. An expert this read lent its slot for has a RAM copy too, so it is a candidate like any other the card
// does not hold now (`host_res`, the residency of this read, not the cache's table); one copied ahead stays on the
// card. With the K/V's room or the loan the split and the reply's text can differ, as they do with the adaptive tier.
void Prefill::Run::Chunk::Experts::Group::cpu_balance(const CpuSplitCost& cost) {
    std::vector<std::pair<int32_t, int32_t>> cand;   // (rows, expert)
    double on_link = 0;
    for (int32_t e = 0; e < m.g->n_expert; ++e) {
        const int32_t c = m.cnt[(size_t) e];
        if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) ||
            (!on_peer.empty() && on_peer[(size_t) e]) || (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)))
            continue;
        ++n_stream;
        int fd = -1;
        uint64_t fo = 0;
        if (ahead_n > 0 && m.ahead_layer[l & 1] == l && m.ahead_slot[l & 1][(size_t) e] >= 0) on_link += CpuSplitCost::kAhead;
        else if (m.src->pinned(l, e) || !m.src->file_extent(l, e, fd, fo)) cand.emplace_back(c, e);
        else on_link += 1;
    }
    std::sort(cand.begin(), cand.end());
    cpu_give(cand, std::min(cpu_take(cand, T, on_link, cost), (size_t) std::llround(m.cpu_share_now * (double) n_stream)));
}

// the first `take` of `cand` (rows, expert) to the CPU
void Prefill::Run::Chunk::Experts::Group::cpu_give(const std::vector<std::pair<int32_t, int32_t>>& cand, size_t take) {
    if (take == 0) return;
    on_cpu.assign((size_t) m.g->n_expert, 0);
    for (size_t i = 0; i < take; ++i) {
        on_cpu[(size_t) cand[i].second] = 1;
        rows_cpu += cand[i].first;
    }
    n_cpu = (int64_t) take;
    rows_local -= rows_cpu;
}

void Prefill::Run::Chunk::Experts::Group::cpu_select() {
    if (const CpuSplitCost cost = chunk.cpu_split_cost(); cpu_maybe && cost.copy > 0) {
        cpu_balance(cost);
        return;
    }
    if (cpu_maybe) {
        // Experts outside the VRAM cache with a host copy and few rows go to the CPU, fewest rows first, up to the
        // share at which the CPU and the GPU's streaming end together.  "Outside" is the cache's own table, not
        // the residency of this read: the slots a read lends, and which lent experts keep a RAM copy, follow its
        // loan (its chunk, the K/V mode's staging), and the CPU rounds an expert differently from the GPU.
        std::vector<std::pair<int32_t, int32_t>> cand;   // (rows, expert)
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (c == 0 || (m.cache && m.cache->slot_of(l, e) >= 0) || (!on_peer.empty() && on_peer[(size_t) e]) ||
                (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)))
                continue;
            ++n_stream;
            int fd = -1;
            uint64_t fo = 0;
            if (c <= basalt::kernels::cpu::MAXT && (m.src->pinned(l, e) || !m.src->file_extent(l, e, fd, fo)))
                cand.emplace_back(c, e);
        }
        std::sort(cand.begin(), cand.end());
        cpu_give(cand, std::min(cand.size(), (size_t) std::llround(m.cpu_share_now * (double) n_stream)));
    }
}

bool Prefill::Run::Chunk::Experts::Group::cpu_start() {
    // unweighted rows land in Dm's row order, so the combine weights them like any other row
    if (rows_cpu > 0) {
        if (!m.cpu_s && cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking) != cudaSuccess) {
            err = "prefill: cannot create the CPU experts' stream";
            return false;
        }
        const size_t want = (size_t) rows_cpu * N;
        if (m.cpu_rows_n < want) {
            // The routing sync has already retired the previous layer's upload.
            core::progress_at("reading the prompt (batched): the CPU share's rows, page-locked at layer", l, p0);
            if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
            m.cpu_rows = nullptr;
            m.cpu_rows_n = 0;
            const size_t cap = want * 2;   // headroom: few reallocations
            if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' rows";
                return false;
            }
            m.cpu_rows_n = cap;
            core::progress_at("reading the prompt (batched): layer", l, p0);
        }
        const int64_t r0c = T * K - rows_cpu;
        m.cpu_inputs.group((size_t) T, src_h + r0c, (size_t) rows_cpu);
        const size_t inputs = m.cpu_inputs.tokens.size();
        const basalt::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
        namespace kc = basalt::kernels::cpu;
        const bool q2 = kc::q2_native_kernels(cf.gu_type);
        if (q2 && m.cpu_actq.size() < inputs) m.cpu_actq.resize(inputs);
        const size_t act_stride = kc::native_act_stride();   // an EXL3 layer's activation is its floats
        if (!q2 && m.cpu_nact.size() < inputs * act_stride) m.cpu_nact.resize(inputs * act_stride);
        // the jobs are built here: the source's blob() is not for two threads at once
        m.cpu_jobs.clear();
        const bool per_exp = lay.has_per_expert(l);
        auto per_fmts = std::make_shared<std::vector<kc::NativeFmt>>();
        if (per_exp) per_fmts->reserve((size_t) m.g->n_expert);
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            if (!on_cpu[(size_t) e]) continue;
            kc::ExpertJobMulti j;
            j.blob = m.src->blob(l, e);
            if (j.blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
            if (per_exp) {
                kc::NativeFmt ef;
                std::string ferr;
                if (!kc::native_fmt(lay.gu_type(l, e), lay.d_type(l, e), cf.n_embd, cf.n_ff, ef, ferr,
                                    cf.swiglu_limit, lay.up_type(l, e))) {
                    err = "prefill: " + ferr;
                    return false;
                }
                per_fmts->push_back(ef);
                j.fmt = &per_fmts->back();
            }
            // a job holds MAXT rows; an expert with more is several jobs over the same weights, each row the same bits
            for (int32_t at = 0; at < m.cnt[(size_t) e]; at += kc::MAXT) {
                j.nt = std::min<int32_t>(kc::MAXT, m.cnt[(size_t) e] - at);
                for (int r = 0; r < j.nt; ++r) {
                    const int64_t pr = (int64_t) m.off[(size_t) e] + at + r;
                    const size_t slot = (size_t) m.cpu_inputs.slot[(size_t) src_h[(size_t) pr]];
                    if (q2) j.act[r] = &m.cpu_actq[slot];
                    else j.nact[r] = m.cpu_nact.data() + slot * act_stride;
                    j.out[r] = m.cpu_rows + (size_t) (pr - r0c) * N;
                }
                m.cpu_jobs.push_back(j);
            }
        }
        if (copy_cpu_inputs(m.cpu_rows, m.mixed, (size_t) N, m.cpu_inputs.tokens, m.cpu_s) != cudaSuccess) {
            cudaStreamSynchronize(m.cpu_s);
            err = "prefill: cannot submit CPU expert inputs";
            return false;
        }
        const bool balanced = chunk.cpu_split_cost().copy > 0;
        cpu_fut = std::async(std::launch::async, [&m = m, &cf, q2, inputs, &owner = owner, act_stride, per_fmts, balanced]() -> bool {
            const core::OnDevice od(m.device);
            if (cudaStreamSynchronize(m.cpu_s) != cudaSuccess) return false;
            // Each input may feed several jobs. Finish all quantization before any job writes back to cpu_rows.
            const auto quantize = [&](size_t from, size_t to) {
                for (size_t i = from; i < to; ++i) {
                    const float* x = m.cpu_rows + i * N;
                    if (q2) kc::act_quant_any(x, (int) N, m.cpu_actq[i]);
                    else kc::native_quant_act(cf, x, m.cpu_nact.data() + i * act_stride);
                }
            };
            // the balanced split sends rows of nearly every token here: a few threads, each token the same bits
            const size_t parts = balanced ? std::clamp<size_t>(inputs / 256, 1, 4) : 1;
            std::vector<std::future<void>> others;
            for (size_t i = 1; i < parts; ++i)
                others.push_back(std::async(std::launch::async, quantize, inputs * i / parts, inputs * (i + 1) / parts));
            quantize(0, inputs / parts);
            for (auto& f : others) f.get();
            owner.cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
            return true;
        });
    }
    return true;
}

}  // namespace basalt::prefill
