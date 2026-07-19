#ifndef SEPGRAPH_CPU_GPU_SPLIT_CUH
#define SEPGRAPH_CPU_GPU_SPLIT_CUH

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#include <framework/common.h>
#include <groute/device/cta_scheduler_hybrid.cuh>
#include <groute/graphs/common.h>
#include <utils/cuda_utils.h>
#include <utils/stopwatch.h>

namespace sepgraph {
namespace engine {

struct SplitStats {
    double build_time_ms = 0.0;
    double read_time_ms = 0.0;
    double plan_time_ms = 0.0;
    uint32_t input_vertices = 0;
    uint32_t cpu_seed_count = 0;
    uint32_t gpu_seed_count = 0;
    uint64_t affe = 0;
    uint64_t affv = 0;
    uint64_t gpu_affe = 0;
    uint64_t gpu_affv_estimate = 0;
    uint64_t cpu_affe = 0;
    uint64_t cpu_affv = 0;
    uint64_t resident_vertices = 0;
    uint32_t tuned_vertices = 0;
    uint32_t probe_vertices = 0;
    uint64_t probe_affe = 0;
    uint32_t cpu_model_outliers = 0;
    uint32_t gpu_model_outliers = 0;
    uint32_t gpu_idle_rounds = 0;
    uint32_t gpu_probe_samples = 0;
    double gpu_launch_ms = 0.0;
    uint32_t gpu_rate_samples = 0;
    double gpu_rate_ms_per_medge = 0.0;
    uint32_t gpu_model_samples = 0;
    uint64_t buffered_local_affe = 0;
    uint64_t buffered_remote_affe = 0;
    uint64_t buffered_hit_samples = 0;
    double buffered_hit_rate = 0.0;
    double buffered_dirty_rate = 0.0;
    double cpu_cost = 0.0;
    double gpu_cost = 0.0;
    double predicted_round_ms = 0.0;
    bool affv_exact = false;
    bool resident_all = true;
    bool model_calibrated = false;
    bool gpu_buffered = false;
};

struct SplitCosts {
    double cpu_edge = 1.0;
    double cpu_update = 0.0;
    double gpu_scan = 0.2;
    double remote_atomic = 1.0;
    double local_atomic = 0.05;
    double remote_merge = 1.0;
    double buffer_setup = 0.0;
    double tune_threshold = 1.15;
    double tune_fraction = 1.0;
    double calibration_decay = 0.90;
    double calibration_outlier_ratio = 3.0;
    double calibration_max_change = 2.0;
    uint64_t calibration_min_edges = 10000;
    uint32_t calibration_outlier_streak = 3;
    uint32_t probe_interval = 8;
    double probe_fraction = 0.03;
    size_t plan_threads = 1;
    size_t parallel_min_vertices = 4096;
    uint32_t buffer_sample_shift = 10;
    bool calibration_enabled = true;
    // -1 keeps a candidate slot for every target; non-negative values keep at
    // most that many distinct update targets resident for the current batch.
    int64_t resident_capacity = -1;
    // -1: cost model chooses, 0: remote, 1: buffered.
    int buffered_override = -1;
};

struct SplitFeedback {
    uint64_t cpu_affe = 0;
    uint64_t gpu_affe = 0;
    uint64_t gpu_affv = 0;
    uint64_t gpu_local_samples = 0;
    uint64_t gpu_remote_samples = 0;
    double cpu_ms = 0.0;
    double gpu_ms = 0.0;
    double gpu_merge_ms = 0.0;
    bool gpu_buffered = false;
    bool gpu_probe = false;
};

namespace cpu_gpu_split_detail {

struct BufferedPayload {
    index_t src;
    uint32_t distance;
};

template <typename TGraph, typename TValue, typename TBuffer>
struct BufferedEdgeOp {
    TGraph graph;
    index_t nnodes;
    uint64_t *candidates;
    uint32_t *dirty_flags;
    index_t *dirty_vertices;
    uint32_t *dirty_count;
    unsigned long long *sample_counts;
    uint64_t sample_mask;
    const uint32_t *resident_slots;
    bool resident_all;
    TValue *parent;
    TBuffer *buffer;

    __device__ __forceinline__ bool operator()(
            uint64_t edge, BufferedPayload payload) {
        const index_t dst = graph.edges_[edge];
        if (dst == UINT32_MAX || dst >= nnodes) return true;
        const uint32_t weight = (payload.src + dst) % 128 + 1;
        const uint32_t candidate = payload.distance + weight;
        const uint32_t slot = resident_all
                ? static_cast<uint32_t>(dst)
                : resident_slots[dst];
        if (!resident_all && slot == UINT32_MAX) {
            if ((edge & sample_mask) == 0) atomicAdd(&sample_counts[1], 1ull);
            const TBuffer old = atomicMin(&buffer[dst],
                                           static_cast<TBuffer>(candidate));
            if (candidate < old) {
                TValue observed = parent[dst];
                do {
                    observed = atomicCAS(&parent[dst], observed,
                                         static_cast<TValue>(payload.src));
                } while (candidate == buffer[dst] &&
                         parent[dst] != static_cast<TValue>(payload.src));
            }
            return true;
        }

        if ((edge & sample_mask) == 0) atomicAdd(&sample_counts[0], 1ull);

        const uint64_t packed =
                (static_cast<uint64_t>(candidate) << 32) | payload.src;
        const uint64_t old = atomicMin(
                reinterpret_cast<unsigned long long *>(&candidates[slot]),
                static_cast<unsigned long long>(packed));
        if (packed < old && atomicCAS(&dirty_flags[slot], 0u, 1u) == 0u) {
            dirty_vertices[atomicAdd(dirty_count, 1u)] = slot;
        }
        return true;
    }
};

template <typename TGraph, typename TValue, typename TBuffer>
__global__ void RelaxBufferedSimple(
        TGraph graph,
        const index_t *frontier,
        const uint32_t *source_buffer,
        uint32_t frontier_size,
        index_t nnodes,
        uint64_t *candidates,
        uint32_t *dirty_flags,
        index_t *dirty_vertices,
        uint32_t *dirty_count,
        unsigned long long *sample_counts,
        uint64_t sample_mask,
        const uint32_t *resident_slots,
        bool resident_all,
        TValue *parent,
        TBuffer *buffer) {
    BufferedEdgeOp<TGraph, TValue, TBuffer> edge_op{
            graph, nnodes, candidates, dirty_flags, dirty_vertices,
            dirty_count, sample_counts, sample_mask, resident_slots, resident_all,
            parent, buffer};
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
         pos < frontier_size; pos += blockDim.x * gridDim.x) {
        const index_t src = frontier[pos];
        const uint32_t distance = source_buffer[pos];
        if (src >= nnodes || distance == UINT32_MAX) continue;
        for (uint64_t edge = graph.begin_edge(src), end = graph.end_edge(src);
             edge < end; ++edge) {
            edge_op(edge, BufferedPayload{src, distance});
        }
    }
}

template <groute::dev::LBMode LB, typename TGraph,
          typename TValue, typename TBuffer>
__global__ void RelaxBufferedBalanced(
        TGraph graph,
        const index_t *frontier,
        const uint32_t *source_buffer,
        uint32_t frontier_size,
        index_t nnodes,
        uint64_t *candidates,
        uint32_t *dirty_flags,
        index_t *dirty_vertices,
        uint32_t *dirty_count,
        unsigned long long *sample_counts,
        uint64_t sample_mask,
        const uint32_t *resident_slots,
        bool resident_all,
        TValue *parent,
        TBuffer *buffer) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nthreads = blockDim.x * gridDim.x;
    const uint32_t rounded =
            ((frontier_size + blockDim.x - 1) / blockDim.x) * blockDim.x;
    BufferedEdgeOp<TGraph, TValue, TBuffer> edge_op{
            graph, nnodes, candidates, dirty_flags, dirty_vertices,
            dirty_count, sample_counts, sample_mask, resident_slots, resident_all,
            parent, buffer};

    for (uint32_t pos = tid; pos < rounded; pos += nthreads) {
        groute::dev::np_local<BufferedPayload> work = {0, 0};
        if (pos < frontier_size) {
            const index_t src = frontier[pos];
            const uint32_t distance = source_buffer[pos];
            if (src < nnodes && distance != UINT32_MAX) {
                work.start = graph.begin_edge(src);
                work.size = graph.end_edge(src) - work.start;
                work.meta_data = BufferedPayload{src, distance};
            }
        }
        groute::dev::CTAWorkSchedulerNew<BufferedPayload, LB>::schedule(
                work, edge_op, true);
    }
}

__global__ void MarkResident(const index_t *vertices, uint32_t count,
                             uint32_t *resident_slots) {
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
         pos < count; pos += blockDim.x * gridDim.x) {
        resident_slots[vertices[pos]] = pos;
    }
}

__global__ void ClearResident(const index_t *vertices, uint32_t count,
                              uint32_t *resident_slots) {
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
         pos < count; pos += blockDim.x * gridDim.x) {
        resident_slots[vertices[pos]] = UINT32_MAX;
    }
}

template <typename TValue, typename TBuffer>
__global__ void MergeBuffered(const index_t *dirty_vertices,
                              const uint32_t *dirty_count,
                              uint64_t *candidates,
                              uint32_t *dirty_flags,
                              const index_t *resident_vertices,
                              bool resident_all,
                              TValue *parent,
                              TBuffer *buffer) {
    const uint32_t count = *dirty_count;
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
         pos < count; pos += blockDim.x * gridDim.x) {
        const index_t slot = dirty_vertices[pos];
        const index_t dst = resident_all ? slot : resident_vertices[slot];
        const uint64_t packed = candidates[slot];
        const TBuffer candidate = static_cast<TBuffer>(packed >> 32);
        if (candidate < buffer[dst]) {
            buffer[dst] = candidate;
            parent[dst] = static_cast<TValue>(packed & 0xffffffffu);
        }
        candidates[slot] = UINT64_MAX;
        dirty_flags[slot] = 0;
    }
}

} // namespace cpu_gpu_split_detail

// Exponentially weighted linear regression over (million edges, milliseconds).
// The fitted intercept captures launch/thread setup cost; the slope captures
// steady-state scan cost. Until two useful samples exist, callers use the
// configured cost model.
struct SplitTimeModel {
    bool Observe(uint64_t edges, double time_ms, double decay,
                 uint64_t min_edges, double outlier_ratio,
                 double max_change, uint32_t outlier_limit) {
        if (edges < min_edges || time_ms <= 0.0) return false;
        const double x = static_cast<double>(edges) / 1000000.0;
        const double predicted = Predict(edges, 0.0);
        bool reset_for_regime_change = false;
        if (ready && predicted > 0.0 && outlier_ratio > 1.0) {
            const int direction = time_ms > predicted ? 1 : -1;
            const double ratio = time_ms > predicted
                    ? time_ms / predicted : predicted / time_ms;
            if (ratio > outlier_ratio) {
                rejected_samples++;
                if (direction == outlier_direction) {
                    outlier_streak++;
                } else {
                    outlier_direction = direction;
                    outlier_streak = 1;
                }
                if (outlier_streak < std::max<uint32_t>(1, outlier_limit)) {
                    return false;
                }
                ResetFit();
                reset_for_regime_change = true;
            } else {
                outlier_streak = 0;
                outlier_direction = 0;
            }
        }

        double sample_ms = time_ms;
        if (!reset_for_regime_change && ready && predicted > 0.0 &&
            max_change > 1.0) {
            sample_ms = std::max(predicted / max_change,
                                 std::min(predicted * max_change, sample_ms));
        }
        weight = weight * decay + 1.0;
        sum_x = sum_x * decay + x;
        sum_y = sum_y * decay + sample_ms;
        sum_xx = sum_xx * decay + x * x;
        sum_xy = sum_xy * decay + x * sample_ms;
        samples++;
        accepted_samples++;

        const double denominator = weight * sum_xx - sum_x * sum_x;
        if (samples >= 2 && denominator > 1e-9) {
            const double fitted_slope =
                    (weight * sum_xy - sum_x * sum_y) / denominator;
            const double fitted_intercept =
                    (sum_y - fitted_slope * sum_x) / weight;
            if (fitted_slope > 0.0 && fitted_intercept >= 0.0) {
                slope_ms_per_medge = fitted_slope;
                intercept_ms = fitted_intercept;
                ready = true;
            }
        }
        if (!ready) {
            slope_ms_per_medge = sample_ms / x;
            intercept_ms = 0.0;
        }
        return true;
    }

    double Predict(uint64_t edges, double fallback) const {
        if (edges == 0) return 0.0;
        if (!ready && samples == 0) return fallback;
        return intercept_ms + slope_ms_per_medge *
                static_cast<double>(edges) / 1000000.0;
    }

    bool calibrated() const { return samples != 0; }

    void ResetFit() {
        weight = 0.0;
        sum_x = 0.0;
        sum_y = 0.0;
        sum_xx = 0.0;
        sum_xy = 0.0;
        slope_ms_per_medge = 0.0;
        intercept_ms = 0.0;
        samples = 0;
        ready = false;
        outlier_streak = 0;
        outlier_direction = 0;
        regime_resets++;
    }

    double weight = 0.0;
    double sum_x = 0.0;
    double sum_y = 0.0;
    double sum_xx = 0.0;
    double sum_xy = 0.0;
    double slope_ms_per_medge = 0.0;
    double intercept_ms = 0.0;
    uint32_t samples = 0;
    uint32_t accepted_samples = 0;
    uint32_t rejected_samples = 0;
    uint32_t regime_resets = 0;
    uint32_t outlier_streak = 0;
    int outlier_direction = 0;
    bool ready = false;
};

// Probe rounds are controlled, small GPU samples. Their median is a more
// stable launch-cost estimate than the intercept fitted from contended rounds.
struct SplitProbeModel {
    void Observe(double time_ms) {
        if (time_ms <= 0.0) return;
        samples[cursor] = time_ms;
        cursor = (cursor + 1) % samples.size();
        count = std::min(count + 1, samples.size());
        total_samples++;
    }

    double Median() const {
        if (count == 0) return 0.0;
        std::array<double, 5> sorted = samples;
        std::sort(sorted.begin(), sorted.begin() + count);
        return sorted[count / 2];
    }

    bool calibrated() const { return count != 0; }

    std::array<double, 5> samples{{0.0, 0.0, 0.0, 0.0, 0.0}};
    size_t cursor = 0;
    size_t count = 0;
    uint32_t total_samples = 0;
};

struct SplitRateModel {
    void Observe(uint64_t edges, double time_ms, double launch_ms,
                 uint64_t min_edges) {
        if (edges < min_edges || time_ms <= launch_ms) return;
        const double rate = (time_ms - launch_ms) * 1000000.0 /
                static_cast<double>(edges);
        samples[cursor] = rate;
        cursor = (cursor + 1) % samples.size();
        count = std::min(count + 1, samples.size());
        total_samples++;
    }

    double Median() const {
        if (count == 0) return 0.0;
        std::array<double, 9> sorted = samples;
        std::sort(sorted.begin(), sorted.begin() + count);
        return sorted[count / 2];
    }

    bool calibrated() const { return count != 0; }

    std::array<double, 9> samples{{0.0, 0.0, 0.0, 0.0, 0.0,
                                   0.0, 0.0, 0.0, 0.0}};
    size_t cursor = 0;
    size_t count = 0;
    uint32_t total_samples = 0;
};

// A decayed ratio over sampled events. Buffered execution uses it for the
// resident-edge hit rate and for the fraction of resident targets that become
// dirty. Both observations are already produced by execution, so planning does
// not need another graph traversal.
struct SplitRatioModel {
    void Observe(double part, double total, double decay) {
        if (total <= 0.0 || part < 0.0) return;
        const double bounded = std::min(part, total);
        part_weight = part_weight * decay + bounded;
        total_weight = total_weight * decay + total;
        samples++;
        observed_events += static_cast<uint64_t>(total);
    }

    double Predict(double fallback) const {
        if (total_weight <= 0.0) return fallback;
        return std::max(0.0, std::min(1.0, part_weight / total_weight));
    }

    bool calibrated() const { return total_weight > 0.0; }

    double part_weight = 0.0;
    double total_weight = 0.0;
    uint32_t samples = 0;
    uint64_t observed_events = 0;
};

// CPU-owned state for degree-based CPU/GPU execution splitting. GPU-specific
// worklist upload and policy execution remain the Engine's responsibility.
template <typename TValue, typename TBuffer>
class CpuGpuSplit {
public:
    CpuGpuSplit() = default;
    ~CpuGpuSplit() { ReleaseGpu(); }
    CpuGpuSplit(const CpuGpuSplit &) = delete;
    CpuGpuSplit &operator=(const CpuGpuSplit &) = delete;
    const std::vector<index_t> &gpu_frontier() const { return gpu_frontier_; }
    std::vector<index_t> &cpu_frontier() { return cpu_frontier_; }
    std::vector<TBuffer> &cpu_source_buffer() { return cpu_source_buffer_; }
    std::vector<index_t> &gpu_frontier() { return gpu_frontier_; }
    std::vector<uint64_t> &candidates() { return candidates_; }
    const std::vector<TBuffer> &gpu_source_buffer() const { return gpu_source_buffer_; }

    void Clear() {
        cpu_frontier_.clear();
        cpu_source_buffer_.clear();
        gpu_frontier_.clear();
        gpu_source_buffer_.clear();
    }

    void BeginBatch(index_t nnodes, const SplitCosts &costs) {
        Clear();
        costs_ = costs;
        const uint32_t sample_shift = std::min<uint32_t>(
                62, costs_.buffer_sample_shift);
        buffer_sample_mask_ = sample_shift == 0 ? 0
                : (uint64_t(1) << sample_shift) - 1;
        last_buffered_local_samples_ = 0;
        last_buffered_remote_samples_ = 0;
        batch_edges_.clear();
        batch_sources_.clear();
        batch_targets_.clear();
        batch_target_samples_.clear();
        resident_vertices_.clear();
        resident_all_ = costs_.resident_capacity < 0;
        resident_loaded_epoch_ = 0;
        if (source_epoch_.size() < nnodes) {
            source_epoch_.resize(nnodes, 0);
            target_epoch_.resize(nnodes, 0);
            owner_epoch_.resize(nnodes, 0);
            base_owner_.resize(nnodes, 0);
        }
        if (++epoch_ == 0) {
            std::fill(source_epoch_.begin(), source_epoch_.end(), 0);
            std::fill(target_epoch_.begin(), target_epoch_.end(), 0);
            std::fill(owner_epoch_.begin(), owner_epoch_.end(), 0);
            epoch_ = 1;
        }
        collecting_ = true;
        base_cpu_edges_ = 0.0;
        base_gpu_edges_ = 0.0;
    }

    void NoteEdge(index_t src, index_t dst) {
        if (!collecting_) return;
        batch_edges_.emplace_back(src, dst);
    }

    template <typename THostGraph>
    SplitStats PlanBatch(const THostGraph &graph,
                         const TBuffer *buffer,
                         index_t nnodes) {
        Clear();
        Stopwatch stopwatch(true);
        SplitStats stats;
        collecting_ = false;
        for (const auto &edge : batch_edges_) {
            const index_t src = edge.first;
            const index_t dst = edge.second;
            if (src >= nnodes || dst >= nnodes || buffer[src] == UINT32_MAX) continue;
            batch_target_samples_.push_back(dst);
            if (source_epoch_[src] != epoch_) {
                source_epoch_[src] = epoch_;
                batch_sources_.push_back(src);
                stats.affe += graph.sync_vertices_[src].degree;
            }
            if (target_epoch_[dst] != epoch_) {
                target_epoch_[dst] = epoch_;
                batch_targets_.push_back(dst);
                stats.affv++;
            }
        }
        if (!resident_all_) {
            const size_t capacity = static_cast<size_t>(
                    std::max<int64_t>(0, costs_.resident_capacity));
            const size_t count = std::min(capacity, batch_targets_.size());
            if (count == batch_targets_.size()) {
                resident_vertices_ = batch_targets_;
            } else if (count != 0) {
                std::sort(batch_target_samples_.begin(),
                          batch_target_samples_.end());
                std::vector<std::pair<uint32_t, index_t> > frequency;
                for (size_t begin = 0; begin < batch_target_samples_.size();) {
                    size_t end = begin + 1;
                    while (end < batch_target_samples_.size() &&
                           batch_target_samples_[end] ==
                                   batch_target_samples_[begin]) {
                        ++end;
                    }
                    frequency.emplace_back(
                            static_cast<uint32_t>(end - begin),
                            batch_target_samples_[begin]);
                    begin = end;
                }
                std::sort(frequency.begin(), frequency.end(),
                          [](const std::pair<uint32_t, index_t> &lhs,
                             const std::pair<uint32_t, index_t> &rhs) {
                              if (lhs.first != rhs.first) {
                                  return lhs.first > rhs.first;
                              }
                              return lhs.second < rhs.second;
                          });
                resident_vertices_.reserve(count);
                for (size_t i = 0; i < count; ++i) {
                    resident_vertices_.push_back(frequency[i].second);
                }
            }
        }
        stats.resident_vertices = resident_all_
                ? static_cast<uint64_t>(nnodes)
                : static_cast<uint64_t>(resident_vertices_.size());
        stats.resident_all = resident_all_;
        stats.input_vertices = static_cast<uint32_t>(batch_sources_.size());
        stats.affv_exact = true;
        affv_per_edge_ = stats.affe == 0
                ? 0.0 : static_cast<double>(stats.affv) / stats.affe;
        buffered_ = PickBuffered(stats.affe, stats.affv);
        SplitList(graph, buffer, nnodes, batch_sources_, false, nullptr, false, stats);
        stopwatch.stop();
        stats.build_time_ms = stopwatch.ms();
        stats.plan_time_ms = stats.build_time_ms;
        stats.gpu_buffered = buffered_;
        return stats;
    }

    template <typename THostGraph>
    SplitStats PlanRound(const THostGraph &graph,
                         const TValue *value,
                         const TBuffer *buffer,
                         index_t nnodes,
                         const std::vector<index_t> &active) {
        Clear();
        Stopwatch stopwatch(true);
        SplitStats stats;
        if (costs_.buffered_override < 0) {
            uint64_t active_edges = 0;
            for (index_t src : active) {
                if (src >= nnodes || buffer[src] == UINT32_MAX ||
                    !(buffer[src] < static_cast<TBuffer>(value[src]))) continue;
                active_edges += graph.sync_vertices_[src].degree;
            }
            const uint64_t estimated_targets = static_cast<uint64_t>(
                    active_edges * affv_per_edge_ + 0.5);
            buffered_ = PickBuffered(active_edges, estimated_targets);
        }
        SplitList(graph, buffer, nnodes, active, true, value, false, stats);
        if (costs_.buffered_override < 0) {
            buffered_ = PickRoundBuffered(stats.cpu_affe, stats.gpu_affe);
        }
        Tune(graph, stats);
        ProbeRemote(graph, stats);
        stats.cpu_seed_count = static_cast<uint32_t>(cpu_frontier_.size());
        stats.gpu_seed_count = static_cast<uint32_t>(gpu_frontier_.size());
        stats.cpu_affv = static_cast<uint64_t>(
                stats.cpu_affe * affv_per_edge_ + 0.5);
        stats.gpu_affv_estimate = static_cast<uint64_t>(
                stats.gpu_affe * affv_per_edge_ + 0.5);
        stats.model_calibrated = TimeModelsReady();
        stats.resident_vertices = resident_all_
                ? static_cast<uint64_t>(nnodes)
                : static_cast<uint64_t>(resident_vertices_.size());
        stats.resident_all = resident_all_;
        ModelStats(stats);
        stopwatch.stop();
        stats.build_time_ms = stopwatch.ms();
        stats.plan_time_ms = stats.build_time_ms;
        stats.gpu_buffered = buffered_;
        return stats;
    }

    template <typename THostGraph>
    SplitStats BuildAll(const THostGraph &graph,
                                const TValue *value,
                                const TBuffer *buffer,
                                index_t nnodes,
                                uint32_t degree_threshold,
                                size_t requested_threads) {
        Clear();
        Stopwatch stopwatch(true);
        SplitStats result;
        if (nnodes == 0) {
            stopwatch.stop();
            result.build_time_ms = stopwatch.ms();
            return result;
        }

        const size_t worker_count = std::max<size_t>(
                1, std::min<size_t>(nnodes, requested_threads));
        struct Counts {
            uint64_t cpu = 0;
            uint64_t gpu = 0;
            uint64_t cpu_edges = 0;
            uint64_t gpu_edges = 0;
        };
        std::vector<Counts> counts(worker_count);
        std::vector<std::thread> workers;
        workers.reserve(worker_count);

        for (size_t worker = 0; worker < worker_count; worker++) {
            const size_t begin = static_cast<size_t>(nnodes) * worker / worker_count;
            const size_t end = static_cast<size_t>(nnodes) * (worker + 1) / worker_count;
            workers.emplace_back([&, worker, begin, end]() {
                for (size_t raw = begin; raw < end; raw++) {
                    index_t node = static_cast<index_t>(raw);
                    if (graph.sync_vertices_[node].degree <= degree_threshold) {
                        counts[worker].cpu++;
                        counts[worker].cpu_edges +=
                                graph.sync_vertices_[node].degree;
                    } else {
                        counts[worker].gpu++;
                        counts[worker].gpu_edges +=
                                graph.sync_vertices_[node].degree;
                    }
                }
            });
        }
        for (auto &worker : workers) worker.join();

        std::vector<uint64_t> cpu_offsets(worker_count);
        std::vector<uint64_t> gpu_offsets(worker_count);
        uint64_t cpu_total = 0;
        uint64_t gpu_total = 0;
        for (size_t worker = 0; worker < worker_count; worker++) {
            cpu_offsets[worker] = cpu_total;
            gpu_offsets[worker] = gpu_total;
            cpu_total += counts[worker].cpu;
            gpu_total += counts[worker].gpu;
            result.cpu_affe += counts[worker].cpu_edges;
            result.gpu_affe += counts[worker].gpu_edges;
        }
        cpu_frontier_.resize(cpu_total);
        cpu_source_buffer_.resize(cpu_total);
        gpu_frontier_.resize(gpu_total);

        workers.clear();
        for (size_t worker = 0; worker < worker_count; worker++) {
            const size_t begin = static_cast<size_t>(nnodes) * worker / worker_count;
            const size_t end = static_cast<size_t>(nnodes) * (worker + 1) / worker_count;
            workers.emplace_back([&, worker, begin, end]() {
                uint64_t cpu_pos = cpu_offsets[worker];
                uint64_t gpu_pos = gpu_offsets[worker];
                for (size_t raw = begin; raw < end; raw++) {
                    index_t node = static_cast<index_t>(raw);
                    if (graph.sync_vertices_[node].degree <= degree_threshold) {
                        cpu_frontier_[cpu_pos] = node;
                        // CPU execution uses an immutable pre-GPU snapshot.
                        cpu_source_buffer_[cpu_pos++] = buffer[node];
                    } else {
                        gpu_frontier_[gpu_pos++] = node;
                    }
                }
            });
        }
        for (auto &worker : workers) worker.join();

        stopwatch.stop();
        result.build_time_ms = stopwatch.ms();
        result.input_vertices = nnodes;
        result.affe = result.cpu_affe + result.gpu_affe;
        result.cpu_seed_count = static_cast<uint32_t>(cpu_total);
        result.gpu_seed_count = static_cast<uint32_t>(gpu_total);
        return result;
    }

    template <typename THostGraph>
    SplitStats BuildActive(const THostGraph &graph,
                                   const TValue *value,
                                   const TBuffer *buffer,
                                   index_t nnodes,
                                   uint32_t degree_threshold,
                                   const std::vector<index_t> &active) {
        Clear();
        Stopwatch stopwatch(true);
        SplitStats result;
        for (index_t node : active) {
            if (node >= nnodes || buffer[node] == UINT32_MAX ||
                !(buffer[node] < static_cast<TBuffer>(value[node]))) {
                continue;
            }
            result.input_vertices++;
            const uint64_t edges = graph.sync_vertices_[node].degree;
            result.affe += edges;
            if (edges <= degree_threshold) {
                cpu_frontier_.push_back(node);
                cpu_source_buffer_.push_back(buffer[node]);
                result.cpu_seed_count++;
                result.cpu_affe += edges;
            } else {
                gpu_frontier_.push_back(node);
                result.gpu_seed_count++;
                result.gpu_affe += edges;
            }
        }
        stopwatch.stop();
        result.build_time_ms = stopwatch.ms();
        return result;
    }

    void ResetCpu(index_t nnodes) {
        const size_t capacity = std::max<index_t>(1, nnodes);
        if (candidates_.size() < capacity) {
            candidates_.resize(capacity, UINT64_MAX);
            cpu_dirty_flags_.resize(capacity, 0);
        }
        cpu_dirty_vertices_.clear();
    }

    template <typename THostGraph>
    double RunCpu(const THostGraph &graph,
                 TValue *value,
                 index_t nnodes,
                 uint32_t degree_threshold,
                 bool consume_active,
                 size_t requested_threads) {
        const size_t frontier_size = cpu_frontier_.size();
        const size_t worker_count = std::max<size_t>(
                1, std::min(frontier_size == 0 ? size_t(1) : frontier_size,
                            requested_threads));
        std::vector<std::thread> workers;
        std::vector<std::vector<index_t> > thread_dirty(worker_count);
        workers.reserve(worker_count);
        Stopwatch stopwatch(true);
        for (size_t worker = 0; worker < worker_count; worker++) {
            const size_t begin = frontier_size * worker / worker_count;
            const size_t end = frontier_size * (worker + 1) / worker_count;
            workers.emplace_back([&, worker, begin, end]() {
                std::vector<index_t> &dirty = thread_dirty[worker];
                for (size_t pos = begin; pos < end; pos++) {
                    const index_t node = cpu_frontier_[pos];
                    const TBuffer distance = cpu_source_buffer_[pos];
                    if (node >= nnodes || distance == UINT32_MAX ||
                        graph.sync_vertices_[node].degree > degree_threshold) {
                        continue;
                    }
                    if (consume_active) {
                        if (!(distance < static_cast<TBuffer>(value[node]))) continue;
                        value[node] = static_cast<TValue>(distance);
                    }
                    const uint64_t edge_begin = graph.sync_vertices_[node].index;
                    const uint64_t edge_end = edge_begin + graph.sync_vertices_[node].degree;
                    for (uint64_t edge = edge_begin; edge < edge_end; edge++) {
                        index_t dst = graph.edges_[edge];
                        if (dst == UINT32_MAX || dst >= nnodes) continue;
                        const TBuffer candidate = static_cast<TBuffer>(
                                distance + static_cast<TBuffer>((node + dst) % 128 + 1));
                        const uint64_t packed =
                                (static_cast<uint64_t>(candidate) << 32) | node;
                        uint64_t *slot = &candidates_[dst];
                        uint64_t observed = __atomic_load_n(slot, __ATOMIC_RELAXED);
                        bool updated = false;
                        while (packed < observed) {
                            if (__atomic_compare_exchange_n(
                                    slot, &observed, packed, true,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                                updated = true;
                                break;
                            }
                        }
                        if (updated && __atomic_exchange_n(
                                &cpu_dirty_flags_[dst], 1u,
                                __ATOMIC_RELAXED) == 0u) {
                            dirty.push_back(dst);
                        }
                    }
                }
            });
        }
        for (auto &worker : workers) worker.join();
        size_t dirty_count = 0;
        for (const auto &dirty : thread_dirty) dirty_count += dirty.size();
        cpu_dirty_vertices_.reserve(dirty_count);
        for (auto &dirty : thread_dirty) {
            cpu_dirty_vertices_.insert(cpu_dirty_vertices_.end(),
                                       dirty.begin(), dirty.end());
        }
        stopwatch.stop();
        return stopwatch.ms();
    }

    void ConsumeGpu(TValue *value) {
        for (size_t i = 0; i < gpu_frontier_.size(); ++i) {
            value[gpu_frontier_[i]] = static_cast<TValue>(gpu_source_buffer_[i]);
        }
    }

    template <typename TDeviceGraph>
    double RunBuffered(TDeviceGraph graph, index_t nnodes,
                       TValue *parent, TBuffer *buffer,
                       common::LoadBalancing load_balancing) {
        EnsureGpu(nnodes, gpu_frontier_.size());
        last_buffered_local_samples_ = 0;
        last_buffered_remote_samples_ = 0;
        if (gpu_frontier_.empty()) return 0.0;
        Stopwatch stopwatch(true);
        GROUTE_CUDA_CHECK(cudaMemcpy(d_gpu_frontier_, gpu_frontier_.data(),
                sizeof(index_t) * gpu_frontier_.size(), cudaMemcpyHostToDevice));
        GROUTE_CUDA_CHECK(cudaMemcpy(d_gpu_source_buffer_, gpu_source_buffer_.data(),
                sizeof(TBuffer) * gpu_source_buffer_.size(), cudaMemcpyHostToDevice));
        GROUTE_CUDA_CHECK(cudaMemset(d_dirty_count_, 0, sizeof(uint32_t)));
        GROUTE_CUDA_CHECK(cudaMemset(d_buffer_samples_, 0,
                                    sizeof(uint64_t) * 2));
        LoadResident();
        const uint32_t blocks = std::min<uint32_t>(
                65535, (static_cast<uint32_t>(gpu_frontier_.size()) + 255) / 256);
        const uint32_t frontier_size = static_cast<uint32_t>(gpu_frontier_.size());
#define SEPGRAPH_LAUNCH_BUFFERED(kernel)                                    \
        kernel<<<blocks, 256>>>(                                            \
                graph, d_gpu_frontier_,                                     \
                reinterpret_cast<const uint32_t *>(d_gpu_source_buffer_),   \
                frontier_size, nnodes, d_gpu_candidates_, d_dirty_flags_,   \
                d_dirty_vertices_, d_dirty_count_, d_buffer_samples_,       \
                buffer_sample_mask_, d_resident_slots_, resident_all_,      \
                parent, buffer)
        switch (load_balancing) {
            case common::LoadBalancing::NONE:
                SEPGRAPH_LAUNCH_BUFFERED(
                        cpu_gpu_split_detail::RelaxBufferedSimple);
                break;
            case common::LoadBalancing::COARSE_GRAINED:
                SEPGRAPH_LAUNCH_BUFFERED(cpu_gpu_split_detail::
                        RelaxBufferedBalanced<groute::dev::LB_COARSE_GRAINED>);
                break;
            case common::LoadBalancing::FINE_GRAINED:
                SEPGRAPH_LAUNCH_BUFFERED(cpu_gpu_split_detail::
                        RelaxBufferedBalanced<groute::dev::LB_FINE_GRAINED>);
                break;
            case common::LoadBalancing::HYBRID:
                SEPGRAPH_LAUNCH_BUFFERED(cpu_gpu_split_detail::
                        RelaxBufferedBalanced<groute::dev::LB_HYBRID>);
                break;
        }
#undef SEPGRAPH_LAUNCH_BUFFERED
        GROUTE_CUDA_CHECK(cudaDeviceSynchronize());
        stopwatch.stop();
        uint64_t samples[2] = {0, 0};
        GROUTE_CUDA_CHECK(cudaMemcpy(samples, d_buffer_samples_,
                                    sizeof(samples), cudaMemcpyDeviceToHost));
        last_buffered_local_samples_ = samples[0];
        last_buffered_remote_samples_ = samples[1];
        return stopwatch.ms();
    }

    double MergeBuffered(TValue *parent, TBuffer *buffer, uint32_t *dirty_count) {
        Stopwatch stopwatch(true);
        uint32_t count = 0;
        GROUTE_CUDA_CHECK(cudaMemcpy(&count, d_dirty_count_, sizeof(count),
                                    cudaMemcpyDeviceToHost));
        if (dirty_count) *dirty_count = count;
        if (count != 0) {
            const uint32_t blocks = std::min<uint32_t>(65535, (count + 255) / 256);
            cpu_gpu_split_detail::MergeBuffered<<<blocks, 256>>>(
                    d_dirty_vertices_, d_dirty_count_, d_gpu_candidates_,
                    d_dirty_flags_, d_resident_vertices_, resident_all_,
                    parent, buffer);
            GROUTE_CUDA_CHECK(cudaDeviceSynchronize());
        }
        stopwatch.stop();
        return stopwatch.ms();
    }

    double MergeCpu(TValue *parent, TBuffer *buffer, index_t) {
        Stopwatch stopwatch(true);
        for (index_t dst : cpu_dirty_vertices_) {
            uint64_t packed = candidates_[dst];
            if (packed != UINT64_MAX) {
                TBuffer candidate = static_cast<TBuffer>(packed >> 32);
                TValue src = static_cast<TValue>(packed & 0xffffffffu);
                if (candidate < buffer[dst]) {
                    buffer[dst] = candidate;
                    parent[dst] = src;
                }
            }
            candidates_[dst] = UINT64_MAX;
            cpu_dirty_flags_[dst] = 0;
        }
        stopwatch.stop();
        return stopwatch.ms();
    }

    uint64_t CpuDirtyCount() const { return cpu_dirty_vertices_.size(); }
    uint64_t BufferedLocalSamples() const {
        return last_buffered_local_samples_;
    }
    uint64_t BufferedRemoteSamples() const {
        return last_buffered_remote_samples_;
    }
    uint64_t BufferedRemoteEstimate(uint64_t edges) const {
        const uint64_t samples = last_buffered_local_samples_ +
                last_buffered_remote_samples_;
        if (samples == 0) {
            return static_cast<uint64_t>(
                    edges * (1.0 - BufferedHitRate(edges)) + 0.5);
        }
        return static_cast<uint64_t>(
                static_cast<double>(edges) * last_buffered_remote_samples_ /
                samples + 0.5);
    }

    void Report(const SplitFeedback &feedback) {
        if (!costs_.calibration_enabled) return;
        cpu_time_model_.Observe(feedback.cpu_affe, feedback.cpu_ms,
                                costs_.calibration_decay,
                                costs_.calibration_min_edges,
                                costs_.calibration_outlier_ratio,
                                costs_.calibration_max_change,
                                costs_.calibration_outlier_streak);
        if (feedback.gpu_probe && !feedback.gpu_buffered) {
            gpu_probe_model_.Observe(feedback.gpu_ms);
        } else if (feedback.gpu_buffered) {
            const uint64_t samples = feedback.gpu_local_samples +
                    feedback.gpu_remote_samples;
            double hit_rate = BufferedHitRate(feedback.gpu_affe);
            if (samples != 0) {
                buffered_hit_model_.Observe(
                        feedback.gpu_local_samples, samples,
                        costs_.calibration_decay);
                hit_rate = static_cast<double>(feedback.gpu_local_samples) /
                        samples;
            }
            if (feedback.gpu_affe >= costs_.calibration_min_edges) {
                gpu_buffered_time_model_.Observe(
                        BufferedModelEdges(feedback.gpu_affe, hit_rate),
                        feedback.gpu_ms, costs_.calibration_decay, 1,
                        costs_.calibration_outlier_ratio,
                        costs_.calibration_max_change,
                        costs_.calibration_outlier_streak);
            }

            const double resident_targets =
                    BufferedResidentTargets(feedback.gpu_affe);
            buffered_dirty_model_.Observe(
                    feedback.gpu_affv, resident_targets,
                    costs_.calibration_decay);
            gpu_merge_time_model_.Observe(
                    feedback.gpu_affv, feedback.gpu_merge_ms,
                    costs_.calibration_decay, 1,
                    costs_.calibration_outlier_ratio,
                    costs_.calibration_max_change,
                    costs_.calibration_outlier_streak);
        } else {
            gpu_remote_time_model_.Observe(
                    feedback.gpu_affe, feedback.gpu_ms,
                    costs_.calibration_decay,
                    costs_.calibration_min_edges,
                    costs_.calibration_outlier_ratio,
                    costs_.calibration_max_change,
                    costs_.calibration_outlier_streak);
            if (gpu_probe_model_.calibrated()) {
                gpu_remote_rate_model_.Observe(
                        feedback.gpu_affe, feedback.gpu_ms,
                        gpu_probe_model_.Median(),
                        costs_.calibration_min_edges);
            }
        }
        if (!feedback.gpu_buffered) {
            if (feedback.gpu_affe >= costs_.calibration_min_edges &&
                feedback.gpu_ms > 0.0) {
                remote_idle_rounds_ = 0;
            } else {
                remote_idle_rounds_++;
            }
        }
    }

private:
    bool PickRoundBuffered(uint64_t cpu_edges, uint64_t gpu_edges) {
        if (!gpu_remote_time_model_.calibrated() ||
            !gpu_buffered_time_model_.calibrated()) {
            return PickBuffered(cpu_edges + gpu_edges,
                                static_cast<uint64_t>(
                                        gpu_edges * affv_per_edge_ + 0.5));
        }
        const bool saved = buffered_;
        buffered_ = false;
        const double remote = RoundCost(cpu_edges, gpu_edges);
        buffered_ = true;
        const double buffered = RoundCost(cpu_edges, gpu_edges);
        buffered_ = saved;
        return buffered < remote;
    }

    bool PickBuffered(uint64_t edges, uint64_t vertices) const {
        if (costs_.buffered_override >= 0) return costs_.buffered_override != 0;
        if (!gpu_remote_time_model_.calibrated()) return false;
        if (!gpu_buffered_time_model_.calibrated()) return true;
        const double remote_fallback =
                (costs_.gpu_scan + costs_.remote_atomic) * edges;
        const double hit_rate = BufferedHitRate(edges, vertices);
        const double buffered_fallback = costs_.buffer_setup +
                BufferedUnit(hit_rate) * edges;
        const double resident_targets = BufferedResidentTargets(edges, vertices);
        const double dirty_vertices = resident_targets * BufferedDirtyRate();
        const double merge_fallback = costs_.remote_merge * dirty_vertices;
        const double remote = RemoteExecCost(edges, remote_fallback);
        const double buffered = gpu_buffered_time_model_.Predict(
                BufferedModelEdges(edges, hit_rate), buffered_fallback) +
                gpu_merge_time_model_.Predict(
                        static_cast<uint64_t>(dirty_vertices + 0.5),
                        merge_fallback);
        return buffered < remote;
    }

    double CpuUnit() const {
        return costs_.cpu_edge + costs_.cpu_update * affv_per_edge_;
    }

    bool TimeModelsReady() const {
        const SplitTimeModel &gpu_model = buffered_
                ? gpu_buffered_time_model_ : gpu_remote_time_model_;
        return cpu_time_model_.calibrated() && gpu_model.calibrated();
    }

    double BufferedHitRate(double edges, double vertices = -1.0) const {
        if (resident_all_) return 1.0;
        if (resident_vertices_.empty()) return 0.0;
        (void)edges;
        (void)vertices;
        // Before the first sample, assume every edge falls back to Remote.
        // Distinct-target coverage is not an edge-hit probability.
        return buffered_hit_model_.Predict(0.0);
    }

    double BufferedDirtyRate() const {
        return buffered_dirty_model_.Predict(1.0);
    }

    double BufferedUnit(double hit_rate) const {
        return costs_.gpu_scan + hit_rate * costs_.local_atomic +
                (1.0 - hit_rate) * costs_.remote_atomic;
    }

    uint64_t BufferedModelEdges(double edges, double hit_rate) const {
        if (edges <= 0.0) return 0;
        const double local_unit = std::max(
                1e-12, costs_.gpu_scan + costs_.local_atomic);
        return static_cast<uint64_t>(
                edges * BufferedUnit(hit_rate) / local_unit + 0.5);
    }

    double BufferedResidentTargets(double edges,
                                   double vertices = -1.0) const {
        if (edges <= 0.0) return 0.0;
        const double estimated_vertices = vertices >= 0.0 ? vertices
                : edges * affv_per_edge_;
        return resident_all_ ? estimated_vertices
                : std::min<double>(estimated_vertices,
                                   resident_vertices_.size());
    }

    double CpuCost(double edges) const {
        const uint64_t rounded = static_cast<uint64_t>(std::max(0.0, edges));
        const double fallback = CpuUnit() * edges;
        return TimeModelsReady()
                ? cpu_time_model_.Predict(rounded, fallback) : fallback;
    }

    double GpuExecCost(double edges) const {
        const uint64_t rounded = static_cast<uint64_t>(std::max(0.0, edges));
        const double hit_rate = buffered_ ? BufferedHitRate(edges) : 0.0;
        const double fallback = buffered_
                ? (edges > 0.0 ? costs_.buffer_setup : 0.0) +
                        BufferedUnit(hit_rate) * edges
                : (costs_.gpu_scan + costs_.remote_atomic) * edges;
        if (!TimeModelsReady()) return fallback;
        return buffered_
                ? gpu_buffered_time_model_.Predict(
                        BufferedModelEdges(edges, hit_rate), fallback)
                : RemoteExecCost(rounded, fallback);
    }

    double RemoteExecCost(uint64_t edges, double fallback) const {
        if (edges == 0) return 0.0;
        const double fitted = gpu_remote_time_model_.Predict(edges, fallback);
        if (!gpu_probe_model_.calibrated()) return fitted;
        const double launch = gpu_probe_model_.Median();
        if (gpu_remote_rate_model_.calibrated()) {
            return launch + gpu_remote_rate_model_.Median() *
                    static_cast<double>(edges) / 1000000.0;
        }
        if (!gpu_remote_time_model_.ready) return std::max(launch, fitted);
        return launch + gpu_remote_time_model_.slope_ms_per_medge *
                static_cast<double>(edges) / 1000000.0;
    }

    double GpuMergeCost(double edges) const {
        if (!buffered_ || edges <= 0.0) return 0.0;
        const double vertices = BufferedResidentTargets(edges) *
                BufferedDirtyRate();
        if (!TimeModelsReady() || !gpu_merge_time_model_.calibrated()) {
            return costs_.remote_merge * vertices;
        }
        return gpu_merge_time_model_.Predict(
                static_cast<uint64_t>(std::max(0.0, vertices)),
                costs_.remote_merge * vertices);
    }

    double GpuCost(double edges) const {
        return GpuExecCost(edges) + GpuMergeCost(edges);
    }

    double RoundCost(double cpu_edges, double gpu_edges) const {
        return std::max(CpuCost(cpu_edges), GpuCost(gpu_edges));
    }

    static double CostRatio(double lhs, double rhs) {
        const double low = std::min(lhs, rhs);
        const double high = std::max(lhs, rhs);
        if (high <= 0.0) return 1.0;
        if (low <= 0.0) return std::numeric_limits<double>::infinity();
        return high / low;
    }

    size_t PlanWorkers(size_t vertices) const {
        if (vertices < costs_.parallel_min_vertices) return 1;
        return std::max<size_t>(
                1, std::min(vertices, costs_.plan_threads));
    }

    uint8_t BaseOwner(index_t vertex, double edges) {
        if (owner_epoch_[vertex] == epoch_) return base_owner_[vertex];
        const double put_cpu = RoundCost(base_cpu_edges_ + edges,
                                         base_gpu_edges_);
        const double put_gpu = RoundCost(base_cpu_edges_,
                                         base_gpu_edges_ + edges);
        const uint8_t owner = put_cpu <= put_gpu ? uint8_t(1) : uint8_t(2);
        owner_epoch_[vertex] = epoch_;
        base_owner_[vertex] = owner;
        if (owner == 1) base_cpu_edges_ += edges;
        else base_gpu_edges_ += edges;
        return owner;
    }

    static uint32_t DegreeBin(uint64_t degree) {
        uint32_t bin = 0;
        while (degree > 1 && bin < 32) {
            degree >>= 1;
            ++bin;
        }
        return bin;
    }

    template <typename THostGraph>
    void Tune(const THostGraph &graph, SplitStats &stats) {
        double cpu_edges = static_cast<double>(stats.cpu_affe);
        double gpu_edges = static_cast<double>(stats.gpu_affe);
        double cpu_cost = CpuCost(cpu_edges);
        double gpu_cost = GpuCost(gpu_edges);
        double round_cost = RoundCost(cpu_edges, gpu_edges);
        if (round_cost <= 0.0 || costs_.tune_fraction <= 0.0 ||
            CostRatio(cpu_cost, gpu_cost) <= costs_.tune_threshold) {
            stats.cpu_cost = cpu_cost;
            stats.gpu_cost = gpu_cost;
            stats.predicted_round_ms = round_cost;
            return;
        }

        const bool cpu_overloaded = cpu_cost > gpu_cost;
        auto &from_vertices = cpu_overloaded ? cpu_frontier_ : gpu_frontier_;
        auto &from_buffers = cpu_overloaded ? cpu_source_buffer_ : gpu_source_buffer_;
        auto &to_vertices = cpu_overloaded ? gpu_frontier_ : cpu_frontier_;
        auto &to_buffers = cpu_overloaded ? gpu_source_buffer_ : cpu_source_buffer_;
        const size_t max_moves = std::min(
                from_vertices.size(),
                std::max<size_t>(1, static_cast<size_t>(
                        std::ceil(from_vertices.size() * costs_.tune_fraction))));

        std::array<std::vector<size_t>, 33> bins;
        const size_t bin_workers = PlanWorkers(from_vertices.size());
        if (bin_workers == 1) {
            for (size_t i = 0; i < from_vertices.size(); ++i) {
                bins[DegreeBin(graph.sync_vertices_[from_vertices[i]].degree)]
                        .push_back(i);
            }
        } else {
            std::vector<std::array<std::vector<size_t>, 33> > local_bins(
                    bin_workers);
            std::vector<std::thread> workers;
            workers.reserve(bin_workers);
            for (size_t worker = 0; worker < bin_workers; ++worker) {
                const size_t begin = from_vertices.size() * worker / bin_workers;
                const size_t end = from_vertices.size() * (worker + 1) / bin_workers;
                workers.emplace_back([&, worker, begin, end]() {
                    for (size_t i = begin; i < end; ++i) {
                        local_bins[worker][DegreeBin(
                                graph.sync_vertices_[from_vertices[i]].degree)]
                                .push_back(i);
                    }
                });
            }
            for (auto &worker : workers) worker.join();
            for (size_t bin = 0; bin < bins.size(); ++bin) {
                size_t count = 0;
                for (const auto &local : local_bins) count += local[bin].size();
                bins[bin].reserve(count);
                for (auto &local : local_bins) {
                    bins[bin].insert(bins[bin].end(),
                                     local[bin].begin(), local[bin].end());
                }
            }
        }
        std::vector<uint8_t> moved(from_vertices.size(), 0);
        size_t move_count = 0;
        for (int bin = 32; bin >= 0 && move_count < max_moves; --bin) {
            for (size_t pos : bins[bin]) {
                const double edges = graph.sync_vertices_[from_vertices[pos]].degree;
                const double next_cpu_edges = cpu_edges + (cpu_overloaded ? -edges : edges);
                const double next_gpu_edges = gpu_edges + (cpu_overloaded ? edges : -edges);
                const double next_cpu_cost = CpuCost(next_cpu_edges);
                const double next_gpu_cost = GpuCost(next_gpu_edges);
                const double next_round_cost = RoundCost(
                        next_cpu_edges, next_gpu_edges);
                if (next_round_cost >= round_cost) continue;
                moved[pos] = 1;
                cpu_edges = next_cpu_edges;
                gpu_edges = next_gpu_edges;
                cpu_cost = next_cpu_cost;
                gpu_cost = next_gpu_cost;
                round_cost = next_round_cost;
                ++move_count;
                if (CostRatio(cpu_cost, gpu_cost) <=
                    costs_.tune_threshold) break;
                if (move_count == max_moves) break;
            }
        }

        if (move_count != 0) {
            std::vector<index_t> kept_vertices;
            std::vector<TBuffer> kept_buffers;
            kept_vertices.reserve(from_vertices.size() - move_count);
            kept_buffers.reserve(from_buffers.size() - move_count);
            for (size_t i = 0; i < from_vertices.size(); ++i) {
                if (moved[i]) {
                    to_vertices.push_back(from_vertices[i]);
                    to_buffers.push_back(from_buffers[i]);
                } else {
                    kept_vertices.push_back(from_vertices[i]);
                    kept_buffers.push_back(from_buffers[i]);
                }
            }
            from_vertices.swap(kept_vertices);
            from_buffers.swap(kept_buffers);
        }
        stats.tuned_vertices = static_cast<uint32_t>(move_count);
        stats.cpu_affe = static_cast<uint64_t>(cpu_edges);
        stats.gpu_affe = static_cast<uint64_t>(gpu_edges);
        stats.cpu_cost = cpu_cost;
        stats.gpu_cost = gpu_cost;
        stats.predicted_round_ms = round_cost;
    }

    template <typename THostGraph>
    void ProbeRemote(const THostGraph &graph, SplitStats &stats) {
        if (buffered_ || !costs_.calibration_enabled ||
            costs_.probe_interval == 0 || costs_.probe_fraction <= 0.0 ||
            remote_idle_rounds_ < costs_.probe_interval ||
            stats.affe < costs_.calibration_min_edges ||
            cpu_frontier_.empty() ||
            stats.gpu_affe >= costs_.calibration_min_edges) {
            return;
        }

        const uint64_t fraction_edges = static_cast<uint64_t>(
                std::ceil(stats.affe * std::min(1.0, costs_.probe_fraction)));
        const uint64_t target_edges = std::min<uint64_t>(
                stats.affe, std::max(costs_.calibration_min_edges,
                                     fraction_edges));
        std::vector<uint8_t> moved(cpu_frontier_.size(), 0);
        uint64_t gpu_edges = stats.gpu_affe;
        uint32_t move_count = 0;
        for (size_t pos = 0;
             pos < cpu_frontier_.size() && gpu_edges < target_edges; ++pos) {
            const uint64_t edges =
                    graph.sync_vertices_[cpu_frontier_[pos]].degree;
            if (edges == 0) continue;
            moved[pos] = 1;
            gpu_edges += edges;
            move_count++;
        }
        if (move_count == 0) return;

        std::vector<index_t> kept_vertices;
        std::vector<TBuffer> kept_buffers;
        kept_vertices.reserve(cpu_frontier_.size() - move_count);
        kept_buffers.reserve(cpu_source_buffer_.size() - move_count);
        for (size_t pos = 0; pos < cpu_frontier_.size(); ++pos) {
            if (moved[pos]) {
                gpu_frontier_.push_back(cpu_frontier_[pos]);
                gpu_source_buffer_.push_back(cpu_source_buffer_[pos]);
            } else {
                kept_vertices.push_back(cpu_frontier_[pos]);
                kept_buffers.push_back(cpu_source_buffer_[pos]);
            }
        }
        cpu_frontier_.swap(kept_vertices);
        cpu_source_buffer_.swap(kept_buffers);
        stats.probe_vertices = move_count;
        stats.probe_affe = gpu_edges - stats.gpu_affe;
        stats.gpu_affe = gpu_edges;
        stats.cpu_affe -= stats.probe_affe;
        stats.cpu_cost = CpuCost(stats.cpu_affe);
        stats.gpu_cost = GpuCost(stats.gpu_affe);
        stats.predicted_round_ms = RoundCost(
                stats.cpu_affe, stats.gpu_affe);
    }

    void ModelStats(SplitStats &stats) const {
        const SplitTimeModel &gpu_model = buffered_
                ? gpu_buffered_time_model_ : gpu_remote_time_model_;
        stats.cpu_model_outliers = cpu_time_model_.rejected_samples;
        stats.gpu_model_outliers = gpu_model.rejected_samples;
        stats.gpu_idle_rounds = remote_idle_rounds_;
        stats.gpu_probe_samples = gpu_probe_model_.total_samples;
        stats.gpu_launch_ms = gpu_probe_model_.Median();
        stats.gpu_rate_samples = gpu_remote_rate_model_.total_samples;
        stats.gpu_rate_ms_per_medge = gpu_remote_rate_model_.Median();
        stats.gpu_model_samples = gpu_model.accepted_samples;
        if (buffered_) {
            stats.buffered_hit_rate = BufferedHitRate(stats.gpu_affe);
            stats.buffered_local_affe = static_cast<uint64_t>(
                    stats.gpu_affe * stats.buffered_hit_rate + 0.5);
            stats.buffered_remote_affe = stats.gpu_affe -
                    stats.buffered_local_affe;
            stats.buffered_hit_samples =
                    buffered_hit_model_.observed_events;
            stats.buffered_dirty_rate = BufferedDirtyRate();
        }
    }

    template <typename THostGraph>
    void SplitList(const THostGraph &graph,
                   const TBuffer *buffer,
                   index_t nnodes,
                   const std::vector<index_t> &sources,
                   bool active_only,
                   const TValue *value,
                   bool tune,
                   SplitStats &stats) {
        struct LocalSplit {
            std::vector<index_t> cpu;
            std::vector<TBuffer> cpu_buffer;
            std::vector<index_t> gpu;
            std::vector<TBuffer> gpu_buffer;
            std::vector<index_t> unknown;
            std::vector<TBuffer> unknown_buffer;
            uint64_t affe = 0;
            uint64_t cpu_affe = 0;
            uint64_t gpu_affe = 0;
            uint32_t input = 0;
        };

        const size_t worker_count = PlanWorkers(sources.size());
        std::vector<LocalSplit> local(worker_count);
        auto scan = [&](size_t worker, size_t begin, size_t end) {
                LocalSplit &out = local[worker];
                for (size_t pos = begin; pos < end; ++pos) {
                    const index_t src = sources[pos];
                    if (src >= nnodes || buffer[src] == UINT32_MAX) continue;
                    if (active_only &&
                        !(buffer[src] < static_cast<TBuffer>(value[src]))) {
                        continue;
                    }
                    const TBuffer source_buffer = buffer[src];
                    const uint64_t edges = graph.sync_vertices_[src].degree;
                    if (active_only) {
                        out.affe += edges;
                        out.input++;
                    }
                    if (owner_epoch_[src] != epoch_) {
                        out.unknown.push_back(src);
                        out.unknown_buffer.push_back(source_buffer);
                    } else if (base_owner_[src] == 1) {
                        out.cpu.push_back(src);
                        out.cpu_buffer.push_back(source_buffer);
                        out.cpu_affe += edges;
                    } else {
                        out.gpu.push_back(src);
                        out.gpu_buffer.push_back(source_buffer);
                        out.gpu_affe += edges;
                    }
                }
        };
        if (worker_count == 1) {
            scan(0, 0, sources.size());
        } else {
            std::vector<std::thread> workers;
            workers.reserve(worker_count);
            for (size_t worker = 0; worker < worker_count; ++worker) {
                const size_t begin = sources.size() * worker / worker_count;
                const size_t end = sources.size() * (worker + 1) / worker_count;
                workers.emplace_back(scan, worker, begin, end);
            }
            for (auto &worker : workers) worker.join();
        }

        // New propagation sources receive a stable batch owner once. This is
        // kept serial so base_cpu_edges_/base_gpu_edges_ remain deterministic.
        for (auto &out : local) {
            for (size_t pos = 0; pos < out.unknown.size(); ++pos) {
                const index_t src = out.unknown[pos];
                const uint64_t edges = graph.sync_vertices_[src].degree;
                if (BaseOwner(src, static_cast<double>(edges)) == 1) {
                    out.cpu.push_back(src);
                    out.cpu_buffer.push_back(out.unknown_buffer[pos]);
                    out.cpu_affe += edges;
                } else {
                    out.gpu.push_back(src);
                    out.gpu_buffer.push_back(out.unknown_buffer[pos]);
                    out.gpu_affe += edges;
                }
            }
        }

        size_t cpu_count = 0;
        size_t gpu_count = 0;
        for (const auto &out : local) {
            cpu_count += out.cpu.size();
            gpu_count += out.gpu.size();
            stats.affe += out.affe;
            stats.input_vertices += out.input;
            stats.cpu_affe += out.cpu_affe;
            stats.gpu_affe += out.gpu_affe;
        }
        cpu_frontier_.reserve(cpu_count);
        cpu_source_buffer_.reserve(cpu_count);
        gpu_frontier_.reserve(gpu_count);
        gpu_source_buffer_.reserve(gpu_count);
        for (auto &out : local) {
            cpu_frontier_.insert(cpu_frontier_.end(),
                                 out.cpu.begin(), out.cpu.end());
            cpu_source_buffer_.insert(cpu_source_buffer_.end(),
                                      out.cpu_buffer.begin(),
                                      out.cpu_buffer.end());
            gpu_frontier_.insert(gpu_frontier_.end(),
                                 out.gpu.begin(), out.gpu.end());
            gpu_source_buffer_.insert(gpu_source_buffer_.end(),
                                      out.gpu_buffer.begin(),
                                      out.gpu_buffer.end());
        }
        if (tune) Tune(graph, stats);
        else {
            stats.cpu_cost = CpuCost(stats.cpu_affe);
            stats.gpu_cost = GpuCost(stats.gpu_affe);
            stats.predicted_round_ms = RoundCost(
                    stats.cpu_affe, stats.gpu_affe);
        }
        stats.cpu_seed_count = static_cast<uint32_t>(cpu_frontier_.size());
        stats.gpu_seed_count = static_cast<uint32_t>(gpu_frontier_.size());
        if (active_only) {
            stats.affv = static_cast<uint64_t>(
                    stats.affe * affv_per_edge_ + 0.5);
        }
        stats.cpu_affv = static_cast<uint64_t>(
                stats.cpu_affe * affv_per_edge_ + 0.5);
        stats.gpu_affv_estimate = static_cast<uint64_t>(
                stats.gpu_affe * affv_per_edge_ + 0.5);
        stats.model_calibrated = TimeModelsReady();
        ModelStats(stats);
    }

    void EnsureGpu(index_t nnodes, size_t frontier_size) {
        if (gpu_node_capacity_ < nnodes) {
            ReleaseGpu();
            gpu_node_capacity_ = nnodes;
            GROUTE_CUDA_CHECK(cudaMalloc(&d_dirty_count_, sizeof(uint32_t)));
            GROUTE_CUDA_CHECK(cudaMalloc(&d_buffer_samples_,
                                         sizeof(uint64_t) * 2));
            if (!resident_all_) {
                GROUTE_CUDA_CHECK(cudaMalloc(&d_resident_slots_,
                                         sizeof(uint32_t) * nnodes));
                GROUTE_CUDA_CHECK(cudaMemset(d_resident_slots_, 0xff,
                                         sizeof(uint32_t) * nnodes));
            }
        }
        const size_t slot_count = std::max<size_t>(
                1, resident_all_ ? static_cast<size_t>(nnodes)
                                 : resident_vertices_.size());
        if (gpu_slot_capacity_ < slot_count) {
            if (d_gpu_candidates_) cudaFree(d_gpu_candidates_);
            if (d_dirty_flags_) cudaFree(d_dirty_flags_);
            if (d_dirty_vertices_) cudaFree(d_dirty_vertices_);
            GROUTE_CUDA_CHECK(cudaMalloc(&d_gpu_candidates_,
                                         sizeof(uint64_t) * slot_count));
            GROUTE_CUDA_CHECK(cudaMalloc(&d_dirty_flags_,
                                         sizeof(uint32_t) * slot_count));
            GROUTE_CUDA_CHECK(cudaMalloc(&d_dirty_vertices_,
                                         sizeof(index_t) * slot_count));
            GROUTE_CUDA_CHECK(cudaMemset(d_gpu_candidates_, 0xff,
                                         sizeof(uint64_t) * slot_count));
            GROUTE_CUDA_CHECK(cudaMemset(d_dirty_flags_, 0,
                                         sizeof(uint32_t) * slot_count));
            gpu_slot_capacity_ = slot_count;
        }
        if (gpu_frontier_capacity_ < frontier_size) {
            if (d_gpu_frontier_) cudaFree(d_gpu_frontier_);
            if (d_gpu_source_buffer_) cudaFree(d_gpu_source_buffer_);
            gpu_frontier_capacity_ = frontier_size;
            GROUTE_CUDA_CHECK(cudaMalloc(&d_gpu_frontier_, sizeof(index_t) * frontier_size));
            GROUTE_CUDA_CHECK(cudaMalloc(&d_gpu_source_buffer_, sizeof(TBuffer) * frontier_size));
        }
    }

    void LoadResident() {
        if (resident_all_ || resident_loaded_epoch_ == epoch_) return;
        const size_t count = resident_vertices_.size();
        if (loaded_resident_count_ != 0) {
            const uint32_t blocks = std::min<uint32_t>(
                    65535, (static_cast<uint32_t>(loaded_resident_count_) +
                            255) / 256);
            cpu_gpu_split_detail::ClearResident<<<blocks, 256>>>(
                    d_resident_vertices_,
                    static_cast<uint32_t>(loaded_resident_count_),
                    d_resident_slots_);
            GROUTE_CUDA_CHECK(cudaDeviceSynchronize());
            loaded_resident_count_ = 0;
        }
        if (gpu_resident_capacity_ < count) {
            if (d_resident_vertices_) cudaFree(d_resident_vertices_);
            d_resident_vertices_ = nullptr;
            gpu_resident_capacity_ = count;
            if (count != 0) {
                GROUTE_CUDA_CHECK(cudaMalloc(&d_resident_vertices_,
                                             sizeof(index_t) * count));
            }
        }
        if (count != 0) {
            GROUTE_CUDA_CHECK(cudaMemcpy(d_resident_vertices_,
                                         resident_vertices_.data(),
                                         sizeof(index_t) * count,
                                         cudaMemcpyHostToDevice));
            const uint32_t blocks = std::min<uint32_t>(
                    65535, (static_cast<uint32_t>(count) + 255) / 256);
            cpu_gpu_split_detail::MarkResident<<<blocks, 256>>>(
                    d_resident_vertices_, static_cast<uint32_t>(count),
                    d_resident_slots_);
            GROUTE_CUDA_CHECK(cudaDeviceSynchronize());
        }
        loaded_resident_count_ = count;
        resident_loaded_epoch_ = epoch_;
    }

    void ReleaseGpu() {
        if (d_gpu_candidates_) cudaFree(d_gpu_candidates_);
        if (d_dirty_flags_) cudaFree(d_dirty_flags_);
        if (d_dirty_vertices_) cudaFree(d_dirty_vertices_);
        if (d_dirty_count_) cudaFree(d_dirty_count_);
        if (d_buffer_samples_) cudaFree(d_buffer_samples_);
        if (d_resident_slots_) cudaFree(d_resident_slots_);
        if (d_resident_vertices_) cudaFree(d_resident_vertices_);
        if (d_gpu_frontier_) cudaFree(d_gpu_frontier_);
        if (d_gpu_source_buffer_) cudaFree(d_gpu_source_buffer_);
        d_gpu_candidates_ = nullptr; d_dirty_flags_ = nullptr;
        d_dirty_vertices_ = nullptr; d_dirty_count_ = nullptr;
        d_buffer_samples_ = nullptr;
        d_resident_slots_ = nullptr; d_resident_vertices_ = nullptr;
        d_gpu_frontier_ = nullptr; d_gpu_source_buffer_ = nullptr;
        gpu_node_capacity_ = 0; gpu_frontier_capacity_ = 0;
        gpu_slot_capacity_ = 0; gpu_resident_capacity_ = 0;
        loaded_resident_count_ = 0; resident_loaded_epoch_ = 0;
        last_buffered_local_samples_ = 0;
        last_buffered_remote_samples_ = 0;
    }

    std::vector<index_t> cpu_frontier_;
    std::vector<TBuffer> cpu_source_buffer_;
    std::vector<index_t> gpu_frontier_;
    std::vector<TBuffer> gpu_source_buffer_;
    std::vector<uint64_t> candidates_;
    std::vector<uint32_t> cpu_dirty_flags_;
    std::vector<index_t> cpu_dirty_vertices_;
    SplitCosts costs_;
    SplitTimeModel cpu_time_model_;
    SplitTimeModel gpu_remote_time_model_;
    SplitTimeModel gpu_buffered_time_model_;
    SplitTimeModel gpu_merge_time_model_;
    SplitRatioModel buffered_hit_model_;
    SplitRatioModel buffered_dirty_model_;
    SplitProbeModel gpu_probe_model_;
    SplitRateModel gpu_remote_rate_model_;
    std::vector<std::pair<index_t, index_t> > batch_edges_;
    std::vector<index_t> batch_sources_;
    std::vector<index_t> batch_targets_;
    std::vector<index_t> batch_target_samples_;
    std::vector<index_t> resident_vertices_;
    std::vector<uint32_t> source_epoch_;
    std::vector<uint32_t> target_epoch_;
    std::vector<uint32_t> owner_epoch_;
    std::vector<uint8_t> base_owner_;
    uint32_t epoch_ = 0;
    double affv_per_edge_ = 0.0;
    bool buffered_ = false;
    bool resident_all_ = true;
    bool collecting_ = false;
    uint32_t resident_loaded_epoch_ = 0;
    double base_cpu_edges_ = 0.0;
    double base_gpu_edges_ = 0.0;
    uint32_t remote_idle_rounds_ = 0;
    uint64_t buffer_sample_mask_ = (uint64_t(1) << 10) - 1;
    uint64_t last_buffered_local_samples_ = 0;
    uint64_t last_buffered_remote_samples_ = 0;
    uint64_t *d_gpu_candidates_ = nullptr;
    uint32_t *d_dirty_flags_ = nullptr;
    index_t *d_dirty_vertices_ = nullptr;
    uint32_t *d_dirty_count_ = nullptr;
    unsigned long long *d_buffer_samples_ = nullptr;
    uint32_t *d_resident_slots_ = nullptr;
    index_t *d_resident_vertices_ = nullptr;
    index_t *d_gpu_frontier_ = nullptr;
    TBuffer *d_gpu_source_buffer_ = nullptr;
    size_t gpu_node_capacity_ = 0;
    size_t gpu_slot_capacity_ = 0;
    size_t gpu_frontier_capacity_ = 0;
    size_t gpu_resident_capacity_ = 0;
    size_t loaded_resident_count_ = 0;
};

} // namespace engine
} // namespace sepgraph

#endif
