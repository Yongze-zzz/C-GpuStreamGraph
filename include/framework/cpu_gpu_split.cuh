#ifndef SEPGRAPH_CPU_GPU_SPLIT_CUH
#define SEPGRAPH_CPU_GPU_SPLIT_CUH

#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>

#include <groute/graphs/common.h>
#include <utils/stopwatch.h>

namespace sepgraph {
namespace engine {

struct SplitFrontierStats {
    double build_time_ms = 0.0;
    uint32_t input_vertices = 0;
    uint32_t cpu_seed_count = 0;
    uint32_t gpu_seed_count = 0;
};

// CPU-owned state for degree-based CPU/GPU execution splitting. GPU-specific
// worklist upload and policy execution remain the Engine's responsibility.
template <typename TValue, typename TBuffer>
class CpuGpuSplit {
public:
    const std::vector<index_t> &gpu_frontier() const { return gpu_frontier_; }
    std::vector<index_t> &cpu_frontier() { return cpu_frontier_; }
    std::vector<TBuffer> &cpu_source_buffer() { return cpu_source_buffer_; }
    std::vector<index_t> &gpu_frontier() { return gpu_frontier_; }
    std::vector<uint64_t> &candidates() { return candidates_; }

    void ClearFrontiers() {
        cpu_frontier_.clear();
        cpu_source_buffer_.clear();
        gpu_frontier_.clear();
    }

    template <typename THostGraph>
    SplitFrontierStats BuildAll(const THostGraph &graph,
                                const TValue *value,
                                const TBuffer *buffer,
                                index_t nnodes,
                                uint32_t degree_threshold,
                                size_t requested_threads) {
        ClearFrontiers();
        Stopwatch stopwatch(true);
        SplitFrontierStats result;
        if (nnodes == 0) {
            stopwatch.stop();
            result.build_time_ms = stopwatch.ms();
            return result;
        }

        const size_t worker_count = std::max<size_t>(
                1, std::min<size_t>(nnodes, requested_threads));
        struct Counts { uint64_t cpu = 0; uint64_t gpu = 0; };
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
                    } else {
                        counts[worker].gpu++;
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
        result.cpu_seed_count = static_cast<uint32_t>(cpu_total);
        result.gpu_seed_count = static_cast<uint32_t>(gpu_total);
        return result;
    }

    template <typename THostGraph>
    SplitFrontierStats BuildActive(const THostGraph &graph,
                                   const TValue *value,
                                   const TBuffer *buffer,
                                   index_t nnodes,
                                   uint32_t degree_threshold,
                                   const std::vector<index_t> &active) {
        ClearFrontiers();
        Stopwatch stopwatch(true);
        SplitFrontierStats result;
        for (index_t node : active) {
            if (node >= nnodes || buffer[node] == UINT32_MAX ||
                !(buffer[node] < static_cast<TBuffer>(value[node]))) {
                continue;
            }
            result.input_vertices++;
            if (graph.sync_vertices_[node].degree <= degree_threshold) {
                cpu_frontier_.push_back(node);
                cpu_source_buffer_.push_back(buffer[node]);
                result.cpu_seed_count++;
            } else {
                gpu_frontier_.push_back(node);
                result.gpu_seed_count++;
            }
        }
        stopwatch.stop();
        result.build_time_ms = stopwatch.ms();
        return result;
    }

    void ResetCandidates(index_t nnodes) {
        candidates_.assign(std::max<index_t>(1, nnodes), UINT64_MAX);
    }

    template <typename THostGraph>
    double Relax(const THostGraph &graph,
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
        workers.reserve(worker_count);
        Stopwatch stopwatch(true);
        for (size_t worker = 0; worker < worker_count; worker++) {
            const size_t begin = frontier_size * worker / worker_count;
            const size_t end = frontier_size * (worker + 1) / worker_count;
            workers.emplace_back([&, begin, end]() {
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
                        while (packed < observed &&
                               !__atomic_compare_exchange_n(slot, &observed, packed,
                                                            true, __ATOMIC_RELAXED,
                                                            __ATOMIC_RELAXED)) {}
                    }
                }
            });
        }
        for (auto &worker : workers) worker.join();
        stopwatch.stop();
        return stopwatch.ms();
    }

    double Merge(TValue *parent, TBuffer *buffer, index_t nnodes) {
        Stopwatch stopwatch(true);
        for (index_t dst = 0; dst < nnodes; dst++) {
            uint64_t packed = candidates_[dst];
            if (packed == UINT64_MAX) continue;
            TBuffer candidate = static_cast<TBuffer>(packed >> 32);
            TValue src = static_cast<TValue>(packed & 0xffffffffu);
            if (candidate < buffer[dst]) {
                buffer[dst] = candidate;
                parent[dst] = src;
            }
        }
        stopwatch.stop();
        return stopwatch.ms();
    }

private:
    std::vector<index_t> cpu_frontier_;
    std::vector<TBuffer> cpu_source_buffer_;
    std::vector<index_t> gpu_frontier_;
    std::vector<uint64_t> candidates_;
};

} // namespace engine
} // namespace sepgraph

#endif
