#ifndef SEPGRAPH_CPU_GPU_SPLIT_CUH
#define SEPGRAPH_CPU_GPU_SPLIT_CUH

#include <algorithm>
#include <cstdint>
#include <thread>
#include <unordered_map>
#include <vector>

#include <groute/graphs/common.h>
#include <utils/cuda_utils.h>
#include <utils/stopwatch.h>

namespace sepgraph {
namespace engine {

struct SplitFrontierStats {
    double build_time_ms = 0.0;
    uint32_t input_vertices = 0;
    uint32_t cpu_seed_count = 0;
    uint32_t gpu_seed_count = 0;
    uint64_t affe = 0;
    uint64_t affv = 0;
    uint64_t gpu_affe = 0;
    uint64_t gpu_affv_estimate = 0;
    bool gpu_buffered = false;
};

struct SplitCostModel {
    double cpu_edge = 1.0;
    double cpu_update = 0.0;
    double gpu_scan = 0.2;
    double remote_atomic = 1.0;
    double local_atomic = 0.05;
    double remote_merge = 1.0;
    double buffer_setup = 0.0;
    // -1: cost model chooses, 0: remote, 1: buffered.
    int buffered_override = -1;
};

namespace cpu_gpu_split_detail {

template <typename TGraph>
__global__ void RelaxBuffered(TGraph graph,
                              const index_t *frontier,
                              const uint32_t *source_buffer,
                              uint32_t frontier_size,
                              index_t nnodes,
                              uint64_t *candidates,
                              uint32_t *dirty_flags,
                              index_t *dirty_vertices,
                              uint32_t *dirty_count) {
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
         pos < frontier_size; pos += blockDim.x * gridDim.x) {
        const index_t src = frontier[pos];
        const uint32_t distance = source_buffer[pos];
        if (src >= nnodes || distance == UINT32_MAX) continue;
        for (uint64_t edge = graph.begin_edge(src), end = graph.end_edge(src);
             edge < end; ++edge) {
            const index_t dst = graph.edges_[edge];
            if (dst == UINT32_MAX || dst >= nnodes) continue;
            const uint32_t weight = (src + dst) % 128 + 1;
            const uint32_t candidate = distance + weight;
            const uint64_t packed = (static_cast<uint64_t>(candidate) << 32) | src;
            const uint64_t old = atomicMin(
                    reinterpret_cast<unsigned long long *>(&candidates[dst]),
                    static_cast<unsigned long long>(packed));
            if (packed < old && atomicCAS(&dirty_flags[dst], 0u, 1u) == 0u) {
                dirty_vertices[atomicAdd(dirty_count, 1u)] = dst;
            }
        }
    }
}

template <typename TValue, typename TBuffer>
__global__ void MergeBuffered(const index_t *dirty_vertices,
                              const uint32_t *dirty_count,
                              uint64_t *candidates,
                              uint32_t *dirty_flags,
                              TValue *parent,
                              TBuffer *buffer) {
    const uint32_t count = *dirty_count;
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x;
         pos < count; pos += blockDim.x * gridDim.x) {
        const index_t dst = dirty_vertices[pos];
        const uint64_t packed = candidates[dst];
        const TBuffer candidate = static_cast<TBuffer>(packed >> 32);
        if (candidate < buffer[dst]) {
            buffer[dst] = candidate;
            parent[dst] = static_cast<TValue>(packed & 0xffffffffu);
        }
        candidates[dst] = UINT64_MAX;
        dirty_flags[dst] = 0;
    }
}

} // namespace cpu_gpu_split_detail

// CPU-owned state for degree-based CPU/GPU execution splitting. GPU-specific
// worklist upload and policy execution remain the Engine's responsibility.
template <typename TValue, typename TBuffer>
class CpuGpuSplit {
public:
    CpuGpuSplit() = default;
    ~CpuGpuSplit() { ReleaseGpuBuffers(); }
    CpuGpuSplit(const CpuGpuSplit &) = delete;
    CpuGpuSplit &operator=(const CpuGpuSplit &) = delete;
    const std::vector<index_t> &gpu_frontier() const { return gpu_frontier_; }
    std::vector<index_t> &cpu_frontier() { return cpu_frontier_; }
    std::vector<TBuffer> &cpu_source_buffer() { return cpu_source_buffer_; }
    std::vector<index_t> &gpu_frontier() { return gpu_frontier_; }
    std::vector<uint64_t> &candidates() { return candidates_; }
    const std::vector<TBuffer> &gpu_source_buffer() const { return gpu_source_buffer_; }

    void ClearFrontiers() {
        cpu_frontier_.clear();
        cpu_source_buffer_.clear();
        gpu_frontier_.clear();
        gpu_source_buffer_.clear();
    }

    template <typename THostGraph>
    SplitFrontierStats BuildActiveCostAware(const THostGraph &graph,
                                            const TValue *value,
                                            const TBuffer *buffer,
                                            index_t nnodes,
                                            const std::vector<index_t> &active,
                                            const SplitCostModel &cost) {
        ClearFrontiers();
        Stopwatch stopwatch(true);
        SplitFrontierStats result;
        std::vector<index_t> seeds;
        std::unordered_map<index_t, uint32_t> frequency;
        for (index_t src : active) {
            if (src >= nnodes || buffer[src] == UINT32_MAX ||
                !(buffer[src] < static_cast<TBuffer>(value[src]))) continue;
            seeds.push_back(src);
            result.input_vertices++;
            const uint64_t begin = graph.sync_vertices_[src].index;
            const uint64_t end = begin + graph.sync_vertices_[src].degree;
            result.affe += end - begin;
            for (uint64_t edge = begin; edge < end; ++edge) {
                index_t dst = graph.edges_[edge];
                if (dst != UINT32_MAX && dst < nnodes) ++frequency[dst];
            }
        }
        result.affv = frequency.size();
        double gpu_e = 0.0, gpu_v = 0.0;
        for (index_t src : seeds) {
            const uint64_t begin = graph.sync_vertices_[src].index;
            const uint64_t end = begin + graph.sync_vertices_[src].degree;
            double e = 0.0, v = 0.0;
            for (uint64_t edge = begin; edge < end; ++edge) {
                index_t dst = graph.edges_[edge];
                auto it = frequency.find(dst);
                if (dst == UINT32_MAX || dst >= nnodes || it == frequency.end()) continue;
                e += 1.0;
                v += 1.0 / static_cast<double>(it->second);
            }
            const double cpu_cost = cost.cpu_edge * e + cost.cpu_update * v;
            const double remote_cost = (cost.gpu_scan + cost.remote_atomic) * e;
            const double buffered_cost =
                    (cost.gpu_scan + cost.local_atomic) * e + cost.remote_merge * v;
            const double selected_gpu_cost = cost.buffered_override == 0
                    ? remote_cost
                    : cost.buffered_override == 1
                        ? buffered_cost
                        : std::min(remote_cost, buffered_cost);
            if (selected_gpu_cost < cpu_cost) {
                gpu_frontier_.push_back(src);
                gpu_source_buffer_.push_back(buffer[src]);
                gpu_e += e;
                gpu_v += v;
            } else {
                cpu_frontier_.push_back(src);
                cpu_source_buffer_.push_back(buffer[src]);
            }
        }
        result.cpu_seed_count = static_cast<uint32_t>(cpu_frontier_.size());
        result.gpu_seed_count = static_cast<uint32_t>(gpu_frontier_.size());
        const double remote = (cost.gpu_scan + cost.remote_atomic) * gpu_e;
        const double buffered = cost.buffer_setup +
                (cost.gpu_scan + cost.local_atomic) * gpu_e + cost.remote_merge * gpu_v;
        result.gpu_buffered = cost.buffered_override >= 0
                ? cost.buffered_override != 0 : buffered < remote;
        result.gpu_affe = static_cast<uint64_t>(gpu_e);
        result.gpu_affv_estimate = static_cast<uint64_t>(gpu_v + 0.5);
        stopwatch.stop();
        result.build_time_ms = stopwatch.ms();
        return result;
    }

    template <typename THostGraph>
    SplitFrontierStats BuildAllCostAware(const THostGraph &graph,
                                         const TValue *value,
                                         const TBuffer *buffer,
                                         index_t nnodes,
                                         const SplitCostModel &cost) {
        std::vector<index_t> active;
        for (index_t node = 0; node < nnodes; ++node) {
            if (buffer[node] != UINT32_MAX) active.push_back(node);
        }
        return BuildActiveCostAware(graph, value, buffer, nnodes,
                                    active, cost);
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

    void ConsumeGpuSources(TValue *value) {
        for (size_t i = 0; i < gpu_frontier_.size(); ++i) {
            value[gpu_frontier_[i]] = static_cast<TValue>(gpu_source_buffer_[i]);
        }
    }

    template <typename TDeviceGraph>
    double ExecuteGpuBuffered(TDeviceGraph graph, index_t nnodes) {
        EnsureGpuBuffers(nnodes, gpu_frontier_.size());
        if (gpu_frontier_.empty()) return 0.0;
        Stopwatch stopwatch(true);
        GROUTE_CUDA_CHECK(cudaMemcpy(d_gpu_frontier_, gpu_frontier_.data(),
                sizeof(index_t) * gpu_frontier_.size(), cudaMemcpyHostToDevice));
        GROUTE_CUDA_CHECK(cudaMemcpy(d_gpu_source_buffer_, gpu_source_buffer_.data(),
                sizeof(TBuffer) * gpu_source_buffer_.size(), cudaMemcpyHostToDevice));
        GROUTE_CUDA_CHECK(cudaMemset(d_dirty_count_, 0, sizeof(uint32_t)));
        const uint32_t blocks = std::min<uint32_t>(
                65535, (static_cast<uint32_t>(gpu_frontier_.size()) + 255) / 256);
        cpu_gpu_split_detail::RelaxBuffered<<<blocks, 256>>>(
                graph, d_gpu_frontier_,
                reinterpret_cast<const uint32_t *>(d_gpu_source_buffer_),
                static_cast<uint32_t>(gpu_frontier_.size()), nnodes,
                d_gpu_candidates_, d_dirty_flags_, d_dirty_vertices_, d_dirty_count_);
        GROUTE_CUDA_CHECK(cudaDeviceSynchronize());
        stopwatch.stop();
        return stopwatch.ms();
    }

    double MergeGpuBuffered(TValue *parent, TBuffer *buffer, uint32_t *dirty_count) {
        Stopwatch stopwatch(true);
        uint32_t count = 0;
        GROUTE_CUDA_CHECK(cudaMemcpy(&count, d_dirty_count_, sizeof(count),
                                    cudaMemcpyDeviceToHost));
        if (dirty_count) *dirty_count = count;
        if (count != 0) {
            const uint32_t blocks = std::min<uint32_t>(65535, (count + 255) / 256);
            cpu_gpu_split_detail::MergeBuffered<<<blocks, 256>>>(
                    d_dirty_vertices_, d_dirty_count_, d_gpu_candidates_,
                    d_dirty_flags_, parent, buffer);
            GROUTE_CUDA_CHECK(cudaDeviceSynchronize());
        }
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
    void EnsureGpuBuffers(index_t nnodes, size_t frontier_size) {
        if (gpu_node_capacity_ < nnodes) {
            ReleaseGpuBuffers();
            gpu_node_capacity_ = nnodes;
            GROUTE_CUDA_CHECK(cudaMalloc(&d_gpu_candidates_, sizeof(uint64_t) * nnodes));
            GROUTE_CUDA_CHECK(cudaMalloc(&d_dirty_flags_, sizeof(uint32_t) * nnodes));
            GROUTE_CUDA_CHECK(cudaMalloc(&d_dirty_vertices_, sizeof(index_t) * nnodes));
            GROUTE_CUDA_CHECK(cudaMalloc(&d_dirty_count_, sizeof(uint32_t)));
            GROUTE_CUDA_CHECK(cudaMemset(d_gpu_candidates_, 0xff, sizeof(uint64_t) * nnodes));
            GROUTE_CUDA_CHECK(cudaMemset(d_dirty_flags_, 0, sizeof(uint32_t) * nnodes));
        }
        if (gpu_frontier_capacity_ < frontier_size) {
            if (d_gpu_frontier_) cudaFree(d_gpu_frontier_);
            if (d_gpu_source_buffer_) cudaFree(d_gpu_source_buffer_);
            gpu_frontier_capacity_ = frontier_size;
            GROUTE_CUDA_CHECK(cudaMalloc(&d_gpu_frontier_, sizeof(index_t) * frontier_size));
            GROUTE_CUDA_CHECK(cudaMalloc(&d_gpu_source_buffer_, sizeof(TBuffer) * frontier_size));
        }
    }

    void ReleaseGpuBuffers() {
        if (d_gpu_candidates_) cudaFree(d_gpu_candidates_);
        if (d_dirty_flags_) cudaFree(d_dirty_flags_);
        if (d_dirty_vertices_) cudaFree(d_dirty_vertices_);
        if (d_dirty_count_) cudaFree(d_dirty_count_);
        if (d_gpu_frontier_) cudaFree(d_gpu_frontier_);
        if (d_gpu_source_buffer_) cudaFree(d_gpu_source_buffer_);
        d_gpu_candidates_ = nullptr; d_dirty_flags_ = nullptr;
        d_dirty_vertices_ = nullptr; d_dirty_count_ = nullptr;
        d_gpu_frontier_ = nullptr; d_gpu_source_buffer_ = nullptr;
        gpu_node_capacity_ = 0; gpu_frontier_capacity_ = 0;
    }

    std::vector<index_t> cpu_frontier_;
    std::vector<TBuffer> cpu_source_buffer_;
    std::vector<index_t> gpu_frontier_;
    std::vector<TBuffer> gpu_source_buffer_;
    std::vector<uint64_t> candidates_;
    uint64_t *d_gpu_candidates_ = nullptr;
    uint32_t *d_dirty_flags_ = nullptr;
    index_t *d_dirty_vertices_ = nullptr;
    uint32_t *d_dirty_count_ = nullptr;
    index_t *d_gpu_frontier_ = nullptr;
    TBuffer *d_gpu_source_buffer_ = nullptr;
    size_t gpu_node_capacity_ = 0;
    size_t gpu_frontier_capacity_ = 0;
};

} // namespace engine
} // namespace sepgraph

#endif
