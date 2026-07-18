#ifndef SEPGRAPH_CPU_GPU_SPLIT_CUH
#define SEPGRAPH_CPU_GPU_SPLIT_CUH

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

#include <groute/graphs/common.h>
#include <utils/cuda_utils.h>
#include <utils/stopwatch.h>

namespace sepgraph {
namespace engine {

struct SplitStats {
    double build_time_ms = 0.0;
    uint32_t input_vertices = 0;
    uint32_t cpu_seed_count = 0;
    uint32_t gpu_seed_count = 0;
    uint64_t affe = 0;
    uint64_t affv = 0;
    uint64_t gpu_affe = 0;
    uint64_t gpu_affv_estimate = 0;
    uint64_t cpu_affe = 0;
    uint32_t tuned_vertices = 0;
    double cpu_cost = 0.0;
    double gpu_cost = 0.0;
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
    double tune_fraction = 0.10;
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
        batch_edges_.clear();
        batch_sources_.clear();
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
            if (source_epoch_[src] != epoch_) {
                source_epoch_[src] = epoch_;
                batch_sources_.push_back(src);
                stats.affe += graph.sync_vertices_[src].degree;
            }
            if (target_epoch_[dst] != epoch_) {
                target_epoch_[dst] = epoch_;
                stats.affv++;
            }
        }
        stats.input_vertices = static_cast<uint32_t>(batch_sources_.size());
        affv_per_edge_ = stats.affe == 0
                ? 0.0 : static_cast<double>(stats.affv) / stats.affe;
        buffered_ = PickBuffered(stats.affe, stats.affv);
        SplitList(graph, buffer, nnodes, batch_sources_, false, nullptr, false, stats);
        stopwatch.stop();
        stats.build_time_ms = stopwatch.ms();
        stats.gpu_buffered = buffered_;
        return stats;
    }

    template <typename THostGraph>
    SplitStats Split(const THostGraph &graph,
                     const TValue *value,
                     const TBuffer *buffer,
                     index_t nnodes,
                     const std::vector<index_t> &active) {
        Clear();
        Stopwatch stopwatch(true);
        SplitStats stats;
        SplitList(graph, buffer, nnodes, active, true, value, true, stats);
        stopwatch.stop();
        stats.build_time_ms = stopwatch.ms();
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

    void ResetCpu(index_t nnodes) {
        candidates_.assign(std::max<index_t>(1, nnodes), UINT64_MAX);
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

    void ConsumeGpu(TValue *value) {
        for (size_t i = 0; i < gpu_frontier_.size(); ++i) {
            value[gpu_frontier_[i]] = static_cast<TValue>(gpu_source_buffer_[i]);
        }
    }

    template <typename TDeviceGraph>
    double RunBuffered(TDeviceGraph graph, index_t nnodes) {
        EnsureGpu(nnodes, gpu_frontier_.size());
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
                    d_dirty_flags_, parent, buffer);
            GROUTE_CUDA_CHECK(cudaDeviceSynchronize());
        }
        stopwatch.stop();
        return stopwatch.ms();
    }

    double MergeCpu(TValue *parent, TBuffer *buffer, index_t nnodes) {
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
    bool PickBuffered(uint64_t edges, uint64_t vertices) const {
        if (costs_.buffered_override >= 0) return costs_.buffered_override != 0;
        const double remote = (costs_.gpu_scan + costs_.remote_atomic) * edges;
        const double buffered = costs_.buffer_setup +
                (costs_.gpu_scan + costs_.local_atomic) * edges +
                costs_.remote_merge * vertices;
        return buffered < remote;
    }

    double CpuUnit() const {
        return costs_.cpu_edge + costs_.cpu_update * affv_per_edge_;
    }

    double GpuUnit() const {
        return buffered_
                ? costs_.gpu_scan + costs_.local_atomic +
                  costs_.remote_merge * affv_per_edge_
                : costs_.gpu_scan + costs_.remote_atomic;
    }

    double CpuCost(double edges) const { return CpuUnit() * edges; }

    double GpuCost(double edges) const {
        return (buffered_ && edges > 0.0 ? costs_.buffer_setup : 0.0) +
               GpuUnit() * edges;
    }

    uint8_t BaseOwner(index_t vertex, double edges) {
        if (owner_epoch_[vertex] == epoch_) return base_owner_[vertex];
        const double put_cpu = std::max(CpuCost(base_cpu_edges_ + edges),
                                        GpuCost(base_gpu_edges_));
        const double put_gpu = std::max(CpuCost(base_cpu_edges_),
                                        GpuCost(base_gpu_edges_ + edges));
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
        const double low = std::min(cpu_cost, gpu_cost);
        const double high = std::max(cpu_cost, gpu_cost);
        if (high <= 0.0 ||
            (low > 0.0 && high / low <= costs_.tune_threshold) ||
            costs_.tune_fraction <= 0.0) {
            stats.cpu_cost = cpu_cost;
            stats.gpu_cost = gpu_cost;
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
        for (size_t i = 0; i < from_vertices.size(); ++i) {
            bins[DegreeBin(graph.sync_vertices_[from_vertices[i]].degree)].push_back(i);
        }
        std::vector<uint8_t> moved(from_vertices.size(), 0);
        size_t move_count = 0;
        double gap = std::fabs(cpu_cost - gpu_cost);
        for (int bin = 32; bin >= 0 && move_count < max_moves; --bin) {
            for (size_t pos : bins[bin]) {
                const double edges = graph.sync_vertices_[from_vertices[pos]].degree;
                const double next_cpu_edges = cpu_edges + (cpu_overloaded ? -edges : edges);
                const double next_gpu_edges = gpu_edges + (cpu_overloaded ? edges : -edges);
                const double next_cpu_cost = CpuCost(next_cpu_edges);
                const double next_gpu_cost = GpuCost(next_gpu_edges);
                const double next_gap = std::fabs(next_cpu_cost - next_gpu_cost);
                if (next_gap >= gap) continue;
                moved[pos] = 1;
                cpu_edges = next_cpu_edges;
                gpu_edges = next_gpu_edges;
                cpu_cost = next_cpu_cost;
                gpu_cost = next_gpu_cost;
                gap = next_gap;
                ++move_count;
                if (std::min(cpu_cost, gpu_cost) > 0.0 &&
                    std::max(cpu_cost, gpu_cost) / std::min(cpu_cost, gpu_cost) <=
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
        for (index_t src : sources) {
            if (src >= nnodes || buffer[src] == UINT32_MAX) continue;
            if (active_only && !(buffer[src] < static_cast<TBuffer>(value[src]))) continue;
            const uint64_t edges = graph.sync_vertices_[src].degree;
            if (active_only) {
                stats.affe += edges;
                stats.affv++;
                stats.input_vertices++;
            }
            if (BaseOwner(src, static_cast<double>(edges)) == 1) {
                cpu_frontier_.push_back(src);
                cpu_source_buffer_.push_back(buffer[src]);
                stats.cpu_affe += edges;
            } else {
                gpu_frontier_.push_back(src);
                gpu_source_buffer_.push_back(buffer[src]);
                stats.gpu_affe += edges;
            }
        }
        if (tune) Tune(graph, stats);
        else {
            stats.cpu_cost = CpuCost(stats.cpu_affe);
            stats.gpu_cost = GpuCost(stats.gpu_affe);
        }
        stats.cpu_seed_count = static_cast<uint32_t>(cpu_frontier_.size());
        stats.gpu_seed_count = static_cast<uint32_t>(gpu_frontier_.size());
        stats.gpu_affv_estimate = static_cast<uint64_t>(
                stats.gpu_affe * affv_per_edge_ + 0.5);
    }

    void EnsureGpu(index_t nnodes, size_t frontier_size) {
        if (gpu_node_capacity_ < nnodes) {
            ReleaseGpu();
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

    void ReleaseGpu() {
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
    SplitCosts costs_;
    std::vector<std::pair<index_t, index_t> > batch_edges_;
    std::vector<index_t> batch_sources_;
    std::vector<uint32_t> source_epoch_;
    std::vector<uint32_t> target_epoch_;
    std::vector<uint32_t> owner_epoch_;
    std::vector<uint8_t> base_owner_;
    uint32_t epoch_ = 0;
    double affv_per_edge_ = 0.0;
    bool buffered_ = false;
    bool collecting_ = false;
    double base_cpu_edges_ = 0.0;
    double base_gpu_edges_ = 0.0;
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
