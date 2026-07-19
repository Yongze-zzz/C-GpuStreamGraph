#include <cstdio>
#include <cmath>
#include <vector>

#include <framework/cpu_gpu_split.cuh>

struct TestVertex {
    uint64_t index = 0;
    uint32_t degree = 0;
};

struct TestGraph {
    std::vector<TestVertex> storage;
    std::vector<index_t> edge_storage;
    TestVertex *sync_vertices_ = nullptr;
    index_t *edges_ = nullptr;

    explicit TestGraph(std::initializer_list<uint32_t> degrees) {
        storage.resize(degrees.size());
        size_t i = 0;
        uint64_t offset = 0;
        for (uint32_t degree : degrees) {
            storage[i].index = offset;
            storage[i++].degree = degree;
            offset += degree;
        }
        sync_vertices_ = storage.data();
    }

    void SetEdges(std::initializer_list<index_t> edges) {
        edge_storage.assign(edges);
        edges_ = edge_storage.data();
    }
};

struct TestDeviceGraph {
    TestVertex *sync_vertices_;
    index_t *edges_;

    __device__ uint64_t begin_edge(index_t vertex) const {
        return sync_vertices_[vertex].index;
    }

    __device__ uint64_t end_edge(index_t vertex) const {
        return sync_vertices_[vertex].index + sync_vertices_[vertex].degree;
    }
};

int main() {
    using sepgraph::engine::CpuGpuSplit;
    using sepgraph::engine::SplitCosts;

    TestGraph graph{100, 80, 40, 20, 10, 5};
    std::vector<uint32_t> value(6, 1);
    std::vector<uint32_t> buffer(6, 0);

    SplitCosts costs;
    costs.cpu_edge = 1.0;
    costs.gpu_scan = 0.2;
    costs.remote_atomic = 0.3;
    costs.local_atomic = 0.05;
    costs.remote_merge = 1.0;
    costs.tune_threshold = 1.01;
    costs.tune_fraction = 0.5;
    costs.calibration_min_edges = 1;
    costs.buffered_override = 0;
    costs.plan_threads = 4;
    costs.parallel_min_vertices = 1;

    CpuGpuSplit<uint32_t, uint32_t> split;
    split.BeginBatch(6, costs);
    split.NoteEdge(0, 3);
    split.NoteEdge(1, 4);
    split.NoteEdge(2, 5);
    const auto batch = split.PlanBatch(graph, buffer.data(), 6);
#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::fprintf(stderr, "check failed: %s\n", #condition);         \
            return 1;                                                        \
        }                                                                    \
    } while (false)
    CHECK(batch.affe == 220);
    CHECK(batch.affv == 3);
    CHECK(batch.cpu_seed_count + batch.gpu_seed_count == 3);
    CHECK(batch.cpu_seed_count != 0 && batch.gpu_seed_count != 0);

    sepgraph::engine::SplitFeedback feedback;
    feedback.cpu_affe = batch.cpu_affe;
    feedback.gpu_affe = batch.gpu_affe;
    feedback.cpu_ms = 1.0;
    feedback.gpu_ms = 10.0;
    feedback.gpu_affv = batch.gpu_affv_estimate;
    feedback.gpu_merge_ms = 1.0;
    feedback.gpu_buffered = batch.gpu_buffered;
    split.Report(feedback);

    const std::vector<index_t> frontier{0, 1, 2, 3, 4, 5};
    const auto round = split.PlanRound(
            graph, value.data(), buffer.data(), 6, frontier);
    CHECK(round.input_vertices == frontier.size());
    CHECK(round.cpu_seed_count + round.gpu_seed_count == frontier.size());
    CHECK(round.cpu_affe + round.gpu_affe == 255);
    CHECK(round.predicted_round_ms ==
          std::max(round.cpu_cost, round.gpu_cost));
    CHECK(round.tuned_vertices > 0);
    CHECK(round.tuned_vertices <= 3);
    std::printf("batch_affe=%llu batch_affv=%llu cpu=%u gpu=%u tuned=%u\n",
                static_cast<unsigned long long>(batch.affe),
                static_cast<unsigned long long>(batch.affv),
                round.cpu_seed_count,
                round.gpu_seed_count,
                round.tuned_vertices);

    TestGraph cpu_graph{3, 0, 0, 0};
    cpu_graph.SetEdges({1, 2, 3});
    std::vector<uint32_t> cpu_buffer(4, UINT32_MAX);
    std::vector<uint32_t> cpu_value(4, UINT32_MAX);
    std::vector<uint32_t> cpu_parent(4, UINT32_MAX);
    cpu_buffer[0] = 0;
    SplitCosts cpu_costs;
    cpu_costs.cpu_edge = 0.01;
    cpu_costs.gpu_scan = 1000.0;
    cpu_costs.remote_atomic = 1000.0;
    cpu_costs.buffered_override = 0;
    CpuGpuSplit<uint32_t, uint32_t> cpu_split;
    cpu_split.BeginBatch(4, cpu_costs);
    cpu_split.NoteEdge(0, 1);
    const auto cpu_plan = cpu_split.PlanBatch(
            cpu_graph, cpu_buffer.data(), 4);
    CHECK(cpu_plan.cpu_seed_count == 1);
    cpu_split.ResetCpu(4);
    cpu_split.RunCpu(cpu_graph, cpu_value.data(), 4, UINT32_MAX,
                     false, 1);
    CHECK(cpu_split.CpuDirtyCount() == 3);
    cpu_split.MergeCpu(cpu_parent.data(), cpu_buffer.data(), 4);
    CHECK(cpu_buffer[1] == 2 && cpu_buffer[2] == 3 &&
          cpu_buffer[3] == 4);
    CHECK(cpu_parent[1] == 0 && cpu_parent[2] == 0 &&
          cpu_parent[3] == 0);
    cpu_split.ResetCpu(4);
    CHECK(cpu_split.CpuDirtyCount() == 0);

    SplitCosts auto_costs = costs;
    auto_costs.buffered_override = -1;
    auto_costs.tune_fraction = 0.0;
    CpuGpuSplit<uint32_t, uint32_t> auto_split;
    auto_split.BeginBatch(6, auto_costs);
    auto_split.NoteEdge(0, 3);
    auto_split.NoteEdge(1, 4);
    auto_split.NoteEdge(2, 5);
    const auto auto_batch = auto_split.PlanBatch(graph, buffer.data(), 6);
    CHECK(!auto_batch.gpu_buffered);
    sepgraph::engine::SplitFeedback remote_feedback;
    remote_feedback.cpu_affe = auto_batch.cpu_affe;
    remote_feedback.gpu_affe = auto_batch.gpu_affe;
    remote_feedback.cpu_ms = 1.0;
    remote_feedback.gpu_ms = 2.0;
    remote_feedback.gpu_buffered = false;
    auto_split.Report(remote_feedback);
    const auto auto_buffered = auto_split.PlanRound(
            graph, value.data(), buffer.data(), 6, frontier);
    CHECK(auto_buffered.gpu_buffered);
    CHECK(auto_buffered.predicted_round_ms ==
          std::max(auto_buffered.cpu_cost, auto_buffered.gpu_cost));
    sepgraph::engine::SplitFeedback buffered_feedback;
    buffered_feedback.cpu_affe = auto_buffered.cpu_affe;
    buffered_feedback.gpu_affe = auto_buffered.gpu_affe;
    buffered_feedback.gpu_affv = auto_buffered.gpu_affv_estimate;
    buffered_feedback.gpu_local_samples = 3;
    buffered_feedback.gpu_remote_samples = 1;
    buffered_feedback.cpu_ms = 1.0;
    buffered_feedback.gpu_ms = 100.0;
    buffered_feedback.gpu_merge_ms = 10.0;
    buffered_feedback.gpu_buffered = true;
    auto_split.Report(buffered_feedback);
    const auto auto_remote = auto_split.PlanRound(
            graph, value.data(), buffer.data(), 6, frontier);
    CHECK(!auto_remote.gpu_buffered);

    sepgraph::engine::SplitRatioModel ratio_model;
    CHECK(ratio_model.Predict(0.25) == 0.25);
    ratio_model.Observe(3, 4, 0.9);
    CHECK(std::fabs(ratio_model.Predict(0.0) - 0.75) < 1e-9);
    ratio_model.Observe(0, 4, 0.0);
    CHECK(ratio_model.Predict(1.0) == 0.0);

    SplitCosts hit_costs = costs;
    hit_costs.cpu_edge = 1000.0;
    hit_costs.buffered_override = 1;
    hit_costs.resident_capacity = 3;
    hit_costs.calibration_min_edges = 1;
    CpuGpuSplit<uint32_t, uint32_t> hit_split;
    hit_split.BeginBatch(6, hit_costs);
    hit_split.NoteEdge(0, 3);
    hit_split.NoteEdge(1, 4);
    hit_split.NoteEdge(2, 5);
    const auto hit_batch = hit_split.PlanBatch(graph, buffer.data(), 6);
    sepgraph::engine::SplitFeedback hit_feedback;
    hit_feedback.gpu_affe = hit_batch.gpu_affe;
    hit_feedback.gpu_affv = 1;
    hit_feedback.gpu_local_samples = 3;
    hit_feedback.gpu_remote_samples = 1;
    hit_feedback.gpu_ms = 2.0;
    hit_feedback.gpu_merge_ms = 0.1;
    hit_feedback.gpu_buffered = true;
    hit_split.Report(hit_feedback);
    const auto hit_round = hit_split.PlanRound(
            graph, value.data(), buffer.data(), 6, frontier);
    CHECK(std::fabs(hit_round.buffered_hit_rate - 0.75) < 1e-9);
    CHECK(hit_round.buffered_local_affe +
          hit_round.buffered_remote_affe == hit_round.gpu_affe);
    CHECK(hit_round.buffered_hit_samples == 4);
    CHECK(hit_round.buffered_dirty_rate < 1.0);

    sepgraph::engine::SplitTimeModel robust_model;
    CHECK(robust_model.Observe(1000000, 11.0, 0.9, 1,
                               3.0, 2.0, 3));
    CHECK(robust_model.Observe(2000000, 21.0, 0.9, 1,
                               3.0, 2.0, 3));
    const double before_outlier = robust_model.Predict(1000000, 0.0);
    CHECK(!robust_model.Observe(1000000, 100.0, 0.9, 1,
                                3.0, 2.0, 3));
    CHECK(std::fabs(robust_model.Predict(1000000, 0.0) -
                    before_outlier) < 1e-9);
    CHECK(!robust_model.Observe(1000000, 100.0, 0.9, 1,
                                3.0, 2.0, 3));
    CHECK(robust_model.Observe(1000000, 100.0, 0.9, 1,
                               3.0, 2.0, 3));
    CHECK(robust_model.rejected_samples == 3);
    CHECK(robust_model.regime_resets == 1);

    SplitCosts probe_costs;
    probe_costs.cpu_edge = 0.01;
    probe_costs.gpu_scan = 1000.0;
    probe_costs.remote_atomic = 1000.0;
    probe_costs.buffered_override = 0;
    probe_costs.calibration_min_edges = 1;
    probe_costs.probe_interval = 2;
    probe_costs.probe_fraction = 0.10;
    CpuGpuSplit<uint32_t, uint32_t> probe_split;
    probe_split.BeginBatch(6, probe_costs);
    probe_split.NoteEdge(0, 3);
    const auto probe_batch = probe_split.PlanBatch(
            graph, buffer.data(), 6);
    CHECK(probe_batch.gpu_seed_count == 0);
    sepgraph::engine::SplitFeedback idle_feedback;
    idle_feedback.cpu_affe = probe_batch.cpu_affe;
    idle_feedback.cpu_ms = 1.0;
    probe_split.Report(idle_feedback);
    probe_split.Report(idle_feedback);
    const auto probe_round = probe_split.PlanRound(
            graph, value.data(), buffer.data(), 6, frontier);
    CHECK(probe_round.probe_vertices > 0);
    CHECK(probe_round.probe_affe > 0);
    CHECK(probe_round.gpu_seed_count > 0);
    CHECK(probe_round.predicted_round_ms ==
          std::max(probe_round.cpu_cost, probe_round.gpu_cost));
    sepgraph::engine::SplitFeedback probe_feedback;
    probe_feedback.cpu_affe = probe_round.cpu_affe;
    probe_feedback.gpu_affe = probe_round.gpu_affe;
    probe_feedback.cpu_ms = 5.0;
    probe_feedback.gpu_ms = 4.0;
    probe_feedback.gpu_probe = true;
    probe_split.Report(probe_feedback);
    const auto after_probe = probe_split.PlanRound(
            graph, value.data(), buffer.data(), 6, frontier);
    CHECK(after_probe.gpu_probe_samples == 1);
    CHECK(after_probe.gpu_launch_ms == 4.0);

    sepgraph::engine::SplitProbeModel probe_model;
    probe_model.Observe(9.0);
    probe_model.Observe(4.0);
    probe_model.Observe(5.0);
    CHECK(probe_model.Median() == 5.0);

    sepgraph::engine::SplitRateModel rate_model;
    rate_model.Observe(1000000, 14.0, 4.0, 1);
    rate_model.Observe(1000000, 15.0, 4.0, 1);
    rate_model.Observe(1000000, 100.0, 4.0, 1);
    CHECK(rate_model.Median() == 11.0);

    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
        std::printf("gpu_checks=skipped reason=no_cuda_device\n");
        cudaGetLastError();
        return 0;
    }

    TestGraph small{3, 0, 0, 0};
    small.SetEdges({1, 2, 3});
    std::vector<uint32_t> small_buffer(4, UINT32_MAX);
    std::vector<uint32_t> small_parent(4, UINT32_MAX);
    small_buffer[0] = 0;

    SplitCosts buffered_costs;
    buffered_costs.cpu_edge = 1000.0;
    buffered_costs.gpu_scan = 0.01;
    buffered_costs.local_atomic = 0.01;
    buffered_costs.buffered_override = 1;
    buffered_costs.resident_capacity = 1;
    buffered_costs.buffer_sample_shift = 0;
    CpuGpuSplit<uint32_t, uint32_t> buffered_split;
    buffered_split.BeginBatch(4, buffered_costs);
    buffered_split.NoteEdge(0, 1);
    const auto buffered_plan = buffered_split.PlanBatch(
            small, small_buffer.data(), 4);
    CHECK(buffered_plan.gpu_seed_count == 1);
    CHECK(buffered_plan.resident_vertices == 1);

    TestVertex *d_vertices = nullptr;
    index_t *d_edges = nullptr;
    uint32_t *d_parent = nullptr;
    uint32_t *d_buffer = nullptr;
    GROUTE_CUDA_CHECK(cudaMalloc(&d_vertices, sizeof(TestVertex) * 4));
    GROUTE_CUDA_CHECK(cudaMalloc(&d_edges, sizeof(index_t) * 3));
    GROUTE_CUDA_CHECK(cudaMalloc(&d_parent, sizeof(uint32_t) * 4));
    GROUTE_CUDA_CHECK(cudaMalloc(&d_buffer, sizeof(uint32_t) * 4));
    GROUTE_CUDA_CHECK(cudaMemcpy(d_vertices, small.storage.data(),
                                 sizeof(TestVertex) * 4,
                                 cudaMemcpyHostToDevice));
    GROUTE_CUDA_CHECK(cudaMemcpy(d_edges, small.edge_storage.data(),
                                 sizeof(index_t) * 3,
                                 cudaMemcpyHostToDevice));
    GROUTE_CUDA_CHECK(cudaMemcpy(d_parent, small_parent.data(),
                                 sizeof(uint32_t) * 4,
                                 cudaMemcpyHostToDevice));
    GROUTE_CUDA_CHECK(cudaMemcpy(d_buffer, small_buffer.data(),
                                 sizeof(uint32_t) * 4,
                                 cudaMemcpyHostToDevice));

    const TestDeviceGraph device_graph{d_vertices, d_edges};
    buffered_split.RunBuffered(
            device_graph, 4, d_parent, d_buffer,
            sepgraph::common::LoadBalancing::HYBRID);
    CHECK(buffered_split.BufferedLocalSamples() == 1);
    CHECK(buffered_split.BufferedRemoteSamples() == 2);
    CHECK(buffered_split.BufferedRemoteEstimate(3) == 2);
    uint32_t gpu_dirty = 0;
    buffered_split.MergeBuffered(d_parent, d_buffer, &gpu_dirty);
    GROUTE_CUDA_CHECK(cudaMemcpy(small_buffer.data(), d_buffer,
                                 sizeof(uint32_t) * 4,
                                 cudaMemcpyDeviceToHost));
    GROUTE_CUDA_CHECK(cudaMemcpy(small_parent.data(), d_parent,
                                 sizeof(uint32_t) * 4,
                                 cudaMemcpyDeviceToHost));
    CHECK(gpu_dirty == 1);
    CHECK(small_buffer[1] == 2);
    CHECK(small_buffer[2] == 3);
    CHECK(small_buffer[3] == 4);
    CHECK(small_parent[1] == 0 && small_parent[2] == 0 &&
          small_parent[3] == 0);

    cudaFree(d_vertices);
    cudaFree(d_edges);
    cudaFree(d_parent);
    cudaFree(d_buffer);
#undef CHECK
    return 0;
}
