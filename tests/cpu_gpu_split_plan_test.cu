#include <cstdio>
#include <vector>

#include <framework/cpu_gpu_split.cuh>

struct TestVertex {
    uint64_t index = 0;
    uint32_t degree = 0;
};

struct TestGraph {
    std::vector<TestVertex> storage;
    TestVertex *sync_vertices_ = nullptr;
    index_t *edges_ = nullptr;

    explicit TestGraph(std::initializer_list<uint32_t> degrees) {
        storage.resize(degrees.size());
        size_t i = 0;
        for (uint32_t degree : degrees) storage[i++].degree = degree;
        sync_vertices_ = storage.data();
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

    const std::vector<index_t> frontier{0, 1, 2, 3, 4, 5};
    const auto round = split.Split(
            graph, value.data(), buffer.data(), 6, frontier);
    CHECK(round.input_vertices == frontier.size());
    CHECK(round.cpu_seed_count + round.gpu_seed_count == frontier.size());
    CHECK(round.cpu_affe + round.gpu_affe == 255);
    CHECK(round.tuned_vertices > 0);
    CHECK(round.tuned_vertices <= 3);
#undef CHECK

    std::printf("batch_affe=%llu batch_affv=%llu cpu=%u gpu=%u tuned=%u\n",
                static_cast<unsigned long long>(batch.affe),
                static_cast<unsigned long long>(batch.affv),
                round.cpu_seed_count,
                round.gpu_seed_count,
                round.tuned_vertices);
    return 0;
}
