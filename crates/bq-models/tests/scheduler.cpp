// CPU-only contract test. Price commands without any model, GPU or weights.
#include "engine/Scheduler.hpp"
#include <array>
#include <cassert>
#include <iostream>

using namespace splash;
using namespace splash::engine;

struct Cost final : model::PrefillWorkSource {
    model::CommandWork prefillWork(std::span<const model::PrefillLane> lanes) const override {
        uint64_t pairs = 0;
        for (auto lane : lanes)
            pairs += uint64_t{lane.rows} * (lane.position + lane.rows);
        return {.attentionPairs = pairs, .layerAttentionPairs = pairs};
    }
};

int main() {
    Cost costs;
    const model::CommandLimits limits{.commandRows = 2048, .layers = 1, .lanes = 4};
    Scheduler queue({}, limits, costs);
    std::array<LaneShape, 4> lanes{{{1}, {2}, {3}, {4}}};
    PlanInputs in{.shapes = lanes};
    auto admit = [&](uint64_t id, uint32_t length, uint32_t cached = 0) {
        queue.submit({id, RequestPriority::Normal, length});
        queue.resourcesReady(id, cached);
    };
    auto run = [&]() {
        auto plan = queue.next(in);
        assert(plan && !plan->empty() && plan->commitsRows());
        queue.commit(*plan, in);
        std::vector<StepResult> results;
        uint64_t count = 0;
        for (auto &item : plan->items) {
            const uint32_t n = plan->kind == WorkKind::Prefill ? item.tokenCount : 0;
            count += n;
            results.push_back({item.requestId, n});
        }
        assert(count <= limits.commandRows);
        in.now += 5.0;
        queue.complete(*plan, results, {.wallMilliseconds = 5.0}, in.now);
        return *plan;
    };

    admit(1, 12000);
    auto first = run();
    assert(first.kind == WorkKind::Prefill && first.items.front().tokenCount == 2048);
    // Two new decoders and a short, partially cached prompt arrive mid-prefill.
    admit(2, 128, 128);
    admit(3, 64, 64);
    admit(4, 256, 240);
    bool batched = false, shortDone = false, longProgress = false;
    for (size_t i = 0; i < 20; ++i) {
        auto plan = run();
        if (plan.kind == WorkKind::Decode) {
            batched |= itemOf(plan.items, 2) && itemOf(plan.items, 3);
        }
        if (queue.phase(4) == Phase::Decode && queue.phase(1) == Phase::Prefill)
            shortDone = true;
        longProgress |= queue.promptProcessed(1) > 2048;
        if (batched && shortDone && longProgress)
            break;
    }
    assert(batched && shortDone && longProgress);
    queue.cancel(2);
    assert(queue.phase(2) == Phase::Cancelled);
    queue.remove(2);
    const uint32_t done = queue.promptProcessed(1);
    queue.suspendForResources(1);
    assert(queue.suspended(1));
    auto active = run();
    assert(!itemOf(active.items, 1) && !itemOf(active.items, 2));
    queue.resumeFromResources(1, done, 12000);
    for (size_t i = 0; i < 40 && queue.phase(1) != Phase::Decode; ++i)
        run();
    assert(queue.promptProcessed(1) == 12000);
    for (auto id : {1, 3, 4}) {
        queue.finish(id);
        queue.remove(id);
    }
    assert(!queue.next({}));
    std::cout << "Chunking, mixed arrivals, shared decode, cancellation and resume passed.\n";
}
