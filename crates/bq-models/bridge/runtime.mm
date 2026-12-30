// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, runtime/engine/Bootstrap.mm (resource sequencing). See
// THIRD_PARTY_NOTICES.md. In-process integration of the adapted Apache-2.0 graph. See native/README.md.
#include "bq-models/src/bridge.rs.h"
#include "AwakeClock.hpp"
#include "engine/RuntimeResources.hpp"
#include "engine/CacheDirectory.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/ModelFactory.hpp"
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>

namespace bq {
using namespace splash;
using namespace splash::engine;
namespace fs = std::filesystem;
namespace {
double now() { return std::chrono::duration<double, std::milli>(AwakeClock::now().time_since_epoch()).count(); }
MemoryPressure pressure() { return querySystemMemoryPressure().value_or(MemoryPressure::Normal); }
fs::path path(rust::Str str) {
    std::string s(str);
    if (s.find('\0') != std::string::npos)
        throw std::invalid_argument("NUL in file path");
    return fs::path(s);
}

model::ModelDescriptor descriptor(rust::Str root, rust::Str adapter, uint32_t ctx) {
    auto d = model::inspectModelRoot(path(root));
    if (!adapter.empty())
        d = model::withLoopAdapter(std::move(d), path(adapter));
    return model::servedFor(std::move(d), ctx);
}

RuntimeResourcesConfig configure(const Options &o) {
    RuntimeResourcesConfig cfg;
    cfg.modelRoot = path(o.root);
    cfg.model = descriptor(o.root, o.loop_adapter, o.context);
    cfg.buildId = std::string(o.build);
    cfg.metallibPath = "bq-engine-embedded";
    cfg.maximumMemoryBytes = o.memory;
    cfg.cacheDisk.bytes = o.disk;
    cfg.cacheDiskWritesPerDay = o.disk_writes;
    cfg.persistentCacheKey = path(o.key_file);
    cfg.cacheRoot = path(o.cache_dir);
    cfg.maximumImagePatches = o.patch_limit;
    cfg.maximumVideoBytes = o.video_bytes;
    cfg.memoryPressure = pressure;
    cfg.aneFfn.enabled = false;
    cfg.idleReleaseSeconds = o.idle_release_secs;
    if (o.lanes < 1 || o.lanes > model::ExecutionLimits::maximumBatchWidth || o.kv < 1 || o.kv > 4 ||
        o.activations > 3 || !(o.decode_share >= 0 && std::isfinite(o.decode_share)) ||
        !(o.long_share > 0 && o.long_share <= 1) || o.gpu_share < kLeastGpuSharePercent || o.gpu_share > 100)
        throw std::invalid_argument("invalid model runtime options");
    cfg.lanes = o.lanes;
    cfg.kvFormat = static_cast<kv::Format>(o.kv);
    if (auto why = model::kvFormatRefusal(cfg.model, cfg.kvFormat))
        throw std::invalid_argument(*why);
    cfg.exactCachedStates = o.exact;
    cfg.stateFormat = o.bf16_state ? ops::GdnStateFormat::BFloat16 : ops::GdnStateFormat::Float32;
    cfg.verifyRows = o.verify_all ? model::VerifyRows::All : model::VerifyRows::Auto;
    if (o.activations)
        cfg.int8Activations = static_cast<ops::Int8Activations>(o.activations - 1);
    if (o.quantize_f16)
        cfg.weights = model::gguf::Float16Weights::Q8_0;
    auto budget = [](uint64_t bytes) {
        if (bytes == UINT64_MAX)
            return StreamedSetting{StreamedSetting::Mode::Off, 0};
        return bytes ? StreamedSetting{StreamedSetting::Mode::Size, bytes} : StreamedSetting{};
    };
    cfg.pleMemory = budget(o.ple_bytes);
    cfg.expertMemory = budget(o.expert_bytes);
    cfg.expertFileCache = o.expert_file_cache;
    if (o.sparse_kv_bytes)
        cfg.sparseKvMemory = o.sparse_kv_bytes;
    cfg.kvSpillAlways = o.spill;
    return cfg;
}

// Run only on actual open(), never when identifying a model or tokenizing.
// The measured decode costs select the verification width for auto mode.
void prepare(RuntimeResources &r, model::RuntimeModel &m) {
    auto &pool = r.kvPool();
    const auto &plan = r.memoryPlan();
    auto fits = plan.warmup(pool.runwayPages());
    {
        KvPool::RunwayHold runway(pool);
        m.warmupPrefill(model::ExecutionLimits::prefillTokenBudget, model::PrefillWarmup::RunFirstLayers);
        for (auto rows : m.prefillRowClasses())
            m.warmupPrefill(rows, model::PrefillWarmup::PipelinesOnly);
        std::vector<uint32_t> deferred;
        for (uint32_t width = 1; width <= plan.breakdown().maximumBatchWidth; ++width) {
            if (width <= fits.decodeWidth && m.runsDecodeWarmup(width)) {
                try {
                    m.warmupDecodeBatch(width);
                    continue;
                } catch (const metal::MetalAllocationError &) {
                    if (width == 1)
                        throw;
                    fits.decodeWidth = width - 1;
                }
            }
            deferred.push_back(width);
        }
        if (!deferred.empty())
            m.prepareDecodeBatches(deferred, [](uint32_t) {});
        if (fits.restore) {
            try {
                m.warmupCompositeStateRestore();
            } catch (const metal::MetalAllocationError &) {
            } // lazy restore on first use
        }
    }
    static_cast<void>(m.releaseIdleBuffers(true));
    static_cast<void>(r.cache().releaseEmptyExtents(true));
    r.backend().checkOperation();
}
} // namespace

void check_files(rust::Str dir, rust::Str target, rust::Str vision, bool draft) {
    @autoreleasepool {
        const auto root = path(dir);
        const auto config = root / "config.json";
        const std::string kind(target), tower(vision);
        static_cast<void>(model::inspectSourceConfiguration(
            kind, tower, config, root / "target",
            draft ? std::optional(root / "draft" / "config.json") : std::nullopt));
        if (tower != "none")
            model::checkVisionSource(kind, tower, config, root, model::SourceContents::Headers);
        if (draft) {
            const auto d = model::inspectModelRoot(root);
            static_cast<void>(model::draftImageBytes(root / "draft", d.draft));
        }
    }
}

rust::String recognize(rust::Str target, rust::Str vision, rust::Str config, rust::Str draft) {
    @autoreleasepool {
        return rust::String(std::string(model::inspectSourceConfiguration(
            std::string(target), std::string(vision), path(config), std::nullopt,
            draft.empty() ? std::nullopt : std::optional(path(draft)))));
    }
}

rust::Vec<Capabilities> capabilities() {
    rust::Vec<Capabilities> out;
    const auto facts = model::familyFacts();
    model::forEachFamily([&](const auto &layout) {
        const auto &f = facts.at(out.size());
        Capabilities c{};
        c.name = std::string(f.family);
        c.native_context = f.contextTokens;
        c.maximum_context = f.maximumContextTokens;
        c.vocabulary = layout.tokens();
        c.hidden = layout.hiddenSize;
        c.layers = layout.layers;
        c.experts = f.experts;
        c.streamed_table = f.streamedTable;
        c.sparse_kv = f.sparseKv;
        c.recurrent = f.recurrentState;
        c.lora = layout.loraAdapters;
        for (auto &format : kv::kFormatFacts) {
            if (f.kvFormats & kv::formatBit(format.format))
                c.kv_formats.push_back(rust::String(std::string(format.name)));
        }
        out.push_back(std::move(c));
    });
    return out;
}

Info inspect(rust::Str root, rust::Str adapter, uint32_t context) {
    @autoreleasepool {
        const auto d = descriptor(root, adapter, context);
        Info info{};
        info.name = d.name;
        info.family = std::string(d.family());
        info.context = d.capabilities.maximumContextTokens;
        info.vocabulary = d.capabilities.vocabularySize;
        info.vision = d.hasVision();
        info.patch_size = d.capabilities.imagePatchPixels;
        info.row_breaks = d.capabilities.imageRowBreaks;
        info.video_pool = d.capabilities.videoPool;
        std::visit(
            [&](const auto &layout) {
                for (uint32_t id : layout.stopTokens.tokens())
                    info.stops.push_back(id);
            },
            d.target);
        return info;
    }
}

struct Runtime::State final : EngineEventSink {
    std::unique_ptr<RuntimeResources> resources;
    std::unique_ptr<model::RuntimeModel> model;
    std::unique_ptr<Engine> engine;
    rust::Vec<Signal> events;
    uint32_t context = 0, patch = 0, videoPool = 0, patchLimit = 0, width = 0, vocab = 0;
    bool breaks = false;
    fs::path cacheRoot, cachePath;
    double next_control = 0;
    uint64_t prefills = 0, decodes = 0;
    std::unordered_map<uint64_t, size_t> masks;
    ~State() override {
        if (resources)
            resources->backend().stop();
    }
    void batchCompleted(const CompletedBatch &b) override {
        ++(b.kind == WorkKind::Prefill ? prefills : decodes);
        width = std::max(width, b.width);
    }
    Signal &emit(uint64_t id, SignalKind kind) {
        events.push_back(Signal{});
        auto &s = events.back();
        s.id = id;
        s.kind = kind;
        return s;
    }
    void started(uint64_t id, const StartFound &found, uint32_t) override {
        auto &s = emit(id, SignalKind::Start);
        s.count = found.matchedPromptTokens;
        if (found.stateSource == StateSource::Disk)
            s.disk = s.count;
    }
    void promptProgress(uint64_t id, uint32_t n) override { emit(id, SignalKind::Progress).count = n; }
    void tokens(uint64_t id, std::span<const uint32_t> ids) override {
        auto &s = emit(id, SignalKind::Tokens);
        s.tokens.reserve(ids.size());
        for (auto v : ids)
            s.tokens.push_back(v);
    }
    void maskRequested(const ModelMaskRequest &m) override {
        auto &s = emit(m.requestId, SignalKind::Mask);
        for (auto v : m.simulationTokens)
            s.tokens.push_back(v);
        for (auto v : m.parents)
            s.parents.push_back(v);
        masks[m.requestId] = (s.tokens.size() + 1) * model::maskWordsPerToken(vocab);
    }
    void pixelsRequested(uint64_t, std::span<const uint32_t>) override {
        throw std::logic_error("in-process submit must include all pixels");
    }
    void completed(uint64_t id, EngineFinishReason reason, bool, uint32_t, uint32_t n, uint32_t dedup,
                   std::span<const float>, const SpeculativeCounts &counts) override {
        masks.erase(id);
        auto &s = emit(id, SignalKind::Done);
        s.count = n;
        s.reason = static_cast<uint8_t>(reason);
        s.deduplicated = dedup;
        s.drafted = counts.draftedTokens;
        s.accepted = counts.acceptedDraftTokens;
        s.cycles = counts.cycles;
    }
    void failed(uint64_t id, LaneOutcome outcome, std::string message, uint32_t, CapacityShortfall) override {
        masks.erase(id);
        auto &s = emit(id, SignalKind::Error);
        s.message = std::string(laneOutcomeWire(outcome).code) + ": " + message;
    }
};

Runtime::Runtime(const Options &o, rust::Box<Wake> notify) : state(std::make_unique<State>()) {
    auto &s = *state;
    auto cfg = configure(o);
    s.resources = RuntimeResources::create(cfg, o.context);
    auto &r = *s.resources;
    const auto &plan = r.memoryPlan();
    auto &governor = r.memoryGovernor();
    const auto &budget = plan.breakdown();
    auto admitted = governor.allocationAdmission()(budget.sharedPrefillBytes + budget.sharedDecodeBytes,
                                                   [&] { s.model = model::createRuntime(r.modelContext()); });
    if (!admitted || !s.model)
        throw std::runtime_error("model scratch buffers exceed memory budget");
    for (auto *pool : s.model->pools())
        governor.ledger().addPool(*pool);
    r.releasableMemory().addStepScratch(s.model->stepScratch());
    EngineConfig ec;
    ec.maxContext = s.context = o.context ? o.context : r.aneFfnOutcome().context;
    ec.vocabularySize = s.vocab = cfg.model.capabilities.vocabularySize;
    ec.maxImagePatches = s.patchLimit = cfg.model.hasVision() ? cfg.maximumImagePatches : 0;
    ec.imagePatchPixels = s.patch = cfg.model.capabilities.imagePatchPixels;
    s.breaks = cfg.model.capabilities.imageRowBreaks;
    s.videoPool = cfg.model.capabilities.videoPool;
    ec.pixelStagingBytes = pixelStagingFor(s.videoPool, cfg.maximumVideoBytes);
    if (ec.maxImagePatches)
        ec.residentTokensBeside = [&plan](uint64_t bytes) { return plan.residentTokensBeside(bytes, true); };
    ec.scheduling.decodeShare = o.decode_share;
    ec.scheduling.longPromptShare = o.long_share;
    ec.spill = r.spillConfig();
    ec.weights = WeightResidencyConfig{.weights = &r.releasableMemory(),
                                       .admit = governor.allocationAdmission(),
                                       .idleReleaseMilliseconds = cfg.idleReleaseSeconds * 1000.};
    connectToGovernor(ec, governor);
    s.engine = std::make_unique<Engine>(ec, r.cache(), *s.model, s);
    auto wake = std::make_shared<rust::Box<Wake>>(std::move(notify));
    s.engine->setCompletionNotifier([wake] { (*wake)->notify(); });
    if (!cfg.persistentCacheKey.empty() && r.cache().persistent()) {
        s.cacheRoot = cfg.cacheRoot;
        auto layout = cfg.model.stateLayout;
        layout.target.format = cfg.stateFormat;
        layout.target.cachedCodes = !cfg.exactCachedStates;
        s.cachePath = s.cacheRoot / persistentCacheNamespace(r.cacheIdentity(), layout);
    }
    prepare(r, *s.model);
    governor.growToTargets(now(), pressure());
    r.backend().setOperationGuard({});
    r.backend().beginServing();
    r.beginServing();
    s.engine->startIdleClock(now());
    s.engine->setGpuShare(o.gpu_share, now());
}
Runtime::~Runtime() = default;

std::unique_ptr<Runtime> open(const Options &o, rust::Box<Wake> wake) {
    @autoreleasepool {
        return std::make_unique<Runtime>(o, std::move(wake));
    }
}

void Runtime::submit(const Job &job) {
    @autoreleasepool {
        if (!state)
            throw std::logic_error("runtime closed");
        auto &s = *state;
        if (!job.id || job.priority > 2 || job.prompt.empty() || !job.max_tokens ||
            job.head + uint64_t(job.tail) > job.prompt.size())
            throw std::invalid_argument("invalid request layout");
        EngineRequest req;
        req.id = job.id;
        req.priority = static_cast<RequestPriority>(job.priority);
        req.prompt.assign(job.prompt.begin(), job.prompt.end());
        req.headTokens = job.head;
        req.generationPromptTokens = job.tail;
        req.maxNewTokens = job.max_tokens;
        req.sampling = {job.temperature, job.top_p,      job.top_k, job.presence,
                        job.frequency,   job.repetition, job.min_p, job.seed};
        if (auto err = req.sampling.validationError())
            throw std::invalid_argument(std::string(*err));
        if (job.constrained)
            req.constraint = ConstraintMode::TokenMask;
        if (job.ignore_eos) {
            if (job.constrained)
                throw std::invalid_argument("ignore_eos with a grammar");
            req.flags |= RequestIgnoreEndOfSequence;
        }
        req.deadlineMilliseconds =
            job.deadline_ms > 0 ? now() + job.deadline_ms : std::numeric_limits<double>::infinity();
        req.returnProgress = job.progress;
        req.cacheSalt = {job.salt_lo, job.salt_hi};
        if (!job.thinking_end.empty()) {
            if (job.constrained)
                throw std::invalid_argument("thinking budget with mask");
            if (job.thinking_returns) {
                if (job.thinking_start.empty())
                    throw std::invalid_argument("thinking start marker missing");
                req.flags |= RequestThinkingReturns;
            }
            if (job.thinking_header) {
                if (!job.thinking_returns || job.thinking_start.size() < 2)
                    throw std::invalid_argument("invalid reasoning header");
                req.flags |= RequestThinkingHeader;
            }
            req.thinkingBudget.emplace(
                job.budget, std::vector<uint32_t>(job.thinking_end.begin(), job.thinking_end.end()),
                job.also_ends, std::vector<uint32_t>(job.thinking_start.begin(), job.thinking_start.end()));
        }
        uint64_t bytes = 0, previous = 0;
        for (const auto &i : job.images) {
            ImageSpan im{.offset = i.offset,
                         .tokens = i.tokens,
                         .gridHeight = i.h,
                         .gridWidth = i.w,
                         .digestLo = i.lo,
                         .digestHi = i.hi,
                         .contentHeight = i.content_h,
                         .contentWidth = i.content_w,
                         .frames = i.frames,
                         .pool = i.pool};
            const auto g = im.grid();
            if (!g.valid() || g.patches() > s.patchLimit || (i.frames > 1 && i.pool != s.videoPool) ||
                i.content_h > i.h * s.patch || i.content_w > i.w * s.patch ||
                i.tokens != g.promptTokens(s.breaks) || i.offset < previous ||
                uint64_t(i.offset) + i.tokens > job.prompt.size())
                throw std::invalid_argument("invalid image embedding span");
            previous = im.end();
            bytes += im.pixelBytes(s.patch);
            req.images.push_back(im);
        }
        if (bytes != job.pixels.size())
            throw std::invalid_argument("incorrect RGB length");
        if (bytes)
            req.imagePixels.assign(job.pixels.begin(), job.pixels.end());
        s.engine->submit(std::move(req));
    }
}

double Runtime::tick() {
    @autoreleasepool {
        if (!state)
            throw std::logic_error("runtime closed");
        auto &s = *state;
        auto &e = *s.engine;
        auto &r = *s.resources;
        auto t = now();
        if (t >= s.next_control && !e.commandInFlight()) {
            s.next_control = t + 500;
            r.cache().keepDiskLimit();
            static_cast<void>(e.releaseIdleWeights(t));
            if (!e.weightsWriting()) {
                auto &gov = r.memoryGovernor();
                gov.setPressure(pressure());
                e.collectLandings(t);
                static_cast<void>(r.backend().refreshMemoryStats());
                if (gov.controlPass(t))
                    s.next_control = t + 10;
                static_cast<void>(r.backend().refreshMemoryStats());
            }
        }
        if (e.tick(t))
            return 0;
        const double delay = e.nextWakeupMilliseconds().value_or(t + 500) - now();
        return std::clamp(delay, 0., e.commandInFlight() ? 50. : std::max(0., s.next_control - t));
    }
}
rust::Vec<Signal> Runtime::drain() {
    if (!state)
        throw std::logic_error("runtime closed");
    return std::exchange(state->events, rust::Vec<Signal>{});
}
void Runtime::cancel(uint64_t id, bool stop) {
    @autoreleasepool {
        if (!state)
            throw std::logic_error("runtime closed");
        if (stop)
            state->engine->stop(id);
        else
            state->engine->cancel(id, now());
    }
}
void Runtime::supply(uint64_t id, rust::Slice<const uint32_t> words, rust::Slice<const uint32_t> forced) {
    @autoreleasepool {
        if (!state)
            throw std::logic_error("runtime closed");
        auto it = state->masks.find(id);
        if (it == state->masks.end())
            return; // completion won a cancellation race
        if (it->second != words.size())
            throw std::invalid_argument("wrong constraint mask dimensions");
        state->masks.erase(it);
        state->engine->provideMask(id, {words.data(), words.size()}, {forced.data(), forced.size()});
    }
}
Counters Runtime::counters() const {
    @autoreleasepool {
        if (!state)
            throw std::logic_error("runtime closed");
        auto &s = *state;
        auto &r = *s.resources;
        const auto q = s.engine->snapshot();
        const auto mem = r.backend().memoryStats();
        const auto &budget = r.memoryPlan().breakdown();
        Counters c{};
        c.context = s.context;
        c.lanes = budget.maximumBatchWidth;
        c.active = std::ranges::count_if(q.activeRequests, [](const auto &a) {
            return a.phase == Phase::Prefill || a.phase == Phase::Decode || a.phase == Phase::WaitingMask;
        });
        c.pressure = pressure() != MemoryPressure::Normal;
        c.submitted = q.submitted;
        c.completed = q.completed;
        c.cancelled = q.cancelled;
        c.failed = q.failed;
        c.timeouts = q.timedOut;
        c.hits = q.cacheHits;
        c.reused = q.reusedTokens;
        c.disk_tokens = q.reusedDiskTokens;
        c.memory = mem.allocatedBytes;
        c.peak = mem.peakAllocatedBytes;
        c.budget = budget.hardBudgetBytes;
        c.cache = q.resources.pool.allocatedBytes + q.resources.stateCache.bytes;
        c.disk = q.resources.kvTier.usedBytes;
        c.prefill = s.prefills;
        c.decode = s.decodes;
        c.width = s.width;
        if (!s.engine->commandInFlight()) {
            if (auto table = r.streamedTableStats())
                for (auto &u : table->uses) {
                    c.ple_hits += u.hitRows;
                    c.ple_reads += u.readRows;
                }
            if (auto store = r.streamedExpertStats())
                for (auto &u : store->uses) {
                    c.expert_hits += u.routed - std::min(u.routed, u.read);
                    c.expert_reads += u.read;
                }
        }
        return c;
    }
}
bool Runtime::idle() const noexcept {
    return !state || (state->engine->idle() && !state->engine->commandInFlight());
}
bool Runtime::flush() {
    @autoreleasepool {
        return idle() && (!state || state->engine->flushRestorePoints());
    }
}
void Runtime::close(bool purge) {
    @autoreleasepool {
        if (!state)
            return;
        if (!idle())
            throw std::runtime_error("runtime has pending commands");
        auto root = state->cacheRoot, target = state->cachePath;
        const bool clean = state->resources->closePersistentCache();
        state.reset();
        if (purge && !target.empty()) {
            for (auto &cache : CacheDirectory::idle(root)) {
                if (cache.path == target && !CacheDirectory::remove(cache))
                    throw std::runtime_error("cache is still in use");
            }
            if (fs::exists(target))
                throw std::runtime_error("cache directory is not idle");
        } else if (!clean)
            throw std::runtime_error("persistent cache could not flush");
    }
}
} // namespace bq
