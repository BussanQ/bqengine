#import "Embedded.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace bq {
namespace {
struct Source {
    const char *name;
    const char *text;
};
constexpr Source sources[] = {
#include "Shaders.inc"
};

id<MTLLibrary> compile(id<MTLDevice> device, const Source &source) {
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion4_0;
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source.text]
                                              options:options
                                                error:&error];
    if (!lib) {
        const char *reason = error.localizedDescription.UTF8String;
        throw std::runtime_error(std::string(source.name) + ": " + (reason ? reason : "cannot compile Metal"));
    }
    return lib;
}
} // namespace

Libraries compileLibraries(id<MTLDevice> device) {
    // Metal caches the binaries on disk. Limit frontend concurrency to keep
    // cold-start memory under control. Never unwind through a dispatch block.
    struct Result {
        __strong id<MTLLibrary> library;
        std::exception_ptr error;
    };
    std::array<Result, std::size(sources)> results{};
    auto *dst = results.data();
    constexpr size_t jobs = 4;
    dispatch_apply(jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
      for (size_t i = j; i < std::size(sources); i += jobs) {
          if (!std::strcmp(sources[i].name, "host_step.metal"))
              continue;
          @autoreleasepool {
              try {
                  dst[i].library = compile(device, sources[i]);
              } catch (...) {
                  dst[i].error = std::current_exception();
              }
          }
      }
    });
    NSMutableDictionary *byName = [NSMutableDictionary new];
    for (auto &result : results) {
        if (result.error)
            std::rethrow_exception(result.error);
        for (NSString *name in result.library.functionNames) {
            if (byName[name])
                throw std::runtime_error("duplicate kernel: " + std::string(name.UTF8String));
            byName[name] = result.library;
        }
    }
    return [byName copy];
}

id<MTLLibrary> compileHostStep(id<MTLDevice> device) {
    for (const auto &source : sources)
        if (!std::strcmp(source.name, "host_step.metal"))
            return compile(device, source);
    throw std::runtime_error("host step unavailable");
}
} // namespace bq

// This diagnostic compiles only shaders. It never opens weights or encodes commands.
extern "C" size_t bq_graph_compile(char *error, size_t capacity) noexcept {
    @autoreleasepool {
        try {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device)
                throw std::runtime_error("Metal device unavailable");
            return bq::compileLibraries(device).count;
        } catch (const std::exception &e) {
            std::snprintf(error, capacity, "%s", e.what());
        } catch (...) {
            std::snprintf(error, capacity, "unknown Metal compiler error");
        }
    }
    return 0;
}
