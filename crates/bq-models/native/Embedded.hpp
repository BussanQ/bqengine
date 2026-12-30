#pragma once
#import <Metal/Metal.h>

namespace bq {
using Libraries = NSDictionary<NSString *, id<MTLLibrary>> *;
Libraries compileLibraries(id<MTLDevice> device);
id<MTLLibrary> compileHostStep(id<MTLDevice> device);
} // namespace bq
