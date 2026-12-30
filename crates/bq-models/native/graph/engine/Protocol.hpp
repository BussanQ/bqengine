// BQEngine: only the loading error types from Splash 1.9.3's protocol remain.
#pragma once
#include <cstdint>
namespace splash::engine::protocol {
enum class StartFailureKind : uint8_t {
  // A defect, or a failure the engine does not class.
  Internal = 0,
  // The host had too little free memory.
  HostMemory = 1,
  // Metal refused an allocation the budget allowed.
  DriverAllocation = 2,
  // The plan's floors exceed the Metal memory budget.
  MemoryBudget = 3,
  // --max-context exceeds the context the plan holds.
  ContextBudget = 4,
  // A setting the engine refuses.
  Configuration = 5,
  // The model's files are missing, or the loader refuses them.
  Model = 6,
  // This Mac cannot run Splash.
  Device = 7,
  // A start command failed for want of GPU memory that another process holds; a retry would take it from that process.
  CommandMemory = 8,
};

// The Metal budget this Mac gives, the one --max-memory set, or the SSD cache's room for spilled K/V.
enum class ShortfallBound : uint8_t {
  DeviceMemory = 0,
  MaxMemory = 1,
  Disk = 2,
};

// MemoryBudget sets the bytes, ContextBudget the context the plan holds, then at least one token.
struct StartShortfall {
  ShortfallBound bound = ShortfallBound::DeviceMemory;
  uint64_t requiredBytes = 0;
  uint64_t budgetBytes = 0;
  uint32_t planContextTokens = 0;

  bool operator==(const StartShortfall &) const = default;
};


}
