#pragma once
#include "rust/cxx.h"
#include <memory>

namespace bq {
struct Options;
struct Wake;
struct Capabilities;
struct Info;
struct Job;
struct Signal;
struct Counters;
class Runtime final {
  public:
    Runtime(const Options &, rust::Box<Wake>);
    ~Runtime();
    void submit(const Job &);
    double tick();
    rust::Vec<Signal> drain();
    void cancel(uint64_t, bool);
    void supply(uint64_t, rust::Slice<const uint32_t>, rust::Slice<const uint32_t>);
    Counters counters() const;
    bool idle() const noexcept;
    bool flush();
    void close(bool);

  private:
    struct State;
    std::unique_ptr<State> state;
};
rust::Vec<Capabilities> capabilities();
Info inspect(rust::Str root, rust::Str adapter, uint32_t context);
void check_files(rust::Str root, rust::Str target, rust::Str vision, bool draft);
rust::String recognize(rust::Str target, rust::Str vision, rust::Str config, rust::Str draft);
std::unique_ptr<Runtime> open(const Options &, rust::Box<Wake>);
} // namespace bq
