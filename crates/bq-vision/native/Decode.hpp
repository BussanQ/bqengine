#pragma once
#include "rust/cxx.h"
#include <memory>

namespace bq::vision {
struct Sink;
struct Track;
struct Page;
class Pdf final {
  public:
    explicit Pdf(rust::Slice<const uint8_t> data);
    ~Pdf();
    size_t pages() const noexcept;
    Page page(size_t i) const;

  private:
    struct Document;
    std::unique_ptr<Document> document;
};
std::unique_ptr<Pdf> pdf(rust::Slice<const uint8_t>);
Track probe(rust::Str);
void frames(rust::Str, rust::Slice<const uint64_t>, Sink &);
} // namespace bq::vision
