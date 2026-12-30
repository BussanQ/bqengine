#include "bq-vision/src/apple.rs.h"
#include "VideoFrames.hpp"
#import <PDFKit/PDFKit.h>
#import <CoreGraphics/CoreGraphics.h>
#include <cmath>
#include <stdexcept>

namespace bq::vision {
struct Pdf::Document {
    PDFDocument *source;
    size_t count;
};
Pdf::Pdf(rust::Slice<const uint8_t> data) : document(std::make_unique<Document>()) {
    @autoreleasepool {
        @try {
            NSData *bytes = [NSData dataWithBytes:data.data() length:data.size()];
            auto pdf = [[PDFDocument alloc] initWithData:bytes];
            if (!pdf || pdf.isLocked || !pdf.pageCount)
                throw std::invalid_argument("invalid, empty or password-locked PDF");
            document->source = pdf;
            document->count = pdf.pageCount;
        } @catch (NSException *e) {
            throw std::runtime_error("cannot read PDF");
        }
    }
}
Pdf::~Pdf() = default;
size_t Pdf::pages() const noexcept { return document->count; }
Page Pdf::page(size_t index) const {
    @autoreleasepool {
        @try {
            if (index >= document->count)
                throw std::out_of_range("invalid PDF page");
            PDFPage *page = [document->source pageAtIndex:index];
            auto ref = page.pageRef;
            if (!ref)
                throw std::invalid_argument("unreadable PDF page");
            CGRect box = CGPDFPageGetBoxRect(ref, kCGPDFCropBox);
            auto w = std::abs(box.size.width), h = std::abs(box.size.height);
            if (CGPDFPageGetRotationAngle(ref) % 180)
                std::swap(w, h);
            if (!(w > 0 && h > 0 && w < 1e6 && h < 1e6 && std::max(h / w, w / h) <= 200))
                throw std::invalid_argument("invalid PDF page geometry");
            double scale = std::min(2., std::sqrt(1048576. / (w * h)));
            Page result{};
            result.width = std::max(1., std::floor(w * scale));
            result.height = std::max(1., std::floor(h * scale));
            NSData *text = [page.string dataUsingEncoding:NSUTF8StringEncoding allowLossyConversion:YES];
            if (text.length > 4000000)
                throw std::invalid_argument("PDF page text too large");
            if (text.length)
                result.text = rust::String(static_cast<const char *>(text.bytes), text.length);
            const uint64_t bytes = uint64_t{result.width} * result.height * 4;
            result.rgba = bitmap(bytes);
            CGColorSpaceRef color = CGColorSpaceCreateDeviceRGB();
            auto ctx = CGBitmapContextCreate(result.rgba.data(), result.width, result.height, 8,
                                             result.width * 4, color,
                                             static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) |
                                                 static_cast<uint32_t>(kCGBitmapByteOrder32Big));
            CGColorSpaceRelease(color);
            if (!ctx)
                throw std::runtime_error("cannot create page bitmap");
            const CGRect target = CGRectMake(0, 0, result.width, result.height);
            CGContextConcatCTM(ctx, CGPDFPageGetDrawingTransform(ref, kCGPDFCropBox, target, 0, true));
            CGContextDrawPDFPage(ctx, ref);
            CGContextRelease(ctx);
            return result;
        } @catch (NSException *e) {
            throw std::runtime_error("cannot render PDF page");
        }
    }
}
std::unique_ptr<Pdf> pdf(rust::Slice<const uint8_t> data) { return std::make_unique<Pdf>(data); }
Track probe(rust::Str path) {
    @autoreleasepool {
        @try {
            auto t = splash::video::probe(std::string(path));
            return Track{t.frames, t.fps};
        } @catch (NSException *e) {
            throw std::runtime_error("invalid video");
        }
    }
}
void frames(rust::Str path, rust::Slice<const uint64_t> positions, Sink &sink) {
    @autoreleasepool {
        @try {
            splash::video::decode(std::string(path), {positions.data(), positions.size()}, [&](auto &frame) {
                sink.push(frame.width, frame.height, {frame.rgb.data(), frame.rgb.size()});
            });
        } @catch (NSException *e) {
            throw std::runtime_error("cannot decode video frame");
        }
    }
}
} // namespace bq::vision
