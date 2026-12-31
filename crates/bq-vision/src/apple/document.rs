//! PDFKit extracts text, Core Graphics renders the rotated crop box into RGBA.
use super::*;
use objc2::{rc::Retained, AnyThread};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGImageAlphaInfo, CGImageByteOrderInfo,
    CGPDFBox, CGPDFPage,
};
use objc2_foundation::NSData;
use objc2_pdf_kit::PDFDocument;

pub(super) fn open(data: &[u8]) -> Result<(Retained<PDFDocument>, usize)> {
    // SAFETY: NSData copies the input and PDFDocument retains the data it needs.
    unsafe {
        let document = PDFDocument::initWithData(PDFDocument::alloc(), &NSData::with_bytes(data))
            .context("invalid PDF")?;
        ensure!(!document.isLocked(), "password-locked PDF");
        let n = document.pageCount();
        ensure!(n > 0, "empty PDF");
        Ok((document, n))
    }
}

pub(super) fn render(document: &PDFDocument, index: usize) -> Result<(String, RgbaImage)> {
    // SAFETY: index was checked against this immutable document. The page
    // stays alive until after Core Graphics has finished drawing it.
    let page = unsafe { document.pageAtIndex(index) }.context("missing PDF page")?;
    let raw = unsafe { page.pageRef() }.context("unreadable PDF page")?;
    let size = CGPDFPage::box_rect(Some(&raw), CGPDFBox::CropBox).size;
    let (mut w, mut h) = (size.width.abs(), size.height.abs());
    if CGPDFPage::rotation_angle(Some(&raw)) % 180 != 0 {
        std::mem::swap(&mut w, &mut h);
    }
    ensure!(
        w > 0. && h > 0. && w < 1e6 && h < 1e6 && (h / w).max(w / h) <= 200.,
        "invalid PDF page geometry"
    );
    let scale = 2f64.min((1048576. / (w * h)).sqrt());
    let width = (w * scale).floor().max(1.) as usize;
    let height = (h * scale).floor().max(1.) as usize;
    let text = unsafe { page.string() }.map_or_else(String::new, |s| s.to_string());
    ensure!(text.len() <= 4_000_000, "PDF page text too large");
    let mut rgba = vec![255u8; width * height * 4];
    let rgb = CGColorSpace::new_device_rgb().context("missing RGB color space")?;
    let flags = CGImageAlphaInfo::NoneSkipLast.0 | CGImageByteOrderInfo::Order32Big.0;
    // SAFETY: the context borrows exactly height rows of width * 4 bytes.
    // No access to the vector is made until this context has been released.
    let ctx = unsafe {
        CGBitmapContextCreate(
            rgba.as_mut_ptr().cast(),
            width,
            height,
            8,
            width * 4,
            Some(&rgb),
            flags,
        )
    }
    .context("cannot create page bitmap")?;
    let rect = CGRect::new(CGPoint::ZERO, CGSize::new(width as f64, height as f64));
    let transform = CGPDFPage::drawing_transform(Some(&raw), CGPDFBox::CropBox, rect, 0, true);
    CGContext::concat_ctm(Some(&ctx), transform);
    CGContext::draw_pdf_page(Some(&ctx), Some(&raw));
    drop(ctx);
    let image = RgbaImage::from_raw(width as u32, height as u32, rgba)
        .context("wrong PDF bitmap dimensions")?;
    Ok((text, image))
}
