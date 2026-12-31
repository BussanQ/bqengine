// SPDX-License-Identifier: Apache-2.0
// Ported from incoai/splash 1.9.3, runtime/VideoFrames.mm.
//! Probe compressed samples first. Decode only through the last selected
//! sample, retaining at most one source frame and the bounded model input.
use super::*;
use objc2::{rc::Retained, runtime::AnyObject, AnyThread};
use objc2_av_foundation::{
    AVAssetReader, AVAssetReaderStatus, AVAssetReaderTrackOutput, AVAssetReferenceRestrictions,
    AVAssetTrack, AVMediaTypeVideo, AVURLAsset, AVURLAssetPreferPreciseDurationAndTimingKey,
    AVURLAssetReferenceRestrictionsKey,
};
use objc2_core_foundation::{CFBoolean, CFDictionary, CGAffineTransform};
use objc2_core_media::{kCMSampleAttachmentKey_DoNotDisplay, CMSampleBuffer, CMSampleTimingInfo};
use objc2_core_video::{
    kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_32BGRA, CVPixelBuffer,
    CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferGetHeight,
    CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth, CVPixelBufferLockBaseAddress,
    CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
};
use objc2_foundation::{NSDictionary, NSNumber, NSString, NSURL};
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};

pub(super) struct Track {
    asset: Retained<AVURLAsset>,
    track: Retained<AVAssetTrack>,
    pub(super) frames: u64,
    pub(super) fps: f64,
}

struct Reader {
    reader: Retained<AVAssetReader>,
    output: Retained<AVAssetReaderTrackOutput>,
}
impl Drop for Reader {
    fn drop(&mut self) {
        // SAFETY: this reader has started and never escapes the calling thread.
        unsafe { self.reader.cancelReading() }
    }
}

impl Reader {
    fn next(&self) -> Result<Option<Retained<CMSampleBuffer>>> {
        // SAFETY: the output was attached before starting the reader.
        unsafe {
            let sample = self.output.copyNextSampleBuffer();
            ensure!(
                sample.is_some() || self.reader.status() != AVAssetReaderStatus::Failed,
                "video reader failed"
            );
            Ok(sample)
        }
    }
}

fn hidden(sample: &CMSampleBuffer, index: isize) -> bool {
    // SAFETY: Core Media returns a dictionary of attachments per sample,
    // and DoNotDisplay, if present, is a CFBoolean. Borrow both only here.
    unsafe {
        let Some(array) = sample.sample_attachments_array(false) else {
            return false;
        };
        if index >= array.count() {
            return false;
        }
        let dict = &*array.value_at_index(index).cast::<CFDictionary>();
        let key = ptr::from_ref(kCMSampleAttachmentKey_DoNotDisplay).cast();
        dict.value(key)
            .cast::<CFBoolean>()
            .as_ref()
            .is_some_and(CFBoolean::value)
    }
}

impl Track {
    pub(super) fn open(path: &str) -> Result<Self> {
        let url = NSURL::fileURLWithPath_isDirectory(&NSString::from_str(path), false);
        // SAFETY: url is the engine's private local file. Forbid references
        // even to other local files. The asset outlives both readers.
        let (asset, track) = unsafe {
            let options = NSDictionary::<NSString, AnyObject>::from_slices(
                &[
                    AVURLAssetPreferPreciseDurationAndTimingKey,
                    AVURLAssetReferenceRestrictionsKey,
                ],
                &[
                    &NSNumber::new_bool(true),
                    &NSNumber::new_usize(AVAssetReferenceRestrictions::ForbidAll.0),
                ],
            );
            let asset = AVURLAsset::URLAssetWithURL_options(&url, Some(&options));
            // The source is a bounded local file. Synchronous discovery keeps
            // the non-Send track and all subsequent accesses on this thread.
            #[allow(deprecated)]
            let track = asset
                .tracksWithMediaType(AVMediaTypeVideo.context("video type unavailable")?)
                .firstObject()
                .context("file holds no video track")?;
            (asset, track)
        };
        let mut result = Self {
            asset,
            track,
            frames: 0,
            fps: 0.,
        };
        let reader = result.reader(false)?;
        let mut seconds = 0.;
        while let Some(sample) = reader.next()? {
            // SAFETY: indices are bounded by Core Media's own sample count.
            for index in 0..unsafe { sample.num_samples() } {
                if hidden(&sample, index) {
                    continue;
                }
                result.frames += 1;
                let mut timing = MaybeUninit::<CMSampleTimingInfo>::uninit();
                unsafe {
                    let out = NonNull::from(&mut timing).cast();
                    if sample.sample_timing_info(index, out) == 0 {
                        let duration = timing.assume_init().duration.seconds();
                        if duration.is_finite() && duration > 0. {
                            seconds += duration;
                        }
                    }
                }
            }
        }
        ensure!(result.frames > 0, "video holds no frames");
        result.fps = if seconds > 0. {
            result.frames as f64 / seconds
        } else {
            unsafe { result.track.nominalFrameRate() }.into()
        };
        ensure!(
            result.fps.is_finite() && result.fps > 0.,
            "invalid frame rate"
        );
        Ok(result)
    }

    fn reader(&self, decode: bool) -> Result<Reader> {
        // SAFETY: the track belongs to this asset. No output is added after
        // startReading, and the pixel format is checked again before access.
        unsafe {
            let reader = AVAssetReader::initWithAsset_error(AVAssetReader::alloc(), &self.asset)
                .map_err(|e| anyhow::anyhow!("cannot open video: {e}"))?;
            let settings = decode.then(|| {
                NSDictionary::<NSString, AnyObject>::from_slices(
                    &[kCVPixelBufferPixelFormatTypeKey.as_ref() as &NSString],
                    &[&NSNumber::new_u32(kCVPixelFormatType_32BGRA)],
                )
            });
            let output = AVAssetReaderTrackOutput::assetReaderTrackOutputWithTrack_outputSettings(
                &self.track,
                settings.as_deref(),
            );
            output.setAlwaysCopiesSampleData(false);
            ensure!(reader.canAddOutput(&output), "unsupported video track");
            reader.addOutput(&output);
            ensure!(reader.startReading(), "cannot start video reader");
            Ok(Reader { reader, output })
        }
    }

    pub(super) fn decode(&self, indices: &[u64], sink: &mut Sink) -> Result<()> {
        let orientation = Orientation::new(unsafe { self.track.preferredTransform() })?;
        let reader = self.reader(true)?;
        let mut pending = indices.iter().copied().peekable();
        let mut frame = 0;
        while let Some(&wanted) = pending.peek() {
            let sample = reader.next()?.context("video ended prematurely")?;
            let Some(image) = (unsafe { sample.image_buffer() }) else {
                continue;
            };
            if frame == wanted {
                let (w, h, rgb) = orientation.rgb(&image)?;
                while pending.next_if_eq(&wanted).is_some() {
                    sink.push(w, h, &rgb)?;
                }
            }
            frame += 1;
        }
        Ok(())
    }
}

struct Orientation([i8; 4]);
impl Orientation {
    fn new(t: CGAffineTransform) -> Result<Self> {
        let axes @ [a, b, c, d] =
            [t.a, t.b, t.c, t.d].map(|v| i8::from(v > 0.5) - i8::from(v < -0.5));
        ensure!(
            (a != 0 && d != 0 && b == 0 && c == 0) || (a == 0 && d == 0 && b != 0 && c != 0),
            "unsupported video transform"
        );
        Ok(Self(axes))
    }

    fn rgb(&self, image: &CVPixelBuffer) -> Result<(u32, u32, Vec<u8>)> {
        const READ: CVPixelBufferLockFlags = CVPixelBufferLockFlags::ReadOnly;
        struct Lock<'a>(&'a CVPixelBuffer);
        impl Drop for Lock<'_> {
            fn drop(&mut self) {
                unsafe { CVPixelBufferUnlockBaseAddress(self.0, READ) };
            }
        }
        ensure!(
            CVPixelBufferGetPixelFormatType(image) == kCVPixelFormatType_32BGRA
                && unsafe { CVPixelBufferLockBaseAddress(image, READ) } == 0,
            "cannot read video frame"
        );
        let _lock = Lock(image);
        let (w, h) = (CVPixelBufferGetWidth(image), CVPixelBufferGetHeight(image));
        let stride = CVPixelBufferGetBytesPerRow(image);
        let data = CVPixelBufferGetBaseAddress(image).cast::<u8>();
        ensure!(
            !data.is_null()
                && w > 0
                && h > 0
                && h <= (64 << 20) / w
                && stride >= w * 4
                && stride <= isize::MAX as usize / h,
            "invalid frame geometry"
        );
        let [a, b, c, d] = self.0;
        let (width, height) = if a == 0 { (h, w) } else { (w, h) };
        let mut rgb = vec![0; w * h * 3];
        let along = |sign: i8, i: usize, n: usize| match sign {
            1 => i,
            -1 => n - i - 1,
            _ => 0,
        };
        for y in 0..h {
            // SAFETY: packed BGRA, valid locked row, no padding bytes read.
            let row = unsafe { std::slice::from_raw_parts(data.add(y * stride), w * 4) };
            for (x, pixel) in row.as_chunks::<4>().0.iter().enumerate() {
                let dx = along(a, x, w) + along(c, y, h);
                let dy = along(b, x, w) + along(d, y, h);
                let p = (dy * width + dx) * 3;
                rgb[p..p + 3].copy_from_slice(&[pixel[2], pixel[1], pixel[0]]);
            }
        }
        Ok((width as u32, height as u32, rgb))
    }
}
