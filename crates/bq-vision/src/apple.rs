use super::*;
use std::io::Write;

#[cxx::bridge(namespace = "bq::vision")]
mod ffi {
    struct Page {
        width: u32,
        height: u32,
        text: String,
        rgba: Vec<u8>,
    }
    struct Track {
        frames: u64,
        fps: f64,
    }
    extern "Rust" {
        type Sink;
        fn bitmap(bytes: usize) -> Vec<u8>;
        fn push(self: &mut Sink, w: u32, h: u32, bytes: &[u8]) -> Result<()>;
    }
    unsafe extern "C++" {
        include!("bq-vision/native/Decode.hpp");
        type Pdf;
        fn pdf(data: &[u8]) -> Result<UniquePtr<Pdf>>;
        fn pages(self: &Pdf) -> usize;
        fn page(self: &Pdf, index: usize) -> Result<Page>;
        fn probe(path: &str) -> Result<Track>;
        fn frames(path: &str, positions: &[u64], sink: &mut Sink) -> Result<()>;
    }
}

fn bitmap(bytes: usize) -> Vec<u8> {
    vec![255; bytes]
}

pub(super) fn pdf(
    data: &[u8],
    max: usize,
    mut send: impl FnMut(String, DynamicImage) -> Result<()>,
) -> Result<usize> {
    ensure!(
        data.starts_with(b"%PDF-") && data.len() <= 64 << 20,
        "invalid PDF payload"
    );
    let doc = ffi::pdf(data)?;
    let n = doc.pages();
    ensure!(n <= max, "PDF exceeds the request page limit");
    let mut count = 0;
    for i in 0..n {
        let p = doc.page(i)?;
        count += p.text.chars().count();
        ensure!(count <= 1_000_000, "PDF text exceeds limit");
        let image = RgbaImage::from_raw(p.width, p.height, p.rgba)
            .context("wrong PDF bitmap dimensions")?;
        send(
            format!("PDF page {}\n{}\n", i + 1, p.text.trim()),
            DynamicImage::ImageRgba8(image),
        )?;
    }
    Ok(n)
}

struct Sink {
    pairs: Vec<Frame>,
    shape: Option<(u32, u32)>,
    first: Option<Vec<u8>>,
    cells: u32,
    limit: usize,
}
impl Sink {
    fn push(&mut self, w: u32, h: u32, bytes: &[u8]) -> Result<()> {
        ensure!(
            w > 0 && h > 0 && u64::from(w) * u64::from(h) <= 64 << 20,
            "invalid video frame"
        );
        let grid = grid::nearest(w, h, 56, self.cells)?;
        ensure!(
            self.shape.is_none_or(|s| s == grid),
            "video frame geometry changed"
        );
        self.shape = Some(grid);
        let (tw, th) = grid;
        let cost = tw as usize * th as usize * 3;
        ensure!(cost * 2 <= self.limit, "video exceeds RGB memory budget");
        let rgb = RgbImage::from_raw(w, h, bytes.to_vec()).context("wrong RGB length")?;
        let pixels = image::imageops::resize(&rgb, tw, th, FilterType::Lanczos3).into_raw();
        if let Some(mut first) = self.first.take() {
            first.extend(pixels);
            self.limit -= cost * 2;
            self.pairs
                .push(Frame::new(tw / 14, th / 14, 0, 0, 2, 2, first));
        } else {
            self.first = Some(pixels);
        }
        Ok(())
    }
}

pub(super) fn video(
    data: &[u8],
    cap: u32,
    limit: usize,
    max_frames: usize,
) -> Result<Vec<(f64, Frame)>> {
    ensure!(
        data.len() <= 64 << 20 && data.get(4..8) == Some(b"ftyp"),
        "expected an MP4 or MOV file up to 64 MiB"
    );
    let mut file = tempfile::Builder::new().suffix(".mov").tempfile()?;
    file.write_all(data)?;
    file.flush()?;
    let path = file.path().to_str().context("invalid temporary path")?;
    let track = ffi::probe(path)?;
    let indices = grid::samples(track.frames, track.fps, max_frames)?;
    let mut sink = Sink {
        pairs: Vec::new(),
        shape: None,
        first: None,
        cells: (cap / 16).min(256),
        limit,
    };
    ffi::frames(path, &indices, &mut sink)?;
    ensure!(
        sink.pairs.len() * 2 == indices.len(),
        "video ended prematurely"
    );
    Ok(indices
        .into_iter()
        .step_by(2)
        .map(|n| n as f64 / track.fps)
        .zip(sink.pairs)
        .collect())
}
