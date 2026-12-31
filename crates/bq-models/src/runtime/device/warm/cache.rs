//! Device calibration contains only row counts and measured timings.
//! Never write requests, activations or file names to the tuning cache.
use super::Point;
use crate::{gpu::Gpu, Options};
use objc2_foundation::NSProcessInfo;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    os::unix::{ffi::OsStrExt, fs::OpenOptionsExt},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

pub(super) struct Cache(PathBuf);

impl Cache {
    pub fn new(gpu: &Gpu, o: &Options, resident_ple: bool) -> Option<Self> {
        let mut buf = [0u8; libc::PATH_MAX as usize];
        // SAFETY: confstr receives the full length of the writable buffer
        // and reports the required length including the terminating NUL.
        let size = unsafe {
            libc::confstr(
                libc::_CS_DARWIN_USER_CACHE_DIR,
                buf.as_mut_ptr().cast(),
                buf.len(),
            )
        };
        if !(2..=buf.len()).contains(&size) {
            return None;
        }
        let root = Path::new(std::ffi::OsStr::from_bytes(&buf[..size - 1])).join("bqengine-timing");
        let mut hash = Sha256::new();
        // A driver change can invalidate every class. The automatic
        // PLE budget can also select a different execution path on an
        // otherwise identical machine, depending on available memory.
        hash.update(b"v1-row-timing-3");
        hash.update(
            NSProcessInfo::processInfo()
                .operatingSystemVersionString()
                .to_string(),
        );
        hash.update([u8::from(resident_ple)]);
        hash.update(fs::read(Path::new(&o.root).join("model.json")).ok()?);
        hash.update(format!(
            "{} {} {} {} {} {} {} {} {} {} {} {}",
            o.build,
            gpu.name(),
            gpu.cores,
            gpu.apple10,
            gpu.apple11,
            o.kv,
            o.bf16_state,
            o.activations,
            o.quantize_f16,
            o.ple_bytes,
            o.loop_adapter,
            o.spill
        ));
        Some(Self(root.join(format!("{:x}", hash.finalize()))))
    }
    fn file(&self, width: usize) -> PathBuf {
        self.0.with_extension(format!("{width}.json"))
    }

    pub fn read(&self, width: usize, points: &[Point]) -> Option<Vec<f64>> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(self.file(width))
            .ok()?;
        let info = file.metadata().ok()?;
        if !info.is_file() || info.len() > 16384 {
            return None;
        }
        let records: Vec<(usize, usize, f64)> = serde_json::from_reader(file.take(16385)).ok()?;
        if records.len() != points.len() {
            return None;
        }
        records
            .into_iter()
            .zip(points)
            .map(|((n, cap, ms), &(rows, bound, _))| {
                (n == rows && cap == bound && ms.is_finite() && ms > 0. && ms < 60_000.)
                    .then_some(ms)
            })
            .collect()
    }

    pub fn save(&self, width: usize, points: &[Point], times: &[f64]) -> std::io::Result<()> {
        let dir = self.0.parent().unwrap();
        fs::create_dir_all(dir)?;
        let rows: Vec<_> = points
            .iter()
            .zip(times)
            .map(|(&(n, cap, _), &ms)| (n, cap, ms))
            .collect();
        let mut file = NamedTempFile::new_in(dir)?;
        serde_json::to_writer(&mut file, &rows)?;
        file.flush()?;
        file.persist(self.file(width))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timings_require_matching_shapes() -> std::io::Result<()> {
        let temp = tempfile::tempdir()?;
        let cache = Cache(temp.path().join("model"));
        let points = [(1, 8, false), (8, 8, true)];
        cache.save(1, &points, &[2.3, 11.])?;
        assert_eq!(cache.read(1, &points), Some(vec![2.3, 11.]));
        assert!(cache.read(2, &points).is_none());
        assert!(cache.read(1, &points[1..]).is_none());
        assert!(cache.read(1, &[(1, 8, false), (8, 16, true)]).is_none());
        fs::write(cache.file(1), "[[1,8,-1],[8,8,11]]")?;
        assert!(cache.read(1, &points).is_none());
        fs::write(cache.file(1), "[")?;
        assert!(cache.read(1, &points).is_none());
        Ok(())
    }
}
