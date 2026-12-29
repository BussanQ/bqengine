//! A sealed page holds KV for a fixed number of prompt tokens. The last
//! partial page and all mutable state live in the ordinary snapshot payload.
use super::{hash, DefaultHasher, Hash, Hasher, Path, PathBuf};
use anyhow::{ensure, Result};
use std::sync::Arc;

#[derive(Clone, Copy, Hash)]
pub(super) struct Layout {
    pub tokens: usize,
    pub bytes: usize,
}
impl Layout {
    pub fn size(self, count: usize) -> Result<usize> {
        (count / self.tokens)
            .checked_mul(self.bytes)
            .ok_or_else(|| anyhow::anyhow!("KV size overflow"))
    }
}

// Only clone a file we wrote or validated ourselves, in this namespace and
// under the namespace lock. If it changed, rewrite from the verified RAM copy.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Origin {
    pub path: PathBuf,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64, u64),
}
impl Origin {
    pub fn inspect(path: &Path) -> Option<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let m = path.symlink_metadata().ok()?;
            m.is_file().then(|| Self {
                path: path.to_owned(),
                identity: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec(), m.len()),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            None
        }
    }
}

#[derive(Clone, Default)]
struct Page {
    bytes: Arc<Vec<u8>>,
    checksum: u64,
}

// Each worker owns a contiguous run. Hash in page order within the run, but
// always combine checksums in file order, regardless of worker completion.
fn seal(pages: &mut [Page], load: impl Fn(usize, &mut Page) -> Result<()> + Sync) -> Result<()> {
    let run = |first: usize, chunk: &mut [Page]| -> Result<()> {
        for (i, page) in chunk.iter_mut().enumerate() {
            load(first + i, page)?;
            page.checksum = hash(page.bytes.as_slice());
        }
        Ok(())
    };
    if pages.len() < 2 {
        return run(0, pages);
    }
    let width = pages.len().div_ceil(8);
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for (i, chunk) in pages.chunks_mut(width).enumerate() {
            workers.push(
                std::thread::Builder::new().spawn_scoped(scope, move || run(i * width, chunk))?,
            );
        }
        for worker in workers {
            worker.join().expect("KV page worker panicked")?;
        }
        Ok(())
    })
}

#[derive(Clone, Default)]
pub struct PageSet {
    pub(super) tokens: Arc<[u32]>,
    namespace: u64,
    pages: Vec<Page>,
    pub(super) origin: Option<Origin>,
}
impl PageSet {
    pub fn slices(&self) -> impl ExactSizeIterator<Item = &[u8]> {
        self.pages.iter().map(|p| p.bytes.as_slice())
    }
    pub(super) fn len_bytes(&self) -> usize {
        self.pages
            .first()
            .map_or(0, |p| p.bytes.len() * self.pages.len())
    }
    pub(super) fn prepare(
        namespace: u64,
        tokens: &[u32],
        layout: Layout,
        base: &Self,
        mut export: impl FnMut(usize) -> Result<Vec<u8>>,
    ) -> Result<(Self, usize)> {
        let mut pages = if namespace == base.namespace && tokens.starts_with(&base.tokens) {
            base.pages.clone()
        } else {
            Vec::new()
        };
        let shared = pages.len();
        for i in shared..tokens.len() / layout.tokens {
            let data = export(i)?;
            ensure!(data.len() == layout.bytes, "invalid KV page length");
            pages.push(Page {
                bytes: Arc::new(data),
                checksum: 0,
            });
        }
        // No Metal buffer is exposed to a worker, only sealed CPU copies.
        seal(&mut pages[shared..], |_, _| Ok(()))?;
        Ok((
            Self {
                tokens: tokens.into(),
                namespace,
                pages,
                origin: None,
            },
            shared * layout.bytes,
        ))
    }
    #[cfg(unix)]
    pub(super) fn read(
        namespace: u64,
        tokens: &[u32],
        layout: Layout,
        file: &std::fs::File,
    ) -> Result<Self> {
        use std::os::unix::fs::FileExt;
        let mut pages = vec![Page::default(); tokens.len() / layout.tokens];
        seal(&mut pages, |i, page| {
            let mut data = vec![0; layout.bytes];
            file.read_exact_at(&mut data, (i * layout.bytes) as u64)?;
            page.bytes = Arc::new(data);
            Ok(())
        })?;
        Ok(Self {
            tokens: tokens.into(),
            namespace,
            pages,
            origin: None,
        })
    }
    pub(super) fn checksum(&self, tail: &[u8]) -> u64 {
        let mut h = DefaultHasher::new();
        for page in &self.pages {
            page.checksum.hash(&mut h);
        }
        tail.hash(&mut h);
        h.finish()
    }
}
