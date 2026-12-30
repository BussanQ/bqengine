//! Token-exact LRU snapshots in RAM and atomic fixed-layout snapshots on SSD.
//! The caller defines a model/configuration namespace and the expected payload
//! length. No allocation size, token ID or model identity is trusted from disk.
use anyhow::{ensure, Context, Result};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{Read, Seek, SeekFrom, Write};
mod pages;
pub use pages::PageSet;
use pages::{Layout, Origin};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

const MAGIC: &[u8; 8] = b"BQPRE003";
const OVERHEAD: usize = 40; // magic, namespace, count, token digest, payload checksum

#[derive(Default, Debug)]
pub struct CacheConfig {
    pub memory_bytes: usize,
    /// Root and quota per model/configuration/salt namespace.
    pub ssd: Option<(PathBuf, usize)>,
    pub salt: String,
}
#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
pub enum CacheSource {
    #[default]
    Miss,
    Memory,
    Ssd,
}
#[derive(Default)]
pub struct CacheHit {
    pub source: CacheSource,
    pub tokens: usize,
    pub data: Arc<Vec<u8>>,
    pub pages: PageSet,
    pub invalid: usize,
}
#[derive(Debug)]
pub struct Saved {
    /// Immutable KV reused in RAM and skipped in the SSD rewrite. The latter
    /// is a logical byte count: actual cloning depends on the filesystem.
    pub shared_bytes: usize,
    pub copied_prefix_bytes: usize,
}
struct Entry {
    pages: PageSet,
    data: Arc<Vec<u8>>,
}
impl Entry {
    fn size(&self) -> usize {
        self.data.len() + self.pages.tokens.len() * 4 + self.pages.len_bytes()
    }
}
#[derive(Clone)]
struct Disk {
    dir: PathBuf,
    limit: usize,
    namespace: u64,
}
struct Record {
    count: usize,
    hash: u64,
    len: u64,
    path: PathBuf,
    time: SystemTime,
}

struct Published {
    entry: Entry,
    saved: Saved,
    elapsed: Duration,
}
pub struct PrefixCache {
    // At most one immutable checkpoint can be in flight. The next
    // lookup or save always observes its result, including any I/O error.
    pending: Option<std::thread::JoinHandle<Result<Published>>>,
    limit: usize,
    used: usize,
    entries: VecDeque<Entry>,
    disk: Option<Disk>,
    namespace: u64,
    layout: Layout,
}
impl Drop for PrefixCache {
    fn drop(&mut self) {
        // Inference or the client stream may have failed before the
        // explicit finish. Never leave a detached cache writer behind.
        if let Some(worker) = self.pending.take() {
            let _ = worker.join();
        }
    }
}
fn hash(x: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    x.hash(&mut h);
    h.finish()
}
fn byte_len(n: usize, payload: usize) -> Result<usize> {
    n.checked_mul(4)
        .and_then(|v| v.checked_add(payload))
        .and_then(|v| v.checked_add(OVERHEAD))
        .context("prefix size overflow")
}
fn private_file() -> OpenOptions {
    let mut opts = OpenOptions::new();
    opts.write(true);
    #[cfg(unix)]
    opts.mode(0o600);
    opts
}
impl Disk {
    fn new(root: &Path, limit: usize, namespace: u64) -> Result<Self> {
        ensure!(limit > 0, "SSD cache budget must be positive");
        let dir = root.join(format!("bqengine-{namespace:016x}"));
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        builder.mode(0o700);
        builder.create(&dir)?;
        ensure!(
            dir.symlink_metadata()?.is_dir(),
            "cache namespace must be a real directory"
        );
        let disk = Self {
            dir,
            limit,
            namespace,
        };
        let _lock = disk.lock()?;
        disk.prune(0, None)?;
        Ok(disk)
    }
    fn lock(&self) -> Result<File> {
        let f = private_file()
            .create(true)
            .truncate(false)
            .open(self.dir.join(".lock"))?;
        f.lock()?;
        Ok(f)
    }
    fn files(&self) -> Result<Vec<Record>> {
        let mut entries = vec![];
        for entry in fs::read_dir(&self.dir)? {
            let e = entry?;
            if !e.file_type()?.is_file() {
                continue;
            }
            let name = e.file_name();
            let Some((n, h)) = name
                .to_str()
                .and_then(|s| s.strip_suffix(".bqp"))
                .and_then(|s| s.split_once('-'))
            else {
                continue;
            };
            if n.len() != 8 || h.len() != 16 {
                continue;
            }
            let (Ok(count), Ok(hash)) = (usize::from_str_radix(n, 16), u64::from_str_radix(h, 16))
            else {
                continue;
            };
            let m = e.metadata()?;
            entries.push(Record {
                count,
                hash,
                len: m.len(),
                path: e.path(),
                time: m.modified()?,
            });
        }
        Ok(entries)
    }
    fn prune(&self, additional: usize, replace: Option<&Path>) -> Result<()> {
        let mut files = self.files()?;
        files.retain(|f| Some(f.path.as_path()) != replace);
        let mut total = additional as u128 + files.iter().map(|r| r.len as u128).sum::<u128>();
        files.sort_by_key(|f| f.time);
        for r in files {
            if total <= self.limit as u128 {
                break;
            }
            fs::remove_file(r.path)?;
            total -= r.len as u128;
        }
        Ok(())
    }
    fn header(&self, tokens: &[u32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(32 + tokens.len() * 4);
        b.extend(MAGIC);
        for n in [self.namespace, tokens.len() as u64, hash(tokens)] {
            b.extend(n.to_le_bytes());
        }
        for t in tokens {
            b.extend(t.to_le_bytes());
        }
        b
    }
    fn read(
        &self,
        r: &Record,
        tokens: &[u32],
        len: usize,
        layout: Layout,
    ) -> Result<Option<Entry>> {
        if r.len != byte_len(tokens.len(), len)? as u64 || r.len > self.limit as u64 {
            return Ok(None);
        }
        let prefix = layout.size(tokens.len())?;
        ensure!(prefix <= len, "expected payload smaller than sealed KV");
        let mut f = File::open(&r.path)?;
        // The header follows complete KV pages. Its offset, token sequence
        // and length are all known from the request, never from the file.
        f.seek(SeekFrom::Start(prefix as u64))?;
        let expected = self.header(tokens);
        let mut header = vec![0; expected.len()];
        f.read_exact(&mut header)?;
        if expected != header {
            return Ok(None);
        }
        let mut data = vec![0; len - prefix];
        let mut trailer = [0; 8];
        let mut read_tail = || {
            let mut reader = &f;
            reader.read_exact(&mut data)?;
            reader.read_exact(&mut trailer)
        };
        // Positional reads let workers load and verify independent KV spans
        // without sharing a seek cursor or allocating a second full payload.
        #[cfg(unix)]
        let mut pages = if prefix >= 1 << 20 {
            // Overlap the recurrent tail with KV reads, after verifying the
            // header. FileExt::read_exact_at leaves the tail cursor untouched.
            std::thread::scope(|scope| -> Result<_> {
                let pages = std::thread::Builder::new()
                    .spawn_scoped(scope, || PageSet::read(self.namespace, tokens, layout, &f))?;
                read_tail()?;
                pages.join().expect("KV reader panicked")
            })?
        } else {
            read_tail()?;
            PageSet::read(self.namespace, tokens, layout, &f)?
        };
        #[cfg(not(unix))]
        let mut pages = {
            read_tail()?;
            f.rewind()?;
            PageSet::prepare(self.namespace, tokens, layout, &PageSet::default(), |_| {
                let mut page = vec![0; layout.bytes];
                f.read_exact(&mut page)?;
                Ok(page)
            })?
            .0
        };
        if pages.checksum(&data) != u64::from_le_bytes(trailer) {
            return Ok(None);
        }
        pages.origin = Origin::inspect(&r.path);
        Ok(Some(Entry {
            pages,
            data: Arc::new(data),
        }))
    }
    fn write(&self, entry: &mut Entry, base: &PageSet, shared: usize) -> Result<usize> {
        let _lock = self.lock()?;
        let tokens = &entry.pages.tokens;
        let name = format!("{:08x}-{:016x}", tokens.len(), hash(tokens));
        let path = self.dir.join(format!("{name}.bqp"));
        let stage = self.dir.join(format!(
            ".{name}.{}.{:016x}.tmp",
            std::process::id(),
            hash(SystemTime::now())
        ));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        builder.mode(0o700);
        builder.create(&stage)?;
        let tmp = stage.join("snapshot");
        let saved = (|| -> Result<usize> {
            // On APFS copying to a fresh path can clone the source extents.
            // The result remains independent when the source is evicted.
            let source = base.origin.as_ref().filter(|id| {
                shared != 0
                    && id.path.parent() == Some(&self.dir)
                    && Origin::inspect(&id.path).as_ref() == Some(id)
            });
            let (mut f, skip) = if let Some(id) = source {
                ensure!(
                    fs::copy(&id.path, &tmp)? >= shared as u64,
                    "truncated base snapshot"
                );
                let mut f = private_file().open(&tmp)?;
                f.seek(SeekFrom::Start(shared as u64))?;
                (f, base.slices().len())
            } else {
                (private_file().create_new(true).open(&tmp)?, 0)
            };
            for page in entry.pages.slices().skip(skip) {
                f.write_all(page)?;
            }
            f.write_all(&self.header(tokens))?;
            f.write_all(&entry.data)?;
            f.write_all(&entry.pages.checksum(&entry.data).to_le_bytes())?;
            let size = entry.size() + OVERHEAD;
            f.set_len(size as u64)?;
            f.sync_data()?;
            self.prune(size, Some(&path))?;
            fs::rename(&tmp, &path)?;
            Ok(if skip != 0 { shared } else { 0 })
        })();
        if saved.is_ok() {
            entry.pages.origin = Origin::inspect(&path);
        } else if tmp.try_exists()? {
            fs::remove_file(&tmp)?;
        }
        fs::remove_dir(stage)?;
        saved
    }
}
impl PrefixCache {
    pub fn new(model: u64, config: CacheConfig) -> Result<Self> {
        Self::with_layout(
            model,
            config,
            Layout {
                tokens: usize::MAX,
                bytes: 0,
            },
        )
    }
    pub fn paged(
        model: u64,
        config: CacheConfig,
        page_tokens: usize,
        page_bytes: usize,
    ) -> Result<Self> {
        ensure!(page_tokens != 0 && page_bytes != 0, "empty KV page");
        Self::with_layout(
            model,
            config,
            Layout {
                tokens: page_tokens,
                bytes: page_bytes,
            },
        )
    }
    fn with_layout(model: u64, config: CacheConfig, layout: Layout) -> Result<Self> {
        let namespace = hash((MAGIC, model, config.salt, layout));
        let disk = config
            .ssd
            .map(|(root, n)| Disk::new(&root, n, namespace))
            .transpose()?;
        Ok(Self {
            pending: None,
            limit: config.memory_bytes,
            used: 0,
            entries: VecDeque::new(),
            disk,
            namespace,
            layout,
        })
    }
    fn remember(&mut self, entry: Entry) {
        // Conservatively charge both tiers the full logical snapshot size,
        // even when RAM pages or file extents are shared by two entries.
        let n = entry.size();
        if n > self.limit {
            return;
        }
        if let Some(i) = self
            .entries
            .iter()
            .position(|e| e.pages.tokens == entry.pages.tokens)
        {
            self.used -= self.entries.remove(i).unwrap().size();
        }
        while self.used > self.limit - n {
            self.used -= self.entries.pop_front().unwrap().size();
        }
        self.used += n;
        self.entries.push_back(entry);
    }
    pub fn save(
        &mut self,
        tokens: &[u32],
        len: usize,
        snapshot: impl FnOnce() -> Result<Vec<u8>>,
    ) -> Result<bool> {
        ensure!(self.layout.bytes == 0, "paged cache requires save_paged");
        Ok(self
            .save_paged(
                tokens,
                len,
                &mut PageSet::default(),
                snapshot,
                |_| unreachable!(),
            )?
            .is_some())
    }
    /// `len` is the total payload length. `tail` exports only mutable state
    /// and the partial page. On success `base` can seed the next checkpoint.
    pub fn save_paged(
        &mut self,
        tokens: &[u32],
        len: usize,
        base: &mut PageSet,
        tail: impl FnOnce() -> Result<Vec<u8>>,
        page: impl FnMut(usize) -> Result<Vec<u8>>,
    ) -> Result<Option<Saved>> {
        self.save_inner(tokens, len, base, tail, page, false)
    }

    /// Export the final checkpoint and start its SSD write. The caller
    /// does not need the new pages for any more checkpoints this request.
    /// RAM-only stores return their stats here. Call finish_write before
    /// reporting success to obtain the SSD stats or an error.
    pub fn save_final_paged(
        &mut self,
        tokens: &[u32],
        len: usize,
        mut base: PageSet,
        tail: impl FnOnce() -> Result<Vec<u8>>,
        page: impl FnMut(usize) -> Result<Vec<u8>>,
    ) -> Result<Option<Saved>> {
        self.save_inner(tokens, len, &mut base, tail, page, true)
    }

    pub fn finish_write(&mut self) -> Result<Option<(Saved, Duration)>> {
        let Some(job) = self.pending.take() else {
            return Ok(None);
        };
        let result = job
            .join()
            .map_err(|_| anyhow::anyhow!("prefix write worker panicked"))??;
        self.remember(result.entry);
        Ok(Some((result.saved, result.elapsed)))
    }

    fn save_inner(
        &mut self,
        tokens: &[u32],
        len: usize,
        base: &mut PageSet,
        tail: impl FnOnce() -> Result<Vec<u8>>,
        page: impl FnMut(usize) -> Result<Vec<u8>>,
        defer: bool,
    ) -> Result<Option<Saved>> {
        self.finish_write()?;
        ensure!(
            !tokens.is_empty() && tokens.len() <= u32::MAX as usize && len > 0,
            "empty or oversized prefix"
        );
        let size = byte_len(tokens.len(), len)?;
        let ssd = self.disk.as_ref().filter(|d| size <= d.limit);
        if size - OVERHEAD > self.limit && ssd.is_none() {
            return Ok(None);
        }
        let prefix = self.layout.size(tokens.len())?;
        ensure!(prefix <= len, "invalid sealed KV size");
        let data = tail()?;
        ensure!(data.len() == len - prefix, "invalid checkpoint length");
        let (pages, shared_bytes) =
            PageSet::prepare(self.namespace, tokens, self.layout, base, page)?;
        let mut entry = Entry {
            pages,
            data: Arc::new(data),
        };
        if let Some(disk) = ssd.filter(|_| defer).cloned() {
            // Both exports are complete. Workers own CPU bytes only, and
            // reuse the same lock, origin checks, sync and atomic rename.
            let base = std::mem::take(base);
            self.pending = Some(std::thread::Builder::new().name("bq-ssd".into()).spawn(
                move || {
                    let start = Instant::now();
                    let copied_prefix_bytes = disk.write(&mut entry, &base, shared_bytes)?;
                    Ok(Published {
                        entry,
                        saved: Saved {
                            shared_bytes,
                            copied_prefix_bytes,
                        },
                        elapsed: start.elapsed(),
                    })
                },
            )?);
            return Ok(None);
        }
        let copied_prefix_bytes = match ssd {
            Some(d) => d.write(&mut entry, base, shared_bytes)?,
            None => 0,
        };
        *base = entry.pages.clone();
        self.remember(entry);
        Ok(Some(Saved {
            shared_bytes,
            copied_prefix_bytes,
        }))
    }
    pub fn lookup(&mut self, prompt: &[u32], size: impl Fn(usize) -> usize) -> Result<CacheHit> {
        self.finish_write()?;
        let mut hit = CacheHit::default();
        let ram = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                prompt.starts_with(&e.pages.tokens)
                    && size(e.pages.tokens.len()) == e.data.len() + e.pages.len_bytes()
            })
            .max_by_key(|(_, e)| e.pages.tokens.len())
            .map(|(i, e)| (i, e.pages.tokens.len()));
        if let Some(d) = self
            .disk
            .as_ref()
            .filter(|_| ram.is_none_or(|(_, n)| n < prompt.len()))
        {
            let _lock = d.lock()?;
            let mut files = d.files()?;
            files.sort_by_key(|f| std::cmp::Reverse(f.count));
            for r in files {
                let n = r.count;
                if n <= ram.map_or(0, |(_, len)| len) {
                    break;
                }
                if n > prompt.len() || r.hash != hash(&prompt[..n]) {
                    continue;
                }
                if let Some(entry) = d.read(&r, &prompt[..n], size(n), self.layout)? {
                    hit.source = CacheSource::Ssd;
                    hit.tokens = n;
                    hit.data = entry.data;
                    hit.pages = entry.pages;
                    break;
                }
                hit.invalid += 1;
            }
        }
        if hit.source == CacheSource::Ssd {
            self.remember(Entry {
                pages: hit.pages.clone(),
                data: hit.data.clone(),
            });
        } else if let Some((i, n)) = ram {
            let entry = self.entries.remove(i).unwrap();
            hit.source = CacheSource::Memory;
            hit.tokens = n;
            hit.data = entry.data.clone();
            hit.pages = entry.pages.clone();
            self.entries.push_back(entry);
        }
        Ok(hit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_lru_and_exact_prefix() -> Result<()> {
        let mut c = PrefixCache::new(
            0,
            CacheConfig {
                memory_bytes: 16,
                ..Default::default()
            },
        )?;
        for id in [1, 2] {
            assert!(c.save(&[id], 4, || Ok(vec![id as u8; 4]))?);
        }
        assert_eq!(c.lookup(&[1, 8], |_| 4)?.source, CacheSource::Memory);
        c.save(&[3], 4, || Ok(vec![3; 4]))?;
        assert_eq!(c.lookup(&[2], |_| 4)?.source, CacheSource::Miss);
        assert_eq!(c.lookup(&[1], |_| 4)?.tokens, 1);
        assert!(!c.save(&[5], 13, || panic!("over budget"))?);
        assert!(c.save(&[1], 3, || Ok(vec![1])).is_err());
        Ok(())
    }
    #[test]
    fn append_shares_sealed_pages_then_survives_base_eviction() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "bq-pages-{}-{}",
            std::process::id(),
            hash(SystemTime::now())
        ));
        let open = |model, limit| {
            PrefixCache::paged(
                model,
                CacheConfig {
                    memory_bytes: 0,
                    ssd: Some((root.clone(), limit)),
                    salt: String::new(),
                },
                2,
                8,
            )
        };
        let size = |n: usize| n * 4 + 3;
        let tokens = [1, 2, 3, 4, 5, 6];
        let page = |i: usize| Ok(vec![10 + i as u8; 8]);
        let mut c = open(11, 93)?;
        let mut base = PageSet::default();
        let saved = c
            .save_paged(&tokens[..3], size(3), &mut base, || Ok(vec![1; 7]), page)?
            .unwrap();
        assert_eq!(saved.shared_bytes, 0);
        drop(c);
        let mut c = open(11, 93)?;
        let h = c.lookup(&tokens, size)?;
        assert_eq!((h.tokens, h.source), (3, CacheSource::Ssd));
        let mut base = h.pages;
        let first = base.slices().next().unwrap().as_ptr();
        let saved = c
            .save_paged(
                &tokens[..5],
                size(5),
                &mut base,
                || Ok(vec![3; 7]),
                |i| {
                    assert_eq!(i, 1);
                    page(i)
                },
            )?
            .unwrap();
        assert_eq!(saved.shared_bytes, 8);
        #[cfg(unix)]
        assert_eq!(saved.copied_prefix_bytes, 8);
        assert_eq!(first, base.slices().next().unwrap().as_ptr());
        assert_eq!(c.disk.as_ref().unwrap().files()?.len(), 1);
        let mut c = open(11, 93)?;
        let h = c.lookup(&tokens, size)?;
        assert_eq!(
            (h.source, h.tokens, h.data.as_slice()),
            (CacheSource::Ssd, 5, &[3; 7][..])
        );
        assert!(h.pages.slices().eq([&[10; 8][..], &[11; 8]]));
        assert!(c.lookup(&tokens[..3], size)?.tokens == 0);
        let f = c.disk.as_ref().unwrap().files()?.pop().unwrap().path;
        let mut data = fs::read(&f)?;
        data[4] ^= 1;
        fs::write(&f, data)?;
        let corrupt = c.lookup(&tokens, size)?;
        assert_eq!((corrupt.source, corrupt.invalid), (CacheSource::Miss, 1));
        // A replaced or damaged disk base cannot propagate into the extension.
        let saved = c
            .save_paged(
                &tokens,
                size(6),
                &mut base,
                || Ok(vec![4; 3]),
                |i| {
                    assert_eq!(i, 2);
                    page(i)
                },
            )?
            .unwrap();
        assert_eq!((saved.shared_bytes, saved.copied_prefix_bytes), (16, 0));
        let h = open(11, 93)?.lookup(&tokens, size)?;
        assert_eq!(h.tokens, 6);
        assert!(h.pages.slices().eq([&[10; 8][..], &[11; 8], &[12; 8]]));
        let saved = open(12, 93)?
            .save_paged(&tokens, size(6), &mut base, || Ok(vec![4; 3]), page)?
            .unwrap();
        assert_eq!(saved.shared_bytes, 0);
        let saved = c.save_paged(
            &tokens,
            999,
            &mut base,
            || panic!("over budget"),
            |_| panic!("over budget"),
        )?;
        assert!(saved.is_none());
        fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn uneven_page_runs_are_ordered_and_a_bad_last_run_falls_back() -> Result<()> {
        const BYTES: usize = 65537; // 17 pages trigger overlapping tail I/O.
        let root = std::env::temp_dir().join(format!(
            "bq-runs-{}-{}",
            std::process::id(),
            hash(SystemTime::now())
        ));
        let open = || {
            PrefixCache::paged(
                42,
                CacheConfig {
                    memory_bytes: 0,
                    ssd: Some((root.clone(), 2 << 20)),
                    salt: String::new(),
                },
                3,
                BYTES,
            )
        };
        let tokens: Vec<u32> = (0..53).collect();
        let size = |n: usize| n / 3 * BYTES + 7;
        let mut c = open()?;
        let mut base = PageSet::default();
        for n in [12, 53] {
            c.save_paged(
                &tokens[..n],
                size(n),
                &mut base,
                || Ok(vec![n as u8; 7]),
                |i| Ok(vec![i as u8; BYTES]),
            )?
            .unwrap();
        }
        drop(c);
        let mut c = open()?;
        let h = c.lookup(&tokens, size)?;
        assert_eq!((h.source, h.tokens, h.invalid), (CacheSource::Ssd, 53, 0));
        assert_eq!(h.pages.slices().len(), 17);
        for (i, bytes) in h.pages.slices().enumerate() {
            assert_eq!(bytes, [i as u8; BYTES]);
        }
        let path = c
            .disk
            .as_ref()
            .unwrap()
            .files()?
            .into_iter()
            .find(|r| r.count == 53)
            .unwrap()
            .path;
        let mut bytes = fs::read(&path)?;
        for offset in [
            0,
            8 * BYTES + 7,
            17 * BYTES - 1,
            17 * BYTES,
            bytes.len() - 9,
            bytes.len() - 1,
        ] {
            bytes[offset] ^= 1;
            fs::write(&path, &bytes)?;
            let h = c.lookup(&tokens, size)?;
            assert_eq!(
                (h.source, h.tokens, h.invalid),
                (CacheSource::Ssd, 12, 1),
                "offset {offset}"
            );
            assert_eq!(h.data.as_slice(), [12; 7]);
            bytes[offset] ^= 1;
        }
        #[cfg(unix)]
        {
            fs::write(&path, &bytes[..17 * BYTES - 1])?;
            let err = PageSet::read(c.namespace, &tokens, c.layout, &File::open(&path)?)
                .err()
                .expect("truncated worker read");
            assert_eq!(
                err.downcast_ref::<std::io::Error>().unwrap().kind(),
                std::io::ErrorKind::UnexpectedEof
            );
        }
        fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn page_identity_and_lengths_are_checked_before_reuse() -> Result<()> {
        let mut c = PrefixCache::paged(
            1,
            CacheConfig {
                memory_bytes: 100,
                ..Default::default()
            },
            2,
            4,
        )?;
        let mut base = PageSet::default();
        assert!(c
            .save_paged(&[1, 2], 3, &mut base, || panic!(), |_| panic!())
            .is_err());
        assert!(c
            .save_paged(&[1, 2], 5, &mut base, || Ok(vec![0]), |_| Ok(vec![0; 3]))
            .is_err());
        for tokens in [[1, 2], [1, 3], [4, 3]] {
            let saved = c
                .save_paged(
                    &tokens,
                    5,
                    &mut base,
                    || Ok(vec![0]),
                    |_| Ok(vec![tokens[1] as u8; 4]),
                )?
                .unwrap();
            assert_eq!(saved.shared_bytes, 0);
            let h = c.lookup(&tokens, |_| 5)?;
            assert_eq!(h.source, CacheSource::Memory);
            assert_eq!(h.pages.slices().next().unwrap(), [tokens[1] as u8; 4]);
        }
        Ok(())
    }
    #[test]
    fn disk_restart_longest_prefix_corruption_and_isolation() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "bq-cache-{}-{}",
            std::process::id(),
            hash(SystemTime::now())
        ));
        fs::create_dir(&root)?;
        let open = |id, salt: &str, limit| {
            PrefixCache::new(
                id,
                CacheConfig {
                    memory_bytes: 8,
                    ssd: Some((root.clone(), limit)),
                    salt: salt.into(),
                },
            )
        };
        let mut c = open(22, "a", 128)?;
        for ts in [&[7][..], &[7, 9]] {
            c.save(ts, 4, || Ok(vec![11; 4]))?;
        }
        drop(c);
        let mut c = open(22, "a", 128)?;
        let read = |c: &mut PrefixCache| c.lookup(&[7, 9, 3], |_| 4);
        let h = read(&mut c)?;
        assert_eq!(
            (h.source, h.tokens, h.data.as_slice()),
            (CacheSource::Ssd, 2, &[11u8; 4][..])
        );
        assert_eq!(read(&mut open(23, "a", 128)?)?.tokens, 0);
        assert_eq!(read(&mut open(22, "b", 128)?)?.tokens, 0);
        let file = c
            .disk
            .as_ref()
            .unwrap()
            .files()?
            .into_iter()
            .find(|r| r.count == 2)
            .unwrap()
            .path;
        let mut bytes = fs::read(&file)?;
        bytes[40] ^= 1;
        fs::write(&file, &bytes)?;
        let h = read(&mut c)?;
        assert_eq!((h.invalid, h.tokens), (1, 1));
        assert_eq!(read(&mut c)?.source, CacheSource::Memory);
        fs::write(&file, b"truncated")?;
        assert_eq!(read(&mut c)?.invalid, 1);
        let mut c = open(22, "a", 52)?;
        c.save(&[8, 9], 4, || Ok(vec![4; 4]))?;
        assert_eq!(c.disk.as_ref().unwrap().files()?.len(), 1);
        assert_eq!(read(&mut c)?.source, CacheSource::Miss);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn write_behind_owns_exported_bytes_and_joins_before_lookup_and_drop() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "bq-write-{}-{}",
            std::process::id(),
            hash(SystemTime::now())
        ));
        let open = || {
            PrefixCache::paged(
                7,
                CacheConfig {
                    memory_bytes: 1024,
                    ssd: Some((root.clone(), 1024)),
                    ..Default::default()
                },
                2,
                8,
            )
        };
        let tokens = [8, 7, 6, 5];
        let size = |n| n * 4 + 4;
        let mut c = open()?;
        let mut payload = [2u8; 4];
        // The callback borrows a local, just as the real exporter borrows
        // Metal buffers. Only immutable CPU bytes may reach the writer.
        let result = c.save_final_paged(
            &tokens[..2],
            size(2),
            PageSet::default(),
            || Ok(payload.to_vec()),
            |_| Ok(vec![9; 8]),
        )?;
        assert!(result.is_none() && c.pending.is_some() && c.entries.is_empty());
        payload.fill(3);
        let base = c.lookup(&tokens, size)?;
        assert_eq!(base.source, CacheSource::Memory);
        assert_eq!(base.data.as_slice(), &[2; 4]);
        assert!(c.finish_write()?.is_none());
        c.save_final_paged(
            &tokens,
            size(4),
            base.pages,
            || Ok(payload.to_vec()),
            |i| {
                assert_eq!(i, 1);
                Ok(vec![1; 8])
            },
        )?;
        let (saved, _) = c.finish_write()?.expect("new disk checkpoint");
        assert_eq!((saved.shared_bytes, saved.copied_prefix_bytes), (8, 8));
        c.save_final_paged(
            &[9, 8],
            size(2),
            PageSet::default(),
            || Ok(vec![7; 4]),
            |_| Ok(vec![5; 8]),
        )?;
        drop(c);
        let mut restarted = open()?;
        let restored = restarted.lookup(&tokens, size)?;
        assert_eq!(restored.source, CacheSource::Ssd);
        assert_eq!(restored.data.as_slice(), &[3; 4]);
        assert_eq!(
            restored.pages.slices().collect::<Vec<_>>(),
            vec![&[9; 8][..], &[1; 8][..]]
        );
        assert_eq!(restarted.lookup(&[9, 8], size)?.data.as_slice(), &[7; 4]);
        drop(restarted);
        fs::remove_dir_all(root)?;
        Ok(())
    }
    #[test]
    fn failed_write_behind_is_reported_without_publishing_an_entry() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "bq-io-error-{}-{}",
            std::process::id(),
            hash(SystemTime::now())
        ));
        let mut c = PrefixCache::paged(
            8,
            CacheConfig {
                memory_bytes: 1024,
                ssd: Some((root.clone(), 1024)),
                ..Default::default()
            },
            2,
            8,
        )?;
        let lock = c.disk.as_ref().unwrap().dir.join(".lock");
        fs::remove_file(&lock)?;
        fs::create_dir(&lock)?;
        c.save_final_paged(
            &[4, 5],
            12,
            PageSet::default(),
            || Ok(vec![0; 4]),
            |_| Ok(vec![0; 8]),
        )?;
        assert!(c.finish_write().is_err());
        assert!(c.pending.is_none() && c.entries.is_empty());
        fs::remove_dir(&lock)?;
        assert_eq!(c.lookup(&[4, 5], |_| 12)?.source, CacheSource::Miss);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
