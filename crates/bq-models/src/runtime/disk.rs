//! Private prefix tier. Only sealed pages and their matching model state
//! are published. The worker copies bounded chunks to an I/O thread, which
//! authenticates each part and atomically publishes the complete record.
use crate::{
    gpu::{Buf, Gpu},
    state::{
        cold::{ColdPage, Journal},
        Geometry, Page, Snapshot, PAGE,
    },
    Options,
};
use anyhow::{anyhow, ensure, Context, Result};
use ring::{
    aead, hmac,
    rand::{SecureRandom, SystemRandom},
};
use std::{
    collections::VecDeque,
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    rc::Rc,
    sync::mpsc::{self, SyncSender, TrySendError},
    thread::{self, JoinHandle},
    time::{SystemTime, UNIX_EPOCH},
};
use tempfile::{NamedTempFile, TempDir};

const CHUNK: usize = 2 << 20;
const EXTRA: usize = aead::NONCE_LEN + 16;
const EXT: &str = "bqkv2";
const LEDGER: &str = "rust-write-budget";
type Key = [u8; 32];

/// Leave five percent of a local volume free, up to 10 GiB. File
/// lengths for outstanding writes are already part of the cache usage,
/// even though their space may not have been allocated on disk yet.
fn disk_limit(quota: u64, held: u64, pending: u64, total: u64, available: u64) -> u64 {
    let reserve = (total / 20).min(10 << 30);
    quota.min(
        available
            .saturating_add(held.saturating_sub(pending))
            .saturating_sub(reserve),
    )
}

fn local_volume(file: &File) -> Option<(u64, u64)> {
    let mut status = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: fstatfs initializes its output on success. The borrowed
    // descriptor is live for the duration of the call.
    let info = unsafe {
        if libc::fstatfs(file.as_raw_fd(), status.as_mut_ptr()) != 0 {
            return None;
        }
        status.assume_init()
    };
    if info.f_flags & libc::MNT_LOCAL as u32 == 0 {
        return None;
    }
    let unit = u64::from(info.f_bsize);
    Some((
        info.f_blocks.saturating_mul(unit),
        info.f_bavail.saturating_mul(unit),
    ))
}

fn automatic_quota(total: u64, available: u64) -> u64 {
    (disk_limit(u64::MAX, 0, 0, total, available) / 4).min(32 << 30)
}

pub(super) fn quota(o: &Options) -> u64 {
    if o.disk != crate::AUTO_DISK_BYTES {
        return o.disk;
    }
    let dir = if o.cache_dir.is_empty() {
        std::env::temp_dir()
    } else {
        PathBuf::from(&o.cache_dir)
    };
    File::open(dir)
        .ok()
        .and_then(|dir| local_volume(&dir))
        .map_or(0, |(total, available)| automatic_quota(total, available))
}

fn wall_day() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        / 86400
}
fn mac(key: &Key, data: &[u8]) -> Key {
    let tag = hmac::sign(&hmac::Key::new(hmac::HMAC_SHA256, key), data);
    tag.as_ref().try_into().unwrap()
}
fn cipher(key: &Key) -> Result<aead::LessSafeKey> {
    aead::UnboundKey::new(&aead::AES_256_GCM, key)
        .map(aead::LessSafeKey::new)
        .map_err(|_| anyhow!("cannot open cache key"))
}
fn random<const N: usize>() -> Result<[u8; N]> {
    let mut value = [0; N];
    SystemRandom::new()
        .fill(&mut value)
        .map_err(|_| anyhow!("system randomness unavailable"))?;
    Ok(value)
}
fn sealed(n: usize) -> usize {
    n + n.div_ceil(CHUNK) * EXTRA
}
fn size(g: Geometry, at: usize, base: usize) -> usize {
    let added = (at - base) / PAGE;
    let sliding = added.min(g.history().div_ceil(PAGE));
    sealed(g.cached())
        + sealed(g.draft_window)
        + added * sealed(g.base_bytes())
        + sliding * sealed(g.window)
}
struct Payload {
    buffer: Buf,
    cold: Option<Rc<ColdPage>>,
    len: usize,
}
impl Payload {
    fn plain(buf: &Buf) -> Self {
        Self {
            buffer: buf.clone(),
            len: buf.len,
            cold: None,
        }
    }
    fn read(&self, offset: usize, n: usize, g: Geometry) -> Result<Vec<u8>> {
        let mut data = vec![0; n];
        if let Some(page) = &self.cold {
            // Restore one layer at a time for a persistent snapshot. The
            // on-disk prefix format is independent of device residency.
            let mut scratch = vec![];
            for layer in offset / g.layer_page..(offset + n).min(g.base).div_ceil(g.layer_page) {
                page.read(layer, &mut scratch)?;
                let from = layer * g.layer_page;
                let start = offset.max(from);
                let end = (offset + n).min(from + g.layer_page);
                data[start - offset..end - offset]
                    .copy_from_slice(&scratch[start - from..end - from]);
            }
            let index = g.base.next_multiple_of(16384);
            if offset + n > index {
                let start = offset.max(index);
                self.buffer
                    .at(start - index)
                    .read(&mut data[start - offset..]);
            }
        } else {
            self.buffer.view(offset, n).read(&mut data);
        }
        Ok(data)
    }
}
fn buffers(s: &Snapshot, g: Geometry, base: usize) -> VecDeque<Payload> {
    let mut v = VecDeque::with_capacity(s.pages.len() - base / PAGE + 35);
    v.extend([Payload::plain(&s.cell), Payload::plain(&s.window)]);
    for page in &s.pages[base / PAGE..] {
        v.push_back(Payload {
            buffer: page.base.clone(),
            cold: page.cold.clone(),
            len: g.base_bytes(),
        });
        v.extend(page.window.as_ref().map(Payload::plain));
    }
    v
}
fn aad(key: &Key, i: usize) -> [u8; 40] {
    let mut a = [0; 40];
    a[..32].copy_from_slice(key);
    a[32..].copy_from_slice(&(i as u64).to_le_bytes());
    a
}

type Parent = (usize, Key);
fn names(n: usize, auth: &Key, base: Option<Parent>) -> String {
    use std::fmt::Write;
    let mut name = String::new();
    for (end, key) in std::iter::once((n, *auth)).chain(base) {
        if !name.is_empty() {
            name.push('-');
        }
        write!(name, "{end}-").unwrap();
        for b in key {
            write!(name, "{b:02x}").unwrap();
        }
    }
    format!("{name}.{EXT}")
}
fn parse_record(path: &Path, maximum: usize) -> Option<(usize, Key, Option<Parent>)> {
    let mut parts = path.file_stem()?.to_str()?.split('-');
    let mut next = || -> Option<Parent> {
        let n = parts.next()?.parse::<usize>().ok()?;
        let s = parts.next()?;
        if n == 0 || n > maximum || !n.is_multiple_of(PAGE) || s.len() != 64 || !s.is_ascii() {
            return None;
        }
        let mut auth = [0; 32];
        for (i, b) in auth.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()?;
        }
        Some((n, auth))
    };
    let (end, auth) = next()?;
    let parent = next();
    if parent.is_some_and(|(n, _)| n >= end)
        || path.file_name()?.to_str()? != names(end, &auth, parent)
    {
        return None;
    }
    Some((end, auth, parent))
}

#[derive(Clone)]
struct Record {
    auth: Key,
    parent: Option<Parent>,
    path: PathBuf,
    end: usize,
    bytes: u64,
}
impl Record {
    fn block(&self) -> Parent {
        (self.end, self.auth)
    }
    fn base(&self) -> usize {
        self.parent.map_or(0, |p| p.0)
    }
    // Legacy roots keep their original AAD. A new delta also binds the
    // exact parent reference. A renamed file must fail authentication.
    fn binding(&self, key: &Key) -> Key {
        let Some((n, parent)) = self.parent else {
            return self.auth;
        };
        mac(
            key,
            &[
                b"delta".as_slice(),
                &self.auth,
                &(n as u64).to_le_bytes(),
                &parent,
            ]
            .concat(),
        )
    }
}
struct WriteBack {
    record: Record,
    tx: Option<SyncSender<Vec<u8>>>,
    task: JoinHandle<Result<()>>,
    data: VecDeque<Payload>,
    pending: Option<Vec<u8>>,
    offset: usize,
}

fn store(
    path: &Path,
    auth: Key,
    key: Key,
    bytes: u64,
    chunks: mpsc::Receiver<Vec<u8>>,
) -> Result<()> {
    let mut file = NamedTempFile::new_in(path.parent().unwrap())?;
    let key = cipher(&key)?;
    let mut written = 0;
    {
        let mut out = BufWriter::new(file.as_file_mut());
        for (i, mut data) in chunks.into_iter().enumerate() {
            let nonce = random::<12>()?;
            key.seal_in_place_append_tag(
                aead::Nonce::assume_unique_for_key(nonce),
                aead::Aad::from(aad(&auth, i)),
                &mut data,
            )
            .map_err(|_| anyhow!("encrypting cache chunk"))?;
            out.write_all(&nonce)?;
            out.write_all(&data)?;
            written += (nonce.len() + data.len()) as u64;
        }
        out.flush()?;
    }
    ensure!(written == bytes, "short cache write");
    file.as_file().sync_data()?;
    file.persist(path)?;
    Ok(())
}

fn load(
    record: &Record,
    gpu: &Gpu,
    g: Geometry,
    key: &Key,
    auth: &Key,
    mut pages: Vec<Page>,
) -> Result<Snapshot> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&record.path)?;
    ensure!(
        file.metadata()?.len() == size(g, record.end, record.base()) as u64,
        "invalid cache record length"
    );
    let mut file = BufReader::new(file);
    let key = cipher(key)?;
    let mut data = vec![0u8; CHUNK + 16];
    let mut index = 0;
    let mut restore = |b: &Buf| -> Result<()> {
        for offset in (0..b.len).step_by(CHUNK) {
            let n = (b.len - offset).min(CHUNK);
            let mut nonce = [0u8; 12];
            file.read_exact(&mut nonce)?;
            file.read_exact(&mut data[..n + 16])?;
            let values = key
                .open_in_place(
                    aead::Nonce::assume_unique_for_key(nonce),
                    aead::Aad::from(aad(auth, index)),
                    &mut data[..n + 16],
                )
                .map_err(|_| anyhow!("cache authentication failed"))?;
            b.write_at(offset, values);
            index += 1;
        }
        Ok(())
    };
    let cell = gpu.alloc(g.cached())?;
    let window = gpu.alloc(g.draft_window)?;
    restore(&cell)?;
    restore(&window)?;
    ensure!(pages.len() == record.base() / PAGE, "invalid parent extent");
    pages.reserve(record.end / PAGE - pages.len());
    for i in pages.len()..record.end / PAGE {
        let page = Page::new(gpu, g, i >= record.end.saturating_sub(g.history()) / PAGE)?;
        restore(&page.base)?;
        if let Some(w) = &page.window {
            restore(w)?;
        }
        pages.push(page);
    }
    Ok(Snapshot {
        cell,
        window,
        pages,
    })
}

pub(super) struct Disk {
    root: PathBuf,
    lock: File,
    write_error: Option<anyhow::Error>,
    _tmp: Option<TempDir>,
    names: Key,
    secret: Key,
    records: VecDeque<Record>,
    writes: VecDeque<WriteBack>,
    used: u64,
    limit: u64,
    day: u64,
    written: u64,
    per_day: u64,
    geometry: Geometry,
    journal: Option<Rc<Journal>>,
}

impl Disk {
    pub fn open(o: &Options, g: Geometry) -> Result<Option<Self>> {
        if o.disk == 0 {
            return Ok(None);
        }
        let tmp = o.cache_dir.is_empty().then(tempfile::tempdir).transpose()?;
        let root = tmp
            .as_ref()
            .map_or_else(|| PathBuf::from(&o.cache_dir), |t| t.path().to_owned());
        ensure!(
            root.is_dir() && !root.is_symlink(),
            "invalid cache directory"
        );
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW)
            .mode(0o600)
            .open(root.join("rust.lock"))?;
        lock.try_lock()
            .context("cache directory is already in use")?;
        let material = if tmp.is_some() {
            random::<32>()?.to_vec()
        } else {
            let mut file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&o.key_file)?;
            let meta = file.metadata()?;
            ensure!(
                meta.is_file() && meta.permissions().mode() & 0o077 == 0 && meta.len() == 44,
                "invalid private cache key"
            );
            let mut v = vec![0; 44];
            file.read_exact(&mut v)?;
            v
        };
        let label = format!(
            "BQEngine/Rust/v2/{}/{:?}/{}-{}-{}/{}",
            o.build,
            g.model.family,
            g.kv,
            g.cached(),
            g.layer_page,
            root.display()
        );
        let master = hmac::sign(
            &hmac::Key::new(hmac::HMAC_SHA256, &material),
            label.as_bytes(),
        );
        let master: Key = master.as_ref().try_into().unwrap();
        let day = wall_day();
        let written = fs::read_to_string(root.join(LEDGER))
            .ok()
            .and_then(|v| {
                let (date, n) = v.split_once(' ')?;
                if date.parse::<u64>().ok()? == day {
                    n.parse().ok()
                } else {
                    None
                }
            })
            .unwrap_or(0);
        let mut files = Vec::new();
        let mut used = 0;
        for entry in fs::read_dir(&root)? {
            let entry = entry?;
            let path = entry.path();
            if !entry.file_type()?.is_file() || path.extension().is_none_or(|e| e != EXT) {
                continue;
            }
            let Some((end, auth, parent)) = parse_record(&path, g.model.maximum as usize) else {
                continue;
            };
            let meta = entry.metadata()?;
            let bytes = meta.len();
            files.push((
                meta.modified()?,
                Record {
                    path,
                    end,
                    bytes,
                    auth,
                    parent,
                },
            ));
            used += bytes;
        }
        files.sort_by_key(|f| f.0);
        let records = files.into_iter().map(|(_, r)| r).collect();
        let journal = g
            .model
            .hyper()
            .then(|| Journal::new(&root, g))
            .transpose()?;
        Ok(Some(Self {
            root,
            journal,
            lock,
            write_error: None,
            _tmp: tmp,
            names: mac(&master, b"name"),
            secret: mac(&master, b"payload"),
            records,
            writes: VecDeque::new(),
            used,
            limit: o.disk,
            day,
            written,
            per_day: o.disk_writes,
            geometry: g,
        }))
    }

    pub fn tracked(&self, end: usize, key: &Key) -> bool {
        let id = (end, mac(&self.names, key));
        self.records.iter().any(|r| r.block() == id)
            || self.writes.iter().any(|w| w.record.block() == id)
    }
    fn discard(&mut self, index: usize) -> Result<()> {
        let r = &self.records[index];
        if let Err(e) = fs::remove_file(&r.path) {
            if e.kind() != std::io::ErrorKind::NotFound {
                return Err(e.into());
            }
        }
        self.used = self.used.saturating_sub(r.bytes);
        self.records.remove(index);
        Ok(())
    }

    pub fn bytes(&self) -> u64 {
        self.used + self.journal.as_ref().map_or(0, |j| j.bytes())
    }

    fn claim(&mut self, bytes: u64, extra: u64, protect: Option<Parent>) -> Result<bool> {
        let limit = local_volume(&self.lock).map_or(self.limit, |(total, available)| {
            let pending = self.writes.iter().map(|w| w.record.bytes).sum();
            disk_limit(self.limit, self.bytes(), pending, total, available)
        });
        if extra > limit {
            return Ok(false);
        }
        if self.day != wall_day() {
            self.day = wall_day();
            self.written = 0;
        }
        if self.per_day > 0 && self.per_day.saturating_sub(self.written) < bytes {
            return Ok(false);
        }
        while limit.saturating_sub(self.bytes()) < extra {
            // Evict a leaf. An outstanding or retained child still
            // needs its parent, including while the child is being queued.
            let parents = protect
                .into_iter()
                .chain(self.records.iter().filter_map(|r| r.parent))
                .chain(self.writes.iter().filter_map(|w| w.record.parent))
                .collect::<std::collections::HashSet<_>>();
            let Some(index) = self
                .records
                .iter()
                .position(|r| !parents.contains(&r.block()))
            else {
                return Ok(false);
            };
            self.discard(index)?;
        }
        if self.per_day > 0 {
            let mut ledger = NamedTempFile::new_in(&self.root)?;
            write!(ledger, "{} {}", self.day, self.written + bytes)?;
            ledger.persist(self.root.join(LEDGER))?;
        }
        self.written = self.written.saturating_add(bytes);
        Ok(true)
    }
    pub fn evict(&mut self, gpu: &Gpu, source: &Page) -> Result<Page> {
        let journal = self
            .journal
            .clone()
            .context("model has no sparse KV store")?;
        let bytes = self.geometry.spill_bytes();
        if !self.claim(bytes, journal.extra(), None)? {
            self.pump(true)?;
            ensure!(
                self.claim(bytes, journal.extra(), None)?,
                "insufficient SSD quota for active KV history"
            );
        }
        journal.write(gpu, source)
    }

    pub fn persistent(&self) -> bool {
        self._tmp.is_none()
    }
    pub fn writing(&self) -> bool {
        !self.writes.is_empty()
    }

    /// Prefix writes are optional. A full or failing volume must not
    /// terminate unrelated in-flight generations. Report a write failure
    /// at close. Mandatory active-history writes still fail their lane.
    pub fn save(&mut self, key: &Key, end: usize, snapshot: &Snapshot, base: Option<(usize, Key)>) {
        if self.write_error.is_none() {
            self.write_error = self.queue(key, end, snapshot, base).err();
        }
    }
    pub fn write_result(&mut self) -> Result<()> {
        self.write_error.take().map_or(Ok(()), Err)
    }
    fn queue(
        &mut self,
        key: &Key,
        end: usize,
        snapshot: &Snapshot,
        base: Option<(usize, Key)>,
    ) -> Result<()> {
        // A full queue simply leaves the snapshot in the memory tier.
        if self.writes.len() >= 4 {
            return Ok(());
        }
        if self.tracked(end, key) {
            return Ok(());
        }
        let auth = mac(&self.names, key);
        let parent = base
            .filter(|(n, k)| *n < end && self.tracked(*n, k))
            .map(|(n, k)| (n, mac(&self.names, &k)));
        let inherited = parent.map_or(0, |p| p.0);
        let path = self.root.join(names(end, &auth, parent));
        let bytes = size(self.geometry, end, inherited) as u64;
        if !self.claim(bytes, bytes, parent)? {
            return Ok(());
        }
        let record = Record {
            path,
            end,
            bytes,
            auth,
            parent,
        };
        let auth = record.binding(&self.names);
        let (tx, rx) = mpsc::sync_channel(3);
        let secret = self.secret;
        let dst = record.path.clone();
        let task = thread::Builder::new()
            .name("bq-prefix-write".into())
            .spawn(move || store(&dst, auth, secret, bytes, rx))?;
        self.used += bytes;
        self.writes.push_back(WriteBack {
            record,
            tx: Some(tx),
            task,
            data: buffers(snapshot, self.geometry, inherited),
            pending: None,
            offset: 0,
        });
        Ok(())
    }

    /// No Metal object is sent across threads. These copies only read a
    /// page-aligned, committed prefix, which cannot be written again.
    pub fn pump(&mut self, wait: bool) -> Result<bool> {
        while let Some(job) = self.writes.front_mut() {
            if let Some(tx) = job.tx.as_ref() {
                while let Some(buf) = job.data.front() {
                    let n = (buf.len - job.offset).min(CHUNK);
                    let data = match job.pending.take() {
                        Some(v) => v,
                        None => match buf.read(job.offset, n, self.geometry) {
                            Ok(data) => data,
                            Err(e) => {
                                self.write_error.get_or_insert(e);
                                break;
                            }
                        },
                    };
                    if wait {
                        if tx.send(data).is_err() {
                            break;
                        }
                    } else {
                        match tx.try_send(data) {
                            Ok(()) => {}
                            Err(TrySendError::Full(data)) => {
                                job.pending = Some(data);
                                return Ok(false);
                            }
                            Err(TrySendError::Disconnected(_)) => break,
                        }
                    }
                    job.offset += n;
                    if job.offset == buf.len {
                        job.data.pop_front();
                        job.offset = 0;
                    }
                }
                job.tx.take();
            }
            if !wait && !job.task.is_finished() {
                return Ok(false);
            }
            let job = self.writes.pop_front().unwrap();
            let result = job
                .task
                .join()
                .unwrap_or_else(|_| Err(anyhow!("cache writer failed")));
            match result {
                Ok(()) => self.records.push_back(job.record),
                Err(e) => {
                    self.used = self.used.saturating_sub(job.record.bytes);
                    self.write_error.get_or_insert(e);
                }
            }
        }
        Ok(true)
    }

    pub fn find(
        &self,
        best: usize,
        max: usize,
        mut digest: impl FnMut(usize) -> Key,
    ) -> Option<(usize, Key)> {
        let mut found = None;
        let mut len = best;
        for r in self.records.iter().rev() {
            if r.end <= len || r.end > max {
                continue;
            }
            let hash = digest(r.end);
            if mac(&self.names, &hash) == r.auth {
                found = Some((r.end, hash));
                len = r.end;
                if len == max {
                    break;
                }
            }
        }
        found
    }

    pub fn read(&mut self, gpu: &Gpu, end: usize, key: &Key) -> Option<Snapshot> {
        let mut id = (end, mac(&self.names, key));
        let mut chain = vec![];
        loop {
            let Some(r) = self.records.iter().find(|r| r.block() == id) else {
                // A missing parent makes just this chain unusable.
                self.drop_chain(id);
                return None;
            };
            chain.push(r.clone());
            let Some(parent) = r.parent else {
                break;
            };
            id = parent;
        }
        let mut state: Option<Snapshot> = None;
        for record in chain.into_iter().rev() {
            let mut pages = state.take().map(|s| s.pages).unwrap_or_default();
            let expired = record.end.saturating_sub(self.geometry.history()) / PAGE;
            for page in pages.iter_mut().take(expired) {
                page.window = None;
            }
            let result = load(
                &record,
                gpu,
                self.geometry,
                &self.secret,
                &record.binding(&self.names),
                pages,
            );
            let Ok(snapshot) = result else {
                self.drop_chain(record.block());
                return None;
            };
            state = Some(snapshot);
            let pos = self
                .records
                .iter()
                .position(|r| r.block() == record.block())?;
            self.records.remove(pos);
            self.records.push_back(record);
        }
        state
    }

    fn drop_chain(&mut self, id: Parent) {
        let mut invalid = std::collections::HashSet::from([id]);
        let mut ordered = self
            .records
            .iter()
            .map(|r| (r.block(), r.parent))
            .collect::<Vec<_>>();
        ordered.sort_unstable_by_key(|(block, _)| block.0);
        for (block, base) in ordered {
            if base.is_some_and(|id| invalid.contains(&id)) {
                invalid.insert(block);
            }
        }
        for i in (0..self.records.len()).rev() {
            if invalid.contains(&self.records[i].block()) {
                let _ = self.discard(i);
            }
        }
    }
    pub fn purge(&mut self) -> Result<()> {
        self.pump(true)?;
        for r in self.records.drain(..) {
            if r.path.exists() {
                fs::remove_file(r.path)?;
            }
        }
        self.used = 0;
        Ok(())
    }
}
impl Drop for Disk {
    fn drop(&mut self) {
        let _ = self.pump(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_links_are_strictly_shorter_and_keep_legacy_names() {
        let key = [4; 32];
        let parent = (2048, [3; 32]);
        let legacy = names(4096, &key, None);
        let delta = names(4096, &key, Some(parent));
        assert_eq!(
            parse_record(Path::new(&legacy), 4096),
            Some((4096, key, None))
        );
        assert_eq!(
            parse_record(Path::new(&delta), 4096),
            Some((4096, key, Some(parent)))
        );
        assert!(parse_record(Path::new(&names(2048, &key, Some(parent))), 4096).is_none());
        assert!(parse_record(Path::new(&delta), 2048).is_none());
        assert!(parse_record(Path::new("1-a.bqkv2"), 4096).is_none());
    }

    #[test]
    fn volume_reserves_real_and_pending_bytes() {
        const G: u64 = 1 << 30;
        assert_eq!(automatic_quota(100 * G, 13 * G), 2 * G);
        assert_eq!(automatic_quota(500 * G, 42 * G), 8 * G);
        assert_eq!(automatic_quota(500 * G, 150 * G), 32 * G);
        assert_eq!(automatic_quota(500 * G, G), 0);
        assert_eq!(disk_limit(40 * G, 5 * G, 2 * G, 100 * G, 12 * G), 10 * G);
        assert_eq!(disk_limit(40 * G, 5 * G, 2 * G, 500 * G, 12 * G), 5 * G);
        assert_eq!(disk_limit(G, 5 * G, 0, 500 * G, 30 * G), G);
        assert_eq!(disk_limit(40 * G, 5 * G, 2 * G, 500 * G, G), 0);
    }
}
