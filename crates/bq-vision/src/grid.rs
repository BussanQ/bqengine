// SPDX-License-Identifier: Apache-2.0
// Adapted from incoai/splash 1.9.3, server/images.py and server/videos.py. See THIRD_PARTY_NOTICES.md.
//! Vision processors operate on whole spatial merge cells.
use super::*;

pub(super) fn qwen(w: u32, h: u32, patches: u32) -> Result<(u32, u32)> {
    ensure!(
        w.max(h) as u64 <= 200 * w.min(h) as u64,
        "image aspect ratio exceeds 200"
    );
    let (x, y) = (w as f64 / 32., h as f64 / 32.);
    let (mut a, mut b) = (x.round_ties_even() as u32, y.round_ties_even() as u32);
    let cells = patches / 4;
    if a * b > cells {
        let ratio = (cells as f64 / (x * y)).sqrt();
        a = ((x * ratio).floor() as u32).max(1);
        b = ((y * ratio).floor() as u32).max(1);
    } else if a * b < 64 {
        let ratio = (64. / (x * y)).sqrt();
        a = (x * ratio).ceil() as u32;
        b = (y * ratio).ceil() as u32;
    }
    while a * b > cells {
        if b >= a && b > 1 {
            b -= 1;
        } else {
            a -= 1;
        }
    }
    Ok((a * 32, b * 32))
}

pub(super) fn inkling(w: u32, h: u32, patches: u32) -> (u32, u32) {
    let longer = w.max(h) as u64;
    let shorter = w.min(h) as u64;
    let scaled = |v: u64| ((shorter * v + longer / 2) / longer).max(1);
    let (mut lo, mut hi) = (1, longer);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if mid.div_ceil(40) * scaled(mid).div_ceil(40) <= u64::from(patches / 4) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if w >= h {
        (lo as u32, scaled(lo) as u32)
    } else {
        (scaled(lo) as u32, lo as u32)
    }
}

pub(super) fn nearest(w: u32, h: u32, side: u32, cells: u32) -> Result<(u32, u32)> {
    let (mut x, mut y) = (w as f64 / side as f64, h as f64 / side as f64);
    let ratio = x / y;
    if x * y > cells as f64 {
        y = (cells as f64 / ratio).sqrt();
        x = y * ratio;
    }
    let mut choices = vec![];
    for a in [x.floor() as u32, x.ceil() as u32] {
        for b in [y.floor() as u32, y.ceil() as u32] {
            if a > 0 && b > 0 && a as u64 * b as u64 <= cells as u64 {
                choices.push((a, b, (b as f64 / a as f64 - 1. / ratio).abs()));
            }
        }
    }
    let (a, b, _) = choices
        .into_iter()
        .min_by(|a, b| {
            a.2.total_cmp(&b.2)
                .then_with(|| (b.0 * b.1).cmp(&(a.0 * a.1)))
        })
        .context("image too narrow for allowed patch count")?;
    Ok((a * side, b * side))
}

pub(super) fn pixtral(w: u32, h: u32, patches: u32) -> (u32, u32) {
    for cells in (1..=55).rev() {
        let ratio = (cells as f64 * 28. / w.max(h) as f64).min(1.);
        let convert = |v: u32| {
            ((v as f64 * ratio).round_ties_even() as u32)
                .max(1)
                .div_ceil(28)
        };
        let (x, y) = (convert(w), convert(h));
        if x * y <= patches / 4 {
            return (x * 28, y * 28);
        }
    }
    (28, 28)
}

pub(super) fn samples(total: u64, fps: f64, max_frames: usize) -> Result<Vec<u64>> {
    ensure!(
        total > 0
            && total <= 1 << 40
            && fps > 0.
            && fps.is_finite()
            && (2..=600).contains(&max_frames),
        "invalid video track"
    );
    let n = ((total as f64 * 2. / fps) as usize)
        .max(2)
        .min(max_frames)
        .min(total as usize);
    let n = (n / 2 * 2).max(2);
    let end = (total - 1) as f64;
    let step = end / (n - 1) as f64;
    Ok((0..n)
        .map(|i| {
            if i < n / 2 {
                (step * i as f64) as u64
            } else {
                (end - step * (n - 1 - i) as f64) as u64
            }
        })
        .collect())
}
