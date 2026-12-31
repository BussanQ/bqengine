// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 model/StepCosts.
//! Price proposals using the measured endpoints of each kernel class.
//! Interior points of routed classes interpolate linearly. Switching from
//! 8 to 16 rows per lane adds a separately measured, nonnegative cost.
use std::collections::BTreeMap;

#[derive(Default)]
pub(in crate::runtime) struct Tables(BTreeMap<usize, Table>);

struct Point {
    rows: usize,
    ms: f64,
    rising: bool,
}

struct Table {
    width: usize,
    narrow: usize,
    premium: f64,
    points: Vec<Point>,
}
impl Table {
    fn last(&self) -> usize {
        self.points.last().unwrap().rows
    }

    fn price(&self, n: usize, cap: usize) -> f64 {
        let i = self
            .points
            .partition_point(|p| p.rows < n)
            .min(self.points.len() - 1);
        let p = &self.points[i];
        let base = if p.rising && n < p.rows {
            let before = &self.points[i - 1];
            before.ms
                + (p.ms - before.ms) * (n - before.rows) as f64 / (p.rows - before.rows) as f64
        } else {
            p.ms
        };
        if n <= self.width {
            return base;
        }
        match (n > self.narrow, cap == 16) {
            (false, true) => base + self.premium,
            (true, false) => base - self.premium,
            _ => base,
        }
    }
}
pub(super) struct Basis<'a> {
    width: usize,
    below: &'a Table,
    above: &'a Table,
    marginal: f64,
}
impl Basis<'_> {
    pub(super) fn price(&self, n: usize, cap: usize) -> f64 {
        let table = if n <= self.below.last().min(self.below.width * cap) {
            self.below
        } else {
            self.above
        };
        table.price(n, cap) + (self.width as f64 - table.width as f64) * self.marginal
    }
    pub(super) fn limit(&self) -> usize {
        self.above.last()
    }
}

impl Tables {
    pub(in crate::runtime) fn seed(
        &mut self,
        width: usize,
        n: usize,
        cap: usize,
        rising: bool,
        ms: f64,
    ) {
        if !ms.is_finite() || ms <= 0. {
            return;
        }
        let table = self.0.entry(width).or_insert_with(|| Table {
            width,
            narrow: (width * 8).min(512),
            premium: 0.,
            points: vec![],
        });
        if cap == 16 && n == table.narrow {
            if let Some(p) = table.points.last().filter(|p| p.rows == n) {
                table.premium = (ms - p.ms).max(0.);
            }
            return;
        }
        debug_assert!(table.points.last().is_none_or(|p| p.rows < n));
        table.points.push(Point {
            rows: n,
            ms,
            rising: rising && !table.points.is_empty(),
        });
    }

    pub(super) fn measured(&self, width: usize, n: usize, cap: usize) -> Option<f64> {
        self.0.get(&width).map(|t| t.price(n, cap))
    }

    pub(super) fn basis(&self, width: usize) -> Option<Basis<'_>> {
        let mut prev = self.0.range(..=width).rev();
        let (_, below) = prev.next()?;
        if below.width == width {
            return Some(Basis {
                width,
                below,
                above: below,
                marginal: 0.,
            });
        }
        let (low, above) = if let Some((_, upper)) = self.0.range(width..).next() {
            (below, upper)
        } else {
            (prev.next()?.1, below)
        };
        if width >= above.last() {
            return None;
        }
        let n = low.narrow;
        let marginal =
            ((above.price(n, 8) - low.price(n, 8)) / (above.width - low.width) as f64).max(0.);
        Some(Basis {
            width,
            below,
            above,
            marginal,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn measured_and_intermediate_widths() {
        let mut tables = Tables::default();
        for width in [2, 4] {
            let add = width as f64;
            for (n, c, rise, ms) in [
                (width, 8, false, 10.),
                (width * 8, 8, true, 24.),
                (width * 8, 16, false, 26.),
                (width * 8 + 1, 16, false, 30.),
                (width * 16, 16, false, 40.),
            ] {
                tables.seed(width, n, c, rise, ms + add);
            }
        }
        let at = tables.basis(2).unwrap();
        assert_eq!(at.price(2, 8), 12.);
        assert_eq!(at.price(9, 8), 19.);
        assert_eq!(at.price(10, 16), 22.);
        assert_eq!(at.price(17, 16), 32.);
        assert_eq!(at.price(20, 16), 42.);
        assert_eq!(at.price(20, 8), 40.);
        let between = tables.basis(3).unwrap();
        assert_eq!(between.price(9, 8), 19.);
        assert_eq!(between.price(32, 8), 28.);
        assert!(tables.basis(64).is_none());
    }
}
