// SPDX-License-Identifier: Apache-2.0
// Based on Splash 1.9.3 StepCosts::CostLine and DecayedSums.
//! File-backed expert cycles depend on the number of rows actually
//! routed. Estimate their incremental time separately for each width
//! and for constrained versus free-text verification.

#[derive(Default)]
pub(super) struct Line {
    weight: f64,
    rows: f64,
    squared: f64,
    time: f64,
    rows_time: f64,
    tokens: f64,
    cycles: u64,
}

fn seed(lanes: usize, rows: usize) -> f64 {
    let knots = [
        [0.60, 0.69, 0.85, 1.0],
        [0.50, 0.58, 0.74, 1.0],
        [0.45, 0.52, 0.70, 1.0],
        [0.40, 0.47, 0.67, 1.0],
    ][lanes.min(4) - 1];
    let k = rows as f64 / lanes as f64;
    let i = if k <= 2. {
        0
    } else if k <= 4. {
        1
    } else {
        2
    };
    knots[i] + (knots[i + 1] - knots[i]) * (k / (1 << i) as f64 - 1.)
}

fn slope(lanes: usize) -> f64 {
    (seed(lanes, 8 * lanes) - seed(lanes, lanes)) / (7 * lanes) as f64
}

impl Line {
    fn fit(&self, lanes: usize) -> Option<(f64, f64)> {
        if self.weight == 0. {
            return None;
        }
        let rows = self.rows / self.weight;
        let ms = self.time / self.weight;
        let spread = (self.squared / self.weight - rows * rows).max(0.);
        let covariance = self.rows_time / self.weight - rows * ms;
        let prior = slope(lanes) * ms / seed(lanes, rows.round() as usize);
        let weight = 5. * (lanes * lanes) as f64;
        let growth =
            ((self.weight * covariance + weight * prior) / (self.weight * spread + weight)).max(0.);
        Some((ms - growth * rows, growth))
    }

    pub(super) fn floor(&self, lanes: usize) -> f32 {
        // Periodic full blocks keep the regression from converging to
        // observations of a single row count.
        if self.cycles % 32 == 31 {
            return 0.;
        }
        match self.fit(lanes) {
            None => (slope(lanes) * lanes as f64 / seed(lanes, lanes)) as f32,
            Some((_, b)) => (b.min(self.time / self.rows) * self.tokens / self.time) as f32,
        }
    }
    pub(super) fn record(&mut self, lanes: usize, rows: usize, tokens: usize, ms: f64) {
        let r = rows as f64;
        let ms = if let Some((a, b)) = self.fit(lanes) {
            ms.min(2. * (a + b * r).max(self.time / self.weight))
        } else {
            ms
        };
        self.cycles += 1;
        self.weight = self.weight * 0.97 + 1.;
        self.rows = self.rows * 0.97 + r;
        self.squared = self.squared * 0.97 + r * r;
        self.time = self.time * 0.97 + ms;
        self.rows_time = self.rows_time * 0.97 + r * ms;
        self.tokens = self.tokens * 0.97 + tokens as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expert_price_explores_and_bounds_stalls() {
        let mut line = Line::default();
        for i in 0..31 {
            assert!((0.0..=1.0).contains(&line.floor(2)));
            let rows = if i % 2 == 0 { 4 } else { 16 };
            line.record(2, rows, 3, 100. + 20. * rows as f64);
        }
        assert_eq!(line.floor(2), 0.);
        line.record(2, 16, 6, 1e8);
        assert!(line.time / line.weight < 500.);
        assert!((0.0..=1.0).contains(&line.floor(2)));
    }
}
