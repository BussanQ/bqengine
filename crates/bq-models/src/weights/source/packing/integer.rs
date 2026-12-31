// SPDX-License-Identifier: Apache-2.0
// Adapted from Splash 1.9.3 GgufPreparation integer row conversion.
use super::{format, half_at, widen, Checkpoint, Dtype, Entry, Material, Plane};
use anyhow::{ensure, Context, Result};

#[derive(PartialEq, Clone, Copy)]
enum Order {
    Row,
    Gptq,
    Awq,
}

pub(super) struct Integer {
    codes: Entry,
    scales: Entry,
    zeros: Option<Entry>,
    order: Order,
    rows: usize,
    cols: usize,
    bits: usize,
    group: usize,
    groups: usize,
    map: Vec<usize>,
}

const AWQ: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

fn word(data: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(data[4 * index..4 * (index + 1)].try_into().unwrap())
}

impl Integer {
    pub fn load(
        c: &Checkpoint,
        module: &str,
        cols: usize,
        codes: Entry,
        qweight: bool,
    ) -> Result<Material> {
        let key = |name: &str| format!("{module}.{name}");
        let scales = c.entry(&key(if qweight { "scales" } else { "weight_scale" }))?;
        let zeros = c
            .entries
            .get(&key(if qweight {
                "qzeros"
            } else {
                "weight_zero_point"
            }))
            .cloned();
        let idx = c
            .entries
            .get(&key(if qweight { "g_idx" } else { "weight_g_idx" }));
        ensure!(
            cols % 32 == 0 && codes.shape.len() == 2 && scales.shape.len() == 2,
            "invalid matrix shape"
        );
        let order = if !qweight {
            Order::Row
        } else if codes.shape[1] == cols {
            Order::Awq
        } else {
            Order::Gptq
        };
        let (rows, groups) = if qweight {
            (scales.shape[0], scales.shape[1])
        } else {
            (scales.shape[1], scales.shape[0])
        };
        ensure!(
            rows != 0 && groups != 0 && rows % 8 == 0,
            "invalid scale matrix"
        );
        let config = &c.quant;
        let bits = if order == Order::Awq {
            4
        } else {
            codes.shape[qweight as usize] * 32 / cols
        };
        ensure!(matches!(bits, 4 | 8), "invalid integer bit width");
        let per = 32 / bits;
        scales.types(&[Dtype::BF16, Dtype::F16])?;
        codes.verify(
            &match order {
                Order::Row => [cols / per, rows],
                Order::Awq => [rows / per, cols],
                Order::Gptq => [rows, cols / per],
            },
            &[Dtype::I32],
        )?;
        if let Some(z) = &zeros {
            z.verify(
                &if qweight {
                    [rows / per, groups]
                } else {
                    [groups, rows / per]
                },
                &[Dtype::I32],
            )?;
        }
        let scheme = config["config_groups"]
            .as_object()
            .and_then(|groups| {
                groups
                    .values()
                    .map(|g| &g["weights"])
                    .find(|w| w["num_bits"].as_u64() == Some(bits as u64))
            })
            .unwrap_or(config);
        let declared = scheme["group_size"]
            .as_u64()
            .filter(|&v| v > 0)
            .map(|v| cols.min(v as usize));
        let span = declared.unwrap_or_else(|| cols.div_ceil(groups));
        ensure!(
            span % 32 == 0 && cols.div_ceil(span) == groups,
            "invalid group size for {groups} scales"
        );
        let group = [128, 64, 32]
            .into_iter()
            .find(|&x| cols.is_multiple_of(x) && span.is_multiple_of(x))
            .unwrap();
        let symmetric = scheme["symmetric"]
            .as_bool()
            .or_else(|| scheme["sym"].as_bool())
            .unwrap_or(false);
        let zeros = if symmetric { None } else { zeros };
        ensure!(
            order != Order::Awq || zeros.is_some(),
            "AWQ requires zero points"
        );
        let mut map = (0..cols / group)
            .map(|j| j * group / span)
            .collect::<Vec<_>>();
        if let Some(idx) = idx {
            idx.verify(&[cols], &[Dtype::I32])?;
            let raw = idx.bytes(c);
            for (g, v) in map.iter_mut().enumerate() {
                let start = g * group;
                *v = word(raw, start) as usize;
                ensure!(
                    *v < groups && (start + 1..start + group).all(|i| word(raw, i) as usize == *v),
                    "unsupported noncontiguous integer groups"
                );
            }
        }
        let id = format(&format!("zp{bits}g{group}")).context("invalid zero-point format")?;
        Material::new(
            vec![cols, rows],
            id,
            Plane::Integer(Self {
                codes,
                scales,
                zeros,
                order,
                rows,
                cols,
                bits,
                group,
                groups,
                map,
            }),
        )
    }

    pub fn pack(&self, c: &Checkpoint, first: usize, out: &mut [u8]) -> Result<()> {
        let codes = self.codes.bytes(c);
        let scales = self.scales.bytes(c);
        let zeros = self.zeros.as_ref().map(|t| t.bytes(c));
        let (bits, group, rows) = (self.bits, self.group, self.rows);
        let per = 32 / bits;
        let mask = (1u32 << bits) - 1;
        let words = group / per;
        let bytes = 4 * (words + 1);
        let stride = bytes * (self.cols / group);
        for (i, row) in out.chunks_exact_mut(stride).enumerate() {
            let r = first + i;
            let shift = if self.order == Order::Awq {
                4 * AWQ[r % 8]
            } else {
                bits * (r % per)
            };
            for (j, block) in row.chunks_exact_mut(bytes).enumerate() {
                let src = self.map[j];
                let index = if self.order == Order::Row {
                    r * self.groups + src
                } else {
                    src * rows + r
                };
                let scale = widen(half_at(scales, index), self.scales.dtype);
                let zero = match zeros {
                    None => 1 << (bits - 1),
                    Some(z) => {
                        let index = if self.order == Order::Row {
                            r / per * self.groups + src
                        } else {
                            src * (rows / per) + r / per
                        };
                        ((word(z, index) >> shift) & mask) + u32::from(self.order == Order::Gptq)
                    }
                };
                ensure!(scale.is_finite(), "non-finite integer scale");
                block[..4].copy_from_slice(&(scale.to_bits() | zero).to_le_bytes());
                for (k, dst) in block[4..].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let pos = j * words + k;
                    let q = match self.order {
                        Order::Row => word(codes, r * (self.cols / per) + pos),
                        Order::Gptq => word(codes, pos * rows + r),
                        Order::Awq => (0..8).fold(0, |v, col| {
                            v | (((word(codes, (pos * 8 + col) * (rows / 8) + r / 8) >> shift)
                                & 15)
                                << (4 * col))
                        }),
                    };
                    dst.copy_from_slice(&q.to_le_bytes());
                }
            }
        }
        Ok(())
    }
}
