//! One Metal 4 library per translation unit. Loading and pipeline
//! specialization are separate: inspecting model files never opens a device.
use super::{Device, Object, Pipeline};
use crate::{descriptor::Layout, weights::ProjectionFormats};
use anyhow::{anyhow, ensure, Context, Result};
use bq_core::Family;
use objc2::{rc::autoreleasepool, runtime::ProtocolObject};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLCompileOptions, MTLComputePipelineState, MTLDataType, MTLDevice, MTLFunctionConstantValues,
    MTLLanguageVersion, MTLLibrary,
};
use rayon::prelude::*;
use std::{collections::HashMap, ptr::NonNull};

type Library = Object<dyn MTLLibrary>;
pub(super) struct Libraries(HashMap<String, Library>);
const SOURCES: &[(&str, &str)] = include!(concat!(env!("OUT_DIR"), "/sources.rs"));

/// A model cannot change its expert routing or GPU lane geometry at
/// runtime. Avoid compiling code for the other devices and model families.
#[derive(Clone, Copy)]
struct Target {
    shape: Layout,
    quads: bool,
    trellis: bool,
}
impl Target {
    fn needs(self, name: &str) -> bool {
        use Family::*;
        let family = self.shape.family;
        match name {
            "decode/linear_gguf_matrix.metal" => self.quads || self.trellis,
            "prefill/gguf_prefill_trellis.metal" | "shared/trellis_moe.metal" => self.trellis,
            "decode/linear_gguf_matrix_int8.metal"
            | "prefill/gguf_prefill_int8.metal"
            | "shared/moe_int8.metal" => self.quads,
            "decode/linear_gguf_sgmatrix.metal" => !self.quads,
            "shared/moe_gguf.metal" | "shared/moe.metal" => self.shape.experts > 0,
            "shared/token_attention.metal"
            | "shared/token_indexer.metal"
            | "shared/stream_mix.metal"
            | "decode/delta_product.metal"
            | "prefill/delta_product.metal"
            | "prefill/delta_product_alu.metal"
            | "shared/pixtral_vision.metal" => family == Nemo,
            "shared/inkling_vision.metal"
            | "shared/block_residual_mix.metal"
            | "shared/message_gate.metal"
            | "shared/message_gate_matrix.metal"
            | "shared/relative_attention.metal"
            | "shared/short_convolution.metal" => family == Inkling,
            "shared/muse_glimmer_vision.metal" => family == Muse,
            "shared/hyper_connection.metal" => self.shape.hyper() || family == Nemo,
            "shared/block_indexer.metal"
            | "shared/ngram_embedding.metal"
            | "shared/sparse_attention.metal"
            | "prefill/sparse_chunk_attention.metal" => self.shape.hyper(),
            "decode/gdn.metal"
            | "decode/gdn_sg16.metal"
            | "prefill/gdn.metal"
            | "prefill/gdn_blocks.metal"
            | "prefill/gdn_blocks_alu.metal" => family.is_qwen(),
            "prefill/ane_ffn.metal" | "host_step.metal" | "shared/residency.metal" => false,
            _ => true,
        }
    }
    fn expert_source(self, prefix: &str, code: &str) -> String {
        let tile = if self.quads { "QUADS" } else { "PAIRS" };
        let route = match self.shape.family {
            Family::Inkling => "SOFTCAP",
            Family::Nemo => "RELU",
            Family::Flint => "DOUBLE",
            _ => "SINGLE",
        };
        format!(
            "{prefix}#define BQ_MOE_TARGET 1\n#define BQ_{tile} 1\n#define BQ_{route} 1\n{code}"
        )
    }
}

/// Both translation units and specialized functions can be expensive.
/// Limit the number of concurrent compiler jobs and drain Objective-C
/// temporaries on each worker, including when one job fails.
pub(super) fn compile_batch<T: Send, U: Send>(
    jobs: Vec<T>,
    compile: impl Fn(T) -> Result<U> + Send + Sync,
) -> Result<Vec<U>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs.len().min(4))
        .build()?;
    pool.install(|| {
        jobs.into_par_iter()
            .map(|job| autoreleasepool(|_| compile(job)))
            .collect()
    })
}

fn compile(device: &ProtocolObject<dyn MTLDevice>, name: &str, code: &str) -> Result<Library> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version4_0);
    device
        .newLibraryWithSource_options_error(&NSString::from_str(code), Some(&options))
        .map_err(|e| anyhow!("compiling {name}: {e:?}"))
}

/// The suffixes come from the bundled Metal ABI. No checkpoint metadata
/// is interpolated into the source. The full format table remains available
/// to all loaders, repackers and image encoders.
fn entries(formats: &ProjectionFormats) -> String {
    use std::fmt::Write;
    let mut out = String::from("#define BQ_QUANT_ENTRY(K, F, f) BQ_EMIT_##f(K, F, f)\n");
    for (f, &active) in crate::weights::FORMATS.iter().zip(formats) {
        let emit = if active { "K(F, f)" } else { "" };
        writeln!(&mut out, "#define BQ_EMIT_{}(K, F, f) {emit}", f.name).unwrap();
    }
    out
}

impl Libraries {
    pub(super) fn load(
        device: &Device,
        shape: Option<(Layout, bool)>,
        quads: bool,
        formats: Option<&ProjectionFormats>,
    ) -> Result<Self> {
        let prefix = formats.map(entries).unwrap_or_default();
        let target = shape.map(|(shape, trellis)| Target {
            shape,
            quads,
            trellis,
        });
        let mut sources = SOURCES
            .iter()
            .copied()
            .filter(|(name, _)| target.is_none_or(|t| t.needs(name)))
            .collect::<Vec<_>>();
        // Start long-running compile jobs first, so that they can run
        // alongside each other and the shorter translation units.
        sources.sort_by_key(|(name, _)| match *name {
            "shared/moe_gguf.metal" => 0,
            "shared/gguf_linear.metal" => 1,
            "decode/linear_gguf_matrix.metal" | "decode/linear_gguf_sgmatrix.metal" => 2,
            "shared/relative_attention.metal" => 3,
            _ => 4,
        });
        let libs = compile_batch(sources, |(name, code)| match (name, target) {
            ("shared/moe_gguf.metal", Some(t)) => {
                compile(device, name, &t.expert_source(&prefix, code))
            }
            ("shared/gguf_linear.metal" | "decode/linear_gguf_sgmatrix.metal", _)
                if !prefix.is_empty() =>
            {
                compile(device, name, &format!("{prefix}{code}"))
            }
            _ => compile(device, name, code),
        })?;
        let mut table = HashMap::new();
        for lib in libs {
            for name in lib.functionNames().iter() {
                ensure!(
                    table.insert(name.to_string(), lib.clone()).is_none(),
                    "duplicate Metal kernel {name}"
                );
            }
        }
        Ok(Self(table))
    }

    pub(super) fn specialize(
        &self,
        device: &Device,
        name: &str,
        constants: &[u32],
    ) -> Result<Pipeline> {
        let library = self
            .0
            .get(name)
            .with_context(|| format!("missing Metal library for {name}"))?;
        let key = NSString::from_str(name);
        let function = if constants.is_empty() {
            library
                .newFunctionWithName(&key)
                .with_context(|| format!("missing kernel {name}"))?
        } else {
            let values = MTLFunctionConstantValues::new();
            // SAFETY: Metal copies the specified number of u32 values.
            unsafe {
                values.setConstantValues_type_withRange(
                    NonNull::from(&constants[0]).cast(),
                    MTLDataType::UInt,
                    NSRange::new(0, constants.len()),
                )
            };
            library
                .newFunctionWithName_constantValues_error(&key, &values)
                .map_err(|e| anyhow!("specializing {name} {constants:?}: {e:?}"))?
        };
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| anyhow!("creating {name} {constants:?}: {e:?}"))?;
        ensure!(
            pipeline.threadExecutionWidth() == 32,
            "invalid SIMD width for {name}"
        );
        Ok(pipeline)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn projection_library_only_instantiates_planned_formats() -> Result<()> {
        let device = objc2_metal::MTLCreateSystemDefaultDevice().context("no Metal device")?;
        let shape = Layout::for_family(Family::Qwen4);
        let formats =
            std::array::from_fn(|i| matches!(crate::weights::FORMATS[i].name, "af4g64" | "q80"));
        let libraries = Libraries::load(&device, Some((shape, false)), false, Some(&formats))?;
        for name in ["gguf_decode_sg_q80_l1", "gguf_decode_sg_af4g64_l1"] {
            libraries.specialize(&device, name, &[0; 5])?;
        }
        assert!(!libraries.0.contains_key("gguf_decode_sg_q4k_l1"));
        // Embedding formats are independent of projection formats.
        assert!(libraries.0.contains_key("gguf_embed_iq4xs"));
        Ok(())
    }

    #[test]
    fn embedded_metal_compiles_without_weights() -> Result<()> {
        let device = objc2_metal::MTLCreateSystemDefaultDevice().context("no Metal device")?;
        let libraries = Libraries::load(&device, None, false, None)?;
        assert!(libraries.0.len() > 100);
        for name in [
            "gguf_repack",
            "draft_verify_rows",
            "relative_attention_bf16_store",
            "hyper_connection_init_f32",
            "verify_gdn_fused_table16_vh32_f32",
        ] {
            libraries.specialize(&device, name, &[])?;
        }
        libraries.specialize(&device, "gguf_decode_sg_q80_l1", &[0; 5])?;
        assert!(libraries.0.contains_key("gguf_decode_sg_q4k_l1"));
        Ok(())
    }
}
