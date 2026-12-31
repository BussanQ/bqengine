//! Build the Rust parameter types and embed self-contained Metal sources.
//! No SDK compiler is invoked at build time. Each .metal file is one library
//! because private symbols and function constants are scoped to that file.
use std::{
    collections::{BTreeMap, HashSet},
    env,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
};

const ROOT: &str = "native/graph";

fn sources(root: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(root).unwrap() {
        let file = entry.unwrap().path();
        if file.is_dir() {
            sources(&file, files)
        } else {
            files.push(file)
        }
    }
}

fn expand(file: &Path, included: &mut HashSet<PathBuf>, dst: &mut String) {
    let src = fs::read_to_string(file).unwrap();
    if src.contains("#pragma once") && !included.insert(file.to_owned()) {
        return;
    }
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed == "#pragma once" {
            continue;
        }
        if let Some(name) = trimmed
            .strip_prefix("#include \"")
            .and_then(|s| s.strip_suffix('"'))
        {
            assert!(name.starts_with("metal/"));
            expand(&Path::new(ROOT).join(name), included, dst);
        } else {
            writeln!(dst, "{line}").unwrap();
        }
    }
}

// The Metal ABI is restricted to fixed-width scalars, arrays and nested
// structures. Pod rejects implicit padding. Unknown field types, dimensions
// and syntax fail the build rather than silently changing buffer offsets.
fn parameters(headers: &str) -> String {
    let mut rust = String::new();
    let mut sizes = BTreeMap::new();
    for line in headers.lines().filter_map(|s| s.strip_prefix("#define ")) {
        if let Some((name, value)) = line.split_once(' ') {
            if let Ok(n) = value.trim().trim_end_matches('u').parse::<usize>() {
                sizes.insert(name, n);
            }
        }
    }
    sizes.insert(
        "SPLASH_ATTENTION_DISPATCH_TILES",
        sizes["SPLASH_PREFILL_TOKEN_BUDGET"] / sizes["SPLASH_ATTENTION_TILE_ROWS"],
    );
    for chunk in headers.split("\nstruct ").skip(1) {
        let (name, body) = chunk.split_once(" {").unwrap();
        // Private implementation details, never passed by the host.
        if matches!(name, "SplashRelativeAttentionRun" | "QuantFormat") {
            continue;
        }
        writeln!(rust,"#[repr(C)] #[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)] pub struct {name} {{").unwrap();
        let (fields, _) = body.split_once("};").unwrap();
        for field in fields
            .split_terminator(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let field = field.strip_prefix("struct ").unwrap_or(field);
            let (ty, names) = field.split_once(' ').unwrap();
            let ty = match ty {
                "uint32_t" => "u32",
                "uint64_t" => "u64",
                "uint16_t" | "half" => "u16",
                "uint8_t" => "u8",
                "float" => "f32",
                other => other,
            };
            for part in names.split(',') {
                let mut parts = part.trim().split('[');
                let member = parts.next().unwrap();
                let mut ty = ty.to_string();
                for dim in parts.rev() {
                    let count: usize = dim
                        .strip_suffix(']')
                        .unwrap()
                        .split('*')
                        .map(|n| {
                            let n = n.trim();
                            n.parse().unwrap_or_else(|_| sizes[n])
                        })
                        .product();
                    ty = format!("[{ty};{count}]");
                }
                writeln!(rust, "pub {member}: {ty},").unwrap();
            }
        }
        writeln!(rust, "}} impl Default for {name} {{ fn default() -> Self {{ bytemuck::Zeroable::zeroed() }} }}").unwrap();
    }
    rust
}

// Read the same plane sizes the GPU repacker uses. The first column may
// contain a macro call (with commas) for formats only the loader produces.
fn formats(headers: &str) -> String {
    let rows = headers
        .split_once("QuantFormat kQuantFormats[GGUF_FMT_COUNT] = {")
        .unwrap()
        .1
        .split_once("};")
        .unwrap()
        .0;
    let mut out = String::from("pub const FORMATS: &[Format] = &[\n");
    for row in rows.lines().map(str::trim).filter(|s| s.starts_with('{')) {
        let mut fields = row
            .trim_end_matches("},")
            .trim_start_matches('{')
            .rsplitn(8, ',')
            .map(str::trim);
        let [name, groups, meta, second, first, bytes, block, kind] =
            std::array::from_fn(|_| fields.next().unwrap());
        let ggml = kind.parse::<u32>().unwrap_or(u32::MAX);
        writeln!(out, "Format {{ name: {name}, ggml: {ggml}, block: {block}, bytes: {bytes}, first: {first}, second: {second}, meta: {meta}, groups: {groups} }},").unwrap();
    }
    out.push_str("];\n");
    out
}

fn main() {
    println!("cargo:rerun-if-changed={ROOT}/metal");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut files = Vec::new();
    sources(&Path::new(ROOT).join("metal"), &mut files);
    files.sort();
    let mut headers = String::new();
    let mut table = String::from("&[\n");
    for file in &files {
        if file.starts_with(Path::new(ROOT).join("metal/abi")) {
            for line in fs::read_to_string(file).unwrap().lines() {
                writeln!(headers, "{}", line.split("//").next().unwrap().trim_end()).unwrap();
            }
        }
        if file.extension().is_some_and(|e| e == "metal") {
            let mut code = String::new();
            expand(file, &mut HashSet::new(), &mut code);
            let name = file
                .strip_prefix(Path::new(ROOT).join("metal/kernels"))
                .unwrap();
            if name == Path::new("shared/gguf_repack.metal") {
                code.push_str("\n#define BQ_REPACK_PARAMS 3\n");
                code.push_str(include_str!("../../kernels/quant/af4g64.metal"));
            }
            let path = out.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, code).unwrap();
            writeln!(table, "({name:?}, include_str!({path:?})),").unwrap();
        }
    }
    table.push_str("]\n");
    fs::write(out.join("sources.rs"), table).unwrap();
    fs::write(out.join("abi.rs"), parameters(&headers)).unwrap();
    fs::write(out.join("formats.rs"), formats(&headers)).unwrap();
}
