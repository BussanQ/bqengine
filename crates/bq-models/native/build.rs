use std::{
    collections::HashSet,
    env,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
};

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

// The system Metal compiler has no include path for our source tree. Each .metal
// stays a distinct translation unit (file-local symbols and function constants).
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
            expand(&Path::new("graph").join(name), included, dst);
        } else {
            writeln!(dst, "{line}").unwrap();
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=graph");
    println!("cargo:rerun-if-changed=Embedded.mm");
    println!("cargo:rerun-if-changed=Embedded.hpp");
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "macos" {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut files = Vec::new();
    sources(Path::new("graph"), &mut files);
    files.sort();
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .include("graph")
        .include(".")
        .include(&out)
        .flag("-fobjc-arc")
        .flag("-mmacosx-version-min=26.4")
        .flag("-fvisibility=hidden")
        .flag("-Wno-overlength-strings")
        .debug(false)
        .file("Embedded.mm");
    let mut table = String::new();
    for file in &files {
        match file.extension().and_then(|e| e.to_str()) {
            Some("mm" | "cpp") => {
                build.file(file);
            }
            Some("metal") => {
                let mut code = String::new();
                expand(file, &mut HashSet::new(), &mut code);
                assert!(!code.contains(")BQMSL\""));
                writeln!(
                    table,
                    "{{\"{}\",R\"BQMSL({code})BQMSL\"}},",
                    file.strip_prefix("graph/metal/kernels").unwrap().display()
                )
                .unwrap();
            }
            _ => {}
        }
    }
    fs::write(out.join("Shaders.inc"), table).unwrap();
    build.compile("bq_graph");
    for framework in ["Foundation", "Metal", "IOKit", "IOSurface"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
