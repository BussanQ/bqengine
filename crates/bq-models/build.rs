fn main() {
    #[cfg(target_os = "macos")]
    {
        if std::env::var("CARGO_CFG_TARGET_OS").unwrap() != "macos" {
            return;
        }
        for file in ["src/bridge.rs", "bridge", "native/graph"] {
            println!("cargo:rerun-if-changed={file}");
        }
        cxx_build::bridge("src/bridge.rs")
            .include("native/graph")
            .file("bridge/runtime.mm")
            .std("c++20")
            .debug(false)
            .flag("-fobjc-arc")
            .flag("-mmacosx-version-min=26.4")
            .flag("-fvisibility=hidden")
            .compile("bq_model_bridge");
    }
}
