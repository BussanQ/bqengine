fn main() {
    #[cfg(target_os = "macos")]
    {
        if std::env::var("CARGO_CFG_TARGET_OS").unwrap() != "macos" {
            return;
        }
        cxx_build::bridge("src/apple.rs")
            .file("native/Decode.mm")
            .file("native/VideoFrames.mm")
            .std("c++20")
            .flag("-fobjc-arc")
            .flag("-mmacosx-version-min=26.4")
            .compile("bq_media");
        for framework in [
            "Foundation",
            "CoreGraphics",
            "PDFKit",
            "AVFoundation",
            "CoreMedia",
            "CoreVideo",
        ] {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
        println!("cargo:rerun-if-changed=native");
        println!("cargo:rerun-if-changed=src/apple.rs");
    }
}
