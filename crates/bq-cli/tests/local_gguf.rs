use std::fs::{self, OpenOptions};
use std::io::Write;
use std::process::{Command, Output};

use anyhow::{ensure, Result};

// An independent GGUF v3 fixture: one [256, 2, 2] expert stack, default alignment.
fn expert_stack() -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes()); // tensors
    bytes.extend(0u64.to_le_bytes()); // metadata entries
    bytes.extend(1u64.to_le_bytes());
    bytes.push(b'w');
    bytes.extend(3u32.to_le_bytes());
    for dim in [256u64, 2, 2] {
        bytes.extend(dim.to_le_bytes());
    }
    bytes.extend(12u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.resize(96, 0);
    for row in 0..4 {
        let mut block = [0u8; 144];
        // Expert 0 has NaN factors: inadvertently benchmarking it must fail validation.
        block[1] = if row < 2 { 0x7e } else { 0x3c };
        block[4] = 1;
        block[16] = row + 1;
        bytes.extend(block);
    }
    bytes
}

fn stdout(output: Output) -> Result<String> {
    ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?)
}

#[test]
fn reads_an_expert_from_a_local_file() -> Result<()> {
    let path = std::env::temp_dir().join(format!("bqengine-test-{}.gguf", std::process::id()));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)?;
    file.write_all(&expert_stack())?;
    drop(file);
    let cli = env!("CARGO_BIN_EXE_bqengine");
    let inspect = Command::new(cli).arg("inspect").arg(&path).output();
    #[cfg(target_os = "macos")]
    let bench = Command::new(cli)
        .args(["bench", "--model"])
        .arg(&path)
        .args(["--tensor", "w", "--expert", "1"])
        .output();
    fs::remove_file(path)?;
    let listing = stdout(inspect?)?;
    assert!(listing.contains("Q4_K\t[256, 2, 2]\tw"), "{listing}");
    #[cfg(target_os = "macos")]
    {
        let report = stdout(bench?)?;
        assert!(
            report.contains("rows=2  cols=256  warmup=3  runs=10"),
            "{report}"
        );
        assert!(report.contains("max_abs_error=0.000000e0"), "{report}");
        assert!(report.contains("p95="), "{report}");
    }
    Ok(())
}
