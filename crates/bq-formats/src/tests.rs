use super::*;

fn string(out: &mut Vec<u8>, value: &str) {
    out.extend((value.len() as u64).to_le_bytes());
    out.extend(value.as_bytes());
}

fn fixture(tensors: &[(&str, &[u64], u32, u64)], payload_len: usize) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend(3u64.to_le_bytes());
    string(&mut out, "tokenizer.ggml.tokens");
    out.extend(9u32.to_le_bytes());
    out.extend(8u32.to_le_bytes());
    out.extend(2u64.to_le_bytes());
    string(&mut out, "hello");
    string(&mut out, "世界");
    string(&mut out, "general.alignment");
    out.extend(4u32.to_le_bytes());
    out.extend(64u32.to_le_bytes());
    string(&mut out, "general.architecture");
    out.extend(8u32.to_le_bytes());
    string(&mut out, "test");
    for &(name, dims, kind, offset) in tensors {
        string(&mut out, name);
        out.extend((dims.len() as u32).to_le_bytes());
        for dim in dims {
            out.extend(dim.to_le_bytes());
        }
        out.extend(kind.to_le_bytes());
        out.extend(offset.to_le_bytes());
    }
    out.resize(out.len().next_multiple_of(64), 0);
    out.extend((0..payload_len).map(|i| i as u8));
    out
}

#[test]
fn mixed_types_nonstandard_alignment_and_expert_slices() {
    let data = fixture(
        &[("w", &[256, 2, 3], 12, 64), ("norm", &[16], 0, 0)],
        64 + 864,
    );
    let file = Gguf::parse(&data).unwrap();
    assert_eq!(file.architecture.as_deref(), Some("test"));
    assert_eq!(file.tensors().len(), 2);
    let w = file.q4_k_matrix("w", Some(2)).unwrap();
    assert_eq!((w.rows(), w.cols()), (2, 256));
    assert_eq!(w.bytes(), &data[data.len() - 288..]);
    assert!(file.q4_k_matrix("w", None).is_err());
    assert!(file.q4_k_matrix("w", Some(3)).is_err());
    assert!(file.q4_k_matrix("norm", None).is_err());
    assert!(file.q4_k_matrix("missing", None).is_err());
}

#[test]
fn rejects_every_truncation_of_a_minimal_matrix() {
    let data = fixture(&[("w", &[256, 1], 12, 0)], 144);
    for n in 0..data.len() {
        assert!(
            Gguf::parse(&data[..n]).is_err(),
            "accepted prefix of {n} bytes"
        );
    }
    let file = Gguf::parse(data).unwrap();
    assert_eq!(file.q4_k_matrix("w", None).unwrap().bytes().len(), 144);
    assert!(file.q4_k_matrix("w", Some(0)).is_err());
}

#[test]
fn rejects_invalid_or_ambiguous_directories() {
    let overlapping = fixture(&[("a", &[256, 1], 12, 0), ("b", &[256, 1], 12, 128)], 512);
    let duplicate = fixture(&[("a", &[256, 1], 12, 0), ("a", &[256, 1], 12, 192)], 512);
    let misaligned = fixture(&[("a", &[256, 1], 12, 32)], 512);
    let overflow = fixture(&[("a", &[256, u64::MAX, 2], 12, 0)], 512);
    for data in [overlapping, duplicate, misaligned, overflow] {
        assert!(Gguf::parse(data).is_err());
    }
    assert!(Reader(&[]).skip_values(10, usize::MAX, 0).is_err());
    assert!(Reader(&[]).skip_values(13, 1, 0).is_err());
}

#[test]
fn raw_tensor_span_stops_at_the_next_physical_tensor() -> Result<()> {
    // The extended graph can interpret formats not supported by Matrix.
    // The GGUF directory need not list them in file order.
    let data = fixture(
        &[("last", &[16], 0, 256), ("packed", &[256, 1], 999, 64)],
        320,
    );
    let path = std::env::temp_dir().join(format!("bq-span-{}.gguf", std::process::id()));
    let mut file = std::fs::File::create_new(&path)?;
    std::io::Write::write_all(&mut file, &data)?;
    drop(file);
    let weights = Weights::open(&path)?;
    let (tensor, span) = weights.tensor_span("packed")?;
    assert_eq!(tensor.ggml_type, 999);
    assert_eq!(span, &data[data.len() - 256..data.len() - 64]);
    let (mut reader, offset) = weights.tensor_file("packed")?;
    std::io::Seek::seek(&mut reader, std::io::SeekFrom::Start(offset))?;
    let mut direct = [0; 192];
    std::io::Read::read_exact(&mut reader, &mut direct)?;
    assert_eq!(direct, span);
    drop(reader);
    let last = weights.tensor_span("last")?.1;
    assert_eq!(last, &data[data.len() - 64..]);
    assert!(weights.tensor_view_pages("packed", last, 64).is_err());
    assert!(weights.tensor_view_pages("packed", &data, 64).is_err());
    assert!(weights.tensor_view_pages("packed", &span[..0], 64).is_err());
    assert!(weights.tensor_view_pages("packed", span, 4096)?.is_none());
    let view = weights
        .tensor_view_pages("packed", &span[80..144], 64)?
        .unwrap();
    assert_eq!(view.tensor_offset(), 16);
    assert_eq!(view.bytes(), &span[64..192]);
    assert!(weights.tensor_span("missing").is_err());
    drop(view);
    drop(weights);
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
fn mapped_pages_keep_an_unaligned_tensor_alive_and_never_extend_the_file() -> Result<()> {
    let bytes = fixture(&[("w", &[256, 2, 3], 12, 64)], 64 + 864 + 16384);
    let path = std::env::temp_dir().join(format!("bq-pages-{}.gguf", std::process::id()));
    let mut file = std::fs::File::create_new(&path)?;
    std::io::Write::write_all(&mut file, &bytes)?;
    drop(file);
    let weights = Weights::open(&path)?;
    let expected = weights.tensor("w", &[256, 2, 3])?.bytes().to_vec();
    assert!(weights.tensor_pages("w", 0).is_err());
    assert!(weights.tensor_pages("w", 3).is_err());
    assert!(weights.tensor_pages("missing", 4096).is_err());
    assert!(weights.tensor_pages("w", 32768)?.is_none());
    let pages = weights.tensor_pages("w", 4096)?.unwrap();
    let offset = pages.tensor_offset();
    assert!(offset > 0 && offset < 4096);
    assert_eq!(pages.bytes().len(), 4096);
    assert_eq!(pages.bytes().as_ptr().addr() % 4096, 0);
    drop(weights);
    assert_eq!(&pages.bytes()[offset..offset + expected.len()], expected);
    drop(pages);
    std::fs::remove_file(path)?;
    Ok(())
}
