use super::*;
use bq_core::{Media, Message, Role};
fn fixture(kind: MediaKind, data: Vec<u8>) -> Request {
    Request::chat(vec![Message {
        role: Role::User,
        parts: vec![Part::Media(Media {
            kind,
            data: data.into(),
        })],
    }])
}
fn prompt(ids: Vec<u32>) -> Rendered {
    Rendered {
        ids,
        head: 0,
        tail: 0,
        thinking: false,
    }
}

#[test]
fn image_formats_and_patch_limits() {
    let image = DynamicImage::ImageRgba8(RgbaImage::from_pixel(
        101,
        53,
        image::Rgba([100, 20, 10, 0]),
    ));
    let mut png = Cursor::new(vec![]);
    image.write_to(&mut png, ImageFormat::Png).unwrap();
    for family in Family::ALL {
        let mut r = fixture(MediaKind::Image, png.get_ref().clone());
        let media = Prepared::from_request(
            &mut r,
            family,
            true,
            Limits {
                patches: 128,
                ..Default::default()
            },
        );
        if family == Family::Flint {
            assert!(media.is_err());
            continue;
        }
        let media = media.unwrap();
        let f = &media.images[0];
        assert!(f.span.w * f.span.h <= 128 && f.span.w % 2 == 0 && f.span.h % 2 == 0);
        match family {
            Family::Inkling => {
                assert_eq!(f.span.content_w, 101);
                assert_eq!(f.pixels[0], 204);
                assert_eq!(f.pixels[24], 153);
                assert_eq!(*f.pixels.last().unwrap(), 0);
            }
            Family::Muse => assert_eq!(f.pixels[0], 100),
            _ => assert_eq!(f.pixels[0], 255),
        }
    }
    let mut bad = fixture(MediaKind::Image, vec![0; 512]);
    assert!(Prepared::from_request(&mut bad, Family::Qwen4, true, Limits::default()).is_err());
    let mut tiny = fixture(MediaKind::Image, png.into_inner());
    assert!(Prepared::from_request(
        &mut tiny,
        Family::Qwen4,
        true,
        Limits {
            rgb_bytes: 100,
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn spatial_rows_and_digest() {
    let f = Frame::new(4, 6, 0, 0, 1, 1, vec![1; 4 * 6 * 14 * 14 * 3]);
    let g = Frame::new(4, 6, 0, 0, 1, 1, vec![2; 4 * 6 * 14 * 14 * 3]);
    assert_ne!(f.span.lo, g.span.lo);
    let media = Prepared {
        images: vec![f],
        videos: vec![],
    };
    let mut p = prompt(vec![1, 7, 2]);
    let data = media
        .expand(
            &mut p,
            Family::Nemo,
            |s| {
                Ok(match s {
                    "[IMG]" => 7,
                    "[IMG_BREAK]" => 8,
                    "[IMG_END]" => 9,
                    _ => unreachable!(),
                })
            },
            |_| unreachable!(),
        )
        .unwrap();
    assert_eq!(p.ids, vec![1, 7, 7, 8, 7, 7, 8, 7, 7, 9, 2]);
    assert_eq!(data.spans[0].offset, 1);
    assert_eq!(data.spans[0].tokens, 8);
    let media = Prepared {
        images: vec![g],
        videos: vec![],
    };
    assert!(media
        .expand(
            &mut prompt(vec![0]),
            Family::Inkling,
            |_| Ok(123),
            |_| unreachable!()
        )
        .is_err());
}

#[test]
fn frame_sampling_is_paired_and_bounded() {
    assert_eq!(grid::samples(1, 25., 600).unwrap(), vec![0, 0]);
    assert_eq!(grid::samples(48, 24., 600).unwrap(), vec![0, 15, 31, 47]);
    assert_eq!(grid::samples(4096, 5., 600).unwrap().len(), 600);
    assert!(grid::samples(0, 0., 1).is_err());
    assert_eq!(grid::nearest(112, 56, 56, 256).unwrap(), (112, 56));
    assert!(grid::qwen(5555, 1, 4).is_err());
}

#[cfg(target_os = "macos")]
#[test]
fn renders_text_and_page_bitmap_with_pdfkit() {
    use std::fmt::Write;
    let mut data = String::from("%PDF-1.4\n");
    let body = "1 0 0 rg 4 4 48 18 re f BT /F1 12 Tf 10 40 Td (hello) Tj ET\n";
    let mut offsets = vec![];
    for (i,obj) in [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 70] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        &format!("<< /Length {} >>\nstream\n{body}endstream",body.len()),
    ].iter().enumerate(){
        offsets.push(data.len());writeln!(data,"{} 0 obj\n{obj}\nendobj",i+1).unwrap();
    }
    let xref = data.len();
    data.push_str("xref\n0 6\n0000000000 65535 f \n");
    for pos in offsets {
        writeln!(data, "{pos:010} 00000 n ").unwrap();
    }
    writeln!(
        data,
        "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    )
    .unwrap();
    let mut r = fixture(MediaKind::Pdf, data.into_bytes());
    let media = Prepared::from_request(&mut r, Family::Inkling, true, Limits::default()).unwrap();
    let Input::Chat(msgs) = r.input else { panic!() };
    assert!(
        matches!(&msgs[0].parts[..],[Part::Text(s),Part::Media(m)] if s.contains("hello") && m.kind==MediaKind::Image)
    );
    let page = &media.images[0];
    assert_eq!((page.span.content_w, page.span.content_h), (200, 140));
    assert!(page
        .pixels
        .as_chunks::<3>()
        .0
        .iter()
        .any(|c| c[0] > 230 && c[1] < 20 && c[2] < 20));
}

// A two-sample Motion JPEG QuickTime container, all data generated locally.
#[cfg(target_os = "macos")]
fn movie() -> Vec<u8> {
    fn atom(tag: &[u8; 4], b: &[u8]) -> Vec<u8> {
        [&((b.len() + 8) as u32).to_be_bytes()[..], tag, b].concat()
    }
    fn ints(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|n| n.to_be_bytes()).collect()
    }
    let matrix = ints(&[65536, 0, 0, 0, 65536, 0, 0, 0, 0x40000000]);
    let ftyp = atom(b"ftyp", b"qt  \0\0\0\0qt  ");
    let mut samples = vec![];
    for color in [[200, 0, 0], [0, 200, 0]] {
        let frame = RgbImage::from_pixel(112, 56, image::Rgb(color));
        let mut jpeg = Cursor::new(vec![]);
        frame.write_to(&mut jpeg, ImageFormat::Jpeg).unwrap();
        samples.push(jpeg.into_inner());
    }
    let mdat = atom(b"mdat", &samples.concat());
    let mvhd = atom(
        b"mvhd",
        &[
            ints(&[0, 0, 0, 2, 2, 65536, 1 << 24, 0, 0, 0]),
            matrix.clone(),
            ints(&[0, 0, 0, 0, 0, 0, 2]),
        ]
        .concat(),
    );
    let tkhd = atom(
        b"tkhd",
        &[
            ints(&[7, 0, 0, 1, 0, 2, 0, 0, 0, 0]),
            matrix,
            ints(&[112 << 16, 56 << 16]),
        ]
        .concat(),
    );
    let mdhd = atom(b"mdhd", &ints(&[0, 0, 0, 2, 2, 0]));
    let hdlr = atom(
        b"hdlr",
        &[ints(&[0, 0]), b"vide".to_vec(), vec![0; 13]].concat(),
    );
    let vmhd = atom(b"vmhd", &ints(&[1, 0, 0]));
    let dinf = atom(
        b"dinf",
        &atom(
            b"dref",
            &[ints(&[0, 1]), atom(b"url ", &ints(&[1]))].concat(),
        ),
    );
    let jpeg = atom(
        b"jpeg",
        &[
            ints(&[0, 1, 0, 0, 0, 0, (112 << 16) | 56, 72 << 16, 72 << 16, 0]),
            vec![0, 1],
            vec![0; 32],
            vec![0, 24, 255, 255],
        ]
        .concat(),
    );
    let stsd = atom(b"stsd", &[ints(&[0, 1]), jpeg].concat());
    let stts = atom(b"stts", &ints(&[0, 1, 2, 1]));
    let stsc = atom(b"stsc", &ints(&[0, 1, 1, 2, 1]));
    let stsz = atom(
        b"stsz",
        &ints(&[0, 0, 2, samples[0].len() as u32, samples[1].len() as u32]),
    );
    let stco = atom(b"stco", &ints(&[0, 1, (ftyp.len() + 8) as u32]));
    let stbl = atom(b"stbl", &[stsd, stts, stsc, stsz, stco].concat());
    let minf = atom(b"minf", &[vmhd, dinf, stbl].concat());
    let mdia = atom(b"mdia", &[mdhd, hdlr, minf].concat());
    let trak = atom(b"trak", &[tkhd, mdia].concat());
    let moov = atom(b"moov", &[mvhd, trak].concat());
    [ftyp, mdat, moov].concat()
}

#[cfg(target_os = "macos")]
#[test]
fn avfoundation_temporal_group_and_prompt() {
    let mut r = fixture(MediaKind::Video, movie());
    let media = Prepared::from_request(&mut r, Family::Muse, true, Limits::default()).unwrap();
    assert_eq!(media.videos[0].len(), 1);
    let mut p = prompt(vec![1, 3, 2]);
    let out = media
        .expand(
            &mut p,
            Family::Muse,
            |t| {
                Ok(match t {
                    "<|patch|>" => 7,
                    "<|video|>" => 3,
                    "<|vid_start|>" => 4,
                    "<|vid_end|>" => 5,
                    _ => unreachable!(),
                })
            },
            |s| {
                assert_eq!(s, "Time: 0.0s");
                Ok(vec![8])
            },
        )
        .unwrap();
    assert_eq!(p.ids, vec![1, 4, 8, 3, 3, 5, 2]);
    assert_eq!(out.spans[0].offset, 3);
    assert_eq!(out.spans[0].frames, 2);
    assert_eq!(out.pixels.len(), 2 * 112 * 56 * 3);
    assert!(out.pixels[0] > 150 && out.pixels[112 * 56 * 3 + 1] > 150);
}
