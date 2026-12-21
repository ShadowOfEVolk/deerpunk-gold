//! BSP30 extension directory: aligned BSPX header, name-first entries, absolute offsets.
use std::ops::Range;

const HEADER: usize = 4 + 15 * 8;
const ENTRY: usize = 32;
const XASH_V4: &[u8; 8] = b"XASH\x04\0\0\0";
const XASH_TABLE: usize = HEADER + XASH_V4.len();
const XASH_END: usize = XASH_TABLE + 12 * 8;

fn int(bytes: &[u8]) -> usize {
    u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize
}

fn span(bytes: &[u8], min: usize, max: usize) -> Result<Range<usize>, String> {
    let start = int(bytes);
    let size = int(&bytes[4..]);
    if start < min || start > max || size > max - start {
        return Err("invalid BSP lump bounds".into());
    }
    Ok(start..start + size)
}

fn valid(name: &str) -> bool {
    (1..=24).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_graphic())
}

struct Directory<'a> {
    start: usize,
    end: usize,
    entries: Vec<(&'a str, Range<usize>)>,
}

fn directory(bsp: &[u8]) -> Result<Directory<'_>, String> {
    if bsp.len() < HEADER || bsp.len() > i32::MAX as usize || int(bsp) != 30 {
        return Err("invalid BSP30 header or size".into());
    }
    let mut end = if bsp.get(HEADER..XASH_TABLE) == Some(XASH_V4) {
        if bsp.len() < XASH_END {
            return Err("truncated XASH directory".into());
        }
        XASH_END
    } else {
        HEADER
    };
    for entry in bsp[4..HEADER].chunks_exact(8) {
        if int(&entry[4..]) != 0 {
            end = end.max(span(entry, HEADER, bsp.len())?.end);
        }
    }
    let start = end.next_multiple_of(4);
    let mut dir = Directory {
        start,
        end: start.min(bsp.len()),
        entries: Vec::new(),
    };
    if bsp.get(start..start + 4) != Some(b"BSPX") {
        return Ok(dir);
    }
    let tail = bsp.get(start + 8..).ok_or("truncated BSPX header")?;
    let count = int(&bsp[start + 4..]);
    if count > tail.len() / ENTRY || count > 4096 {
        return Err("invalid BSPX count".into());
    }
    let payload = start + 8 + count * ENTRY;
    dir.end = payload;
    for entry in tail[..count * ENTRY].chunks_exact(ENTRY) {
        let n = entry[..24].iter().position(|&b| b == 0).unwrap_or(24);
        let name = std::str::from_utf8(&entry[..n]).map_err(|_| "invalid BSPX name")?;
        let range = span(&entry[24..], payload, bsp.len())?;
        if !valid(name)
            || dir
                .entries
                .iter()
                .any(|(other, r)| *other == name || (r.start < range.end && range.start < r.end))
        {
            return Err("invalid, duplicate or overlapping BSPX entry".into());
        }
        dir.end = dir.end.max(range.end);
        dir.entries.push((name, range));
    }
    Ok(dir)
}

pub fn get<'a>(bsp: &'a [u8], name: &str) -> Result<Option<&'a [u8]>, String> {
    Ok(directory(bsp)?
        .entries
        .into_iter()
        .find(|(n, _)| *n == name)
        .map(|(_, r)| &bsp[r]))
}

// PrimeXT can store XASH v4 lumps on either side of the BSPX insertion point.
// Their directory precedes the standard data and stores absolute file offsets.
fn relocate_xash(
    header: &mut [u8],
    old: Range<usize>,
    new_end: usize,
    file_len: usize,
) -> Result<(), String> {
    for lump in header[XASH_TABLE..XASH_END].chunks_exact_mut(8) {
        if int(lump) == 0 && int(&lump[4..]) == 0 {
            continue;
        }
        let range = span(lump, XASH_END, file_len)?;
        if range.start >= old.end {
            let pos = new_end + (range.start - old.end);
            lump[..4].copy_from_slice(&(pos as u32).to_le_bytes());
        } else if range.end > old.start {
            return Err("XASH lump overlaps BSPX directory or payload".into());
        }
    }
    Ok(())
}

/// Replace one extension, retaining the original standard lumps and unrelated trailing bytes.
pub fn put(bsp: &[u8], name: &str, data: &[u8]) -> Result<Vec<u8>, String> {
    if !valid(name) {
        return Err("invalid BSPX name".into());
    }
    let dir = directory(bsp)?;
    let mut entries: Vec<_> = dir.entries.into_iter().map(|(n, r)| (n, &bsp[r])).collect();
    if let Some(entry) = entries.iter_mut().find(|(n, _)| *n == name) {
        entry.1 = data;
    } else {
        entries.push((name, data));
    }
    let header_end = dir.start + 8 + entries.len() * ENTRY;
    let tail = &bsp[dir.end..];
    let total = entries
        .iter()
        .try_fold(header_end, |pos, (_, bytes)| {
            pos.next_multiple_of(4)
                .checked_add(bytes.len())
                .filter(|&x| x <= i32::MAX as usize)
        })
        .ok_or("BSPX payload overflow")?;
    let xash = bsp.get(HEADER..XASH_TABLE) == Some(XASH_V4);
    // Keep the shift a multiple of four even for odd-sized BSPX entries.
    let total = if xash && !tail.is_empty() {
        total + dir.end.wrapping_sub(total) % 4
    } else {
        total
    };
    if entries.len() > 4096 || total > i32::MAX as usize - tail.len() {
        return Err("BSPX too large".into());
    }
    let mut out = Vec::with_capacity(total + tail.len());
    out.extend_from_slice(&bsp[..dir.start.min(bsp.len())]);
    out.resize(dir.start, 0);
    if xash {
        relocate_xash(&mut out, dir.start..dir.end, total, bsp.len())?;
    }
    out.extend_from_slice(b"BSPX");
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    out.resize(header_end, 0);
    for (i, (key, bytes)) in entries.into_iter().enumerate() {
        let pos = out.len().next_multiple_of(4);
        let e = dir.start + 8 + i * ENTRY;
        out[e..e + key.len()].copy_from_slice(key.as_bytes());
        out[e + 24..e + 28].copy_from_slice(&(pos as u32).to_le_bytes());
        out[e + 28..e + 32].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.resize(pos, 0);
        out.extend_from_slice(bytes);
    }
    out.resize(total, 0);
    out.extend_from_slice(tail);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inserting_and_resizing_bspx_preserves_xash_lighting() {
        let mut map = vec![0; XASH_END];
        map[0] = 30;
        map[HEADER..XASH_TABLE].copy_from_slice(b"XASH\x04\0\0\0");
        let before = XASH_TABLE + 8;
        map[before..before + 4].copy_from_slice(&(XASH_END as u32).to_le_bytes());
        map[before + 4] = 4;
        map.extend_from_slice(b"info");
        let standard = map.len() as u32;
        map[4..8].copy_from_slice(&standard.to_le_bytes());
        map[8] = 4;
        map.extend_from_slice(b"base");
        let extra = map.len() as u32;
        map[XASH_TABLE..XASH_TABLE + 4].copy_from_slice(&extra.to_le_bytes());
        map[XASH_TABLE + 4] = 3;
        map.extend_from_slice(&[128, 200, 180]);
        for data in [b"odd".as_slice(), b"longer payload", b"x"] {
            map = put(&map, "AUDIO", data).unwrap();
            assert_eq!(get(&map, "AUDIO").unwrap(), Some(data));
            assert_eq!(int(&map[before..]), XASH_END);
            assert_eq!(&map[XASH_END..XASH_END + 8], b"infobase");
            assert_eq!(int(&map[XASH_TABLE..]) % 4, 0);
            assert_eq!(
                crate::lightmap::extra_deluxe_lump(&map).unwrap(),
                &[128, 200, 180]
            );
            assert_eq!(put(&map, "AUDIO", data).unwrap(), map);
        }
        map[XASH_TABLE..XASH_TABLE + 4].copy_from_slice(&extra.to_le_bytes());
        assert!(put(&map, "AUDIO", b"replacement").is_err());
    }

    #[test]
    fn bspx_aligned_roundtrip_and_bounds() {
        let mut b = vec![0; HEADER + 1];
        b[0] = 30;
        b[4] = HEADER as u8;
        b[8] = 1;
        b[HEADER] = 42;
        assert!(get(&b, "X").unwrap().is_none());
        let mut a = put(&b, "X", b"abc").unwrap();
        assert_eq!(&a[..b.len()], &b);
        assert_eq!(&a[128..137], b"BSPX\x01\0\0\0X");
        assert_eq!(int(&a[160..]), 168);
        a.extend_from_slice(b"tail");
        let mut c = put(&a, "Y", b"xyz").unwrap();
        assert!(c.ends_with(b"tail"));
        assert_eq!(get(&c, "X").unwrap(), Some(&b"abc"[..]));
        assert_eq!(put(&c, "Y", b"xyz").unwrap(), c);
        c[192..196].copy_from_slice(&200u32.to_le_bytes());
        assert!(get(&c, "Y").is_err());
        a[160..164].fill(255);
        assert!(get(&a, "X").is_err());
        assert!(get(&a[..134], "X").is_err());
    }
}
