//! BSP30 extension directory: aligned BSPX header, name-first entries, absolute offsets.
use std::ops::Range;

const HEADER: usize = 4 + 15 * 8;
const ENTRY: usize = 32;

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
    let mut end = HEADER;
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
    if entries.len() > 4096 || tail.len() > i32::MAX as usize - total {
        return Err("BSPX too large".into());
    }
    let mut out = Vec::with_capacity(total + tail.len());
    out.extend_from_slice(&bsp[..dir.start.min(bsp.len())]);
    out.resize(dir.start, 0);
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
    out.extend_from_slice(tail);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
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
