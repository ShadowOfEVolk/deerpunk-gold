//! Shelf atlas packing shared by the albedo and lightmap atlases.
//!
//! Ported (trimmed) from the commented-out reference packer in
//! `src/bsp_lightmap.rs`: first-fit shelf packing with a 1 px
//! edge-replicated border per tile so linear sampling never bleeds into
//! neighbouring tiles.

/// First-fit shelf packer. `alloc` hands out `(x, y)` positions of the
/// tile's first CONTENT pixel (the 1 px border around it is included in
/// the reservation).
pub struct ShelfPacker {
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    shelf_h: u32,
}

impl ShelfPacker {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            x: 0,
            y: 0,
            shelf_h: 0,
        }
    }

    /// Reserve a `w x h` tile; returns its content origin `(x, y)`.
    pub fn alloc(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        let bw = w + 2;
        let bh = h + 2;
        if bw > self.width || bh > self.height {
            return None;
        }
        if self.x + bw > self.width {
            self.y += self.shelf_h;
            self.x = 0;
            self.shelf_h = 0;
        }
        if self.y + bh > self.height {
            return None;
        }
        let ix = self.x + 1;
        let iy = self.y + 1;
        self.x += bw;
        self.shelf_h = self.shelf_h.max(bh);
        Some((ix, iy))
    }
}

/// Blit a `w x h` tile into an RGBA8 atlas at `(x, y)` and replicate its
/// edge texels into the 1 px border around it. `src` holds `3` bytes per
/// texel (RGB) when `rgb` is true, else `4` (RGBA).
pub fn blit_padded(
    atlas: &mut [u8],
    atlas_w: u32,
    atlas_h: u32,
    x: u32,
    y: u32,
    src: &[u8],
    w: u32,
    h: u32,
    rgb: bool,
) {
    let stride: usize = if rgb { 3 } else { 4 };
    let sample = |lx: u32, ly: u32| -> [u8; 4] {
        let i = ((ly * w + lx) as usize) * stride;
        if rgb {
            [src[i], src[i + 1], src[i + 2], 255]
        } else {
            [src[i], src[i + 1], src[i + 2], src[i + 3]]
        }
    };
    for ly in 0..h {
        for lx in 0..w {
            put(atlas, atlas_w, atlas_h, x + lx, y + ly, sample(lx, ly));
        }
    }
    // Horizontal borders (replicate left/right edge column).
    for ly in 0..h {
        put(
            atlas,
            atlas_w,
            atlas_h,
            x.wrapping_sub(1),
            y + ly,
            sample(0, ly),
        );
        put(atlas, atlas_w, atlas_h, x + w, y + ly, sample(w - 1, ly));
    }
    // Vertical borders + corners.
    for lx in 0..w {
        put(
            atlas,
            atlas_w,
            atlas_h,
            x + lx,
            y.wrapping_sub(1),
            sample(lx, 0),
        );
        put(atlas, atlas_w, atlas_h, x + lx, y + h, sample(lx, h - 1));
    }
    put(
        atlas,
        atlas_w,
        atlas_h,
        x.wrapping_sub(1),
        y.wrapping_sub(1),
        sample(0, 0),
    );
    put(
        atlas,
        atlas_w,
        atlas_h,
        x + w,
        y.wrapping_sub(1),
        sample(w - 1, 0),
    );
    put(
        atlas,
        atlas_w,
        atlas_h,
        x.wrapping_sub(1),
        y + h,
        sample(0, h - 1),
    );
    put(atlas, atlas_w, atlas_h, x + w, y + h, sample(w - 1, h - 1));
}

fn put(atlas: &mut [u8], atlas_w: u32, atlas_h: u32, x: u32, y: u32, rgba: [u8; 4]) {
    if x >= atlas_w || y >= atlas_h {
        return;
    }
    let i = ((y * atlas_w + x) as usize) * 4;
    atlas[i..i + 4].copy_from_slice(&rgba);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shelf_packer_pads_tiles() {
        let mut p = ShelfPacker::new(16, 16);
        let (x, y) = p.alloc(4, 4).expect("first tile fits");
        assert_eq!((x, y), (1, 1), "1 px border");
        let (x2, y2) = p.alloc(4, 4).expect("second tile fits beside");
        assert_eq!((x2, y2), (7, 1), "tiles separated by 1 px");
        // 16 wide: two 6-wide reservations leave 4 → third tile wraps.
        let (x3, y3) = p.alloc(4, 4).expect("third tile wraps to next shelf");
        assert_eq!((x3, y3), (1, 7));
    }

    #[test]
    fn blit_replicates_edges() {
        let mut atlas = vec![0u8; 6 * 6 * 4];
        // 2x2 RGB tile: red/green/blue/white
        let src: Vec<u8> = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        blit_padded(&mut atlas, 6, 6, 2, 2, &src, 2, 2, true);
        let px = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * 6 + x) * 4) as usize;
            atlas[i..i + 4].try_into().unwrap()
        };
        assert_eq!(px(2, 2), [255, 0, 0, 255]);
        assert_eq!(px(1, 2), [255, 0, 0, 255], "left border replicates col 0");
        assert_eq!(
            px(1, 3),
            [0, 0, 255, 255],
            "left border replicates col 0 row 1"
        );
        assert_eq!(
            px(4, 3),
            [255, 255, 255, 255],
            "right border replicates col 1"
        );
        assert_eq!(px(2, 1), [255, 0, 0, 255], "top border replicates row 0");
        assert_eq!(px(3, 4), [255, 255, 255, 255], "bottom border");
        assert_eq!(px(1, 1), [255, 0, 0, 255], "corner = top-left texel");
    }
}
