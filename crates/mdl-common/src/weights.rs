//! PrimeXT weighted-MDL extensions (`STUDIO_HAS_BONEINFO` / `STUDIO_HAS_BONEWEIGHTS`).
//!
//! Weighted models store, per submodel, one [`Influence`] set per unique
//! vertex and per unique normal (already weighted into model space by the
//! compiler), plus per-bone `poseToBone` matrices in an extended bone-info
//! array. These readers work on the raw `.mdl` bytes so both the static
//! parser and the runtime skinner share one definition of the layout.
//!
//! Layout (verified against PrimeXT `engine/studio.h` and
//! `utils/pxstudiomdl/write.cpp`):
//! * header `flags` @136; bit 30 `STUDIO_HAS_BONEINFO`, bit 31
//!   `STUDIO_HAS_BONEWEIGHTS`.
//! * bone-info array directly after the contiguous 112-byte bone array
//!   (`boneindex + numbones*112`); entry stride 128 bytes, `poseToBone`
//!   3×4 row-major floats first.
//! * `mstudiomodel_t.blendvertinfoindex` @+104 and
//!   `blendnorminfoindex` @+108 (file-absolute), each pointing at
//!   `numverts` / `numnorms` entries of `mstudioboneweight_t` (8 bytes:
//!   `weight[4]` then `bone[4]`). Unused slots carry `bone == 255`,
//!   `weight == 0`; used weight bytes sum to 255 (compiler: `round(w*255)`).

/// Weighting of one vertex or normal onto up to four bones.
///
/// `weights` sums to 1; unused slots have both joint and weight zero
/// (255-sentinel joints from the file are mapped to joint 0 so GPU joint
/// indices stay in range).
#[derive(Clone, Copy, Debug)]
pub struct Influence {
    pub joints: [u8; 4],
    pub weights: [f32; 4],
}

pub const HDR_FLAGS: usize = 136;
const HDR_NUM_BONES: usize = 140;
const HDR_BONE_INDEX: usize = 144;
pub const STUDIO_HAS_BONEINFO: u32 = 1 << 30;
pub const STUDIO_HAS_BONEWEIGHTS: u32 = 1 << 31;
const BONE_SIZE: usize = 112;
const BONEINFO_SIZE: usize = 128; // poseToBone[3][4] + qAlignment + proctype/procindex + quat + reserved
const MODEL_NUM_VERTS: usize = 80;
const MODEL_NUM_NORMS: usize = 92;
const MODEL_BLEND_VERT_INFO: usize = 104;
const MODEL_BLEND_NORM_INFO: usize = 108;

fn u32_at(data: &[u8], off: usize, what: &str) -> Result<u32, String> {
    data.get(off..)
        .and_then(|tail| tail.get(..4))
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| format!("truncated {what} at {off}"))
}

fn flags(data: &[u8]) -> Result<u32, String> {
    u32_at(data, HDR_FLAGS, "header flags")
}

fn bone_count(data: &[u8]) -> Result<usize, String> {
    Ok(u32_at(data, HDR_NUM_BONES, "numbones")? as usize)
}

/// `poseToBone` matrix for one bone (inverse bind), row-major, `v' = M·v`
/// with the translation in column 3.
///
/// `Ok(None)` when the model has no bone-info section (unweighted classic
/// model); the bone's rest pose serves as its bind transform there.
pub fn inverse_bind(data: &[u8], bone: usize) -> Result<Option<[[f32; 4]; 3]>, String> {
    if flags(data)? & STUDIO_HAS_BONEINFO == 0 {
        return Ok(None);
    }
    let num_bones = bone_count(data)?;
    if bone >= num_bones {
        return Err(format!("bone {bone} out of range ({num_bones} bones)"));
    }
    let bone_index = u32_at(data, HDR_BONE_INDEX, "boneindex")? as usize;
    let base = bone_index as u64
        + num_bones as u64 * BONE_SIZE as u64
        + bone as u64 * BONEINFO_SIZE as u64;
    let base = usize::try_from(base).map_err(|_| "bone-info offset overflow")?;
    let span = data
        .get(base..)
        .and_then(|tail| tail.get(..BONEINFO_SIZE))
        .ok_or_else(|| format!("truncated bone-info entry for bone {bone} at {base}"))?;
    let mut m = [[0.0f32; 4]; 3];
    for (r, row) in m.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = f32::from_le_bytes(
                span[(r * 4 + c) * 4..(r * 4 + c) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            if !v.is_finite() {
                return Err(format!("non-finite inverse bind for bone {bone}"));
            }
        }
    }
    Ok(Some(m))
}

/// Per-vertex (or per-normal, `normals = true`) [`Influence`] list for the
/// submodel whose `mstudiomodel_t` sits at the file-absolute `model_offset`.
///
/// `Ok(None)` when the model is not bone-weighted; the caller falls back to
/// the classic per-vertex single-bone arrays. Weights are normalized to sum
/// 1 over the used slots.
pub fn influences(
    data: &[u8],
    model_offset: usize,
    normals: bool,
) -> Result<Option<Vec<Influence>>, String> {
    if flags(data)? & STUDIO_HAS_BONEWEIGHTS == 0 {
        return Ok(None);
    }
    let (count_at, index_at, what) = if normals {
        (MODEL_NUM_NORMS, MODEL_BLEND_NORM_INFO, "normal")
    } else {
        (MODEL_NUM_VERTS, MODEL_BLEND_VERT_INFO, "vertex")
    };
    let model = data.get(model_offset..).ok_or("invalid submodel offset")?;
    let count = u32_at(model, count_at, what)? as usize;
    let index = u32_at(model, index_at, "blend info offset")? as usize;
    if count > 0 && index == 0 {
        return Err(format!("missing blend {what} info"));
    }
    let bones = bone_count(data)?;
    let end = index
        .checked_add(count.checked_mul(8).ok_or("blend info size overflows")?)
        .ok_or("blend info range overflows")?;
    let span = data
        .get(index..end)
        .ok_or_else(|| format!("truncated blend {what} info at {index}..{end}"))?;
    let mut out = Vec::with_capacity(count);
    for (i, entry) in span.chunks_exact(8).enumerate() {
        let weight: [u8; 4] = entry[0..4].try_into().unwrap();
        let bone: [u8; 4] = entry[4..8].try_into().unwrap();
        let sum: u32 = (0..4)
            .filter(|&k| bone[k] != 255)
            .map(|k| u32::from(weight[k]))
            .sum();
        if sum == 0 {
            return Err(format!("blend {what} info entry {i} has no weight"));
        }
        let mut inf = Influence {
            joints: [0; 4],
            weights: [0.0; 4],
        };
        for k in 0..4 {
            // pxstudiomdl writes bone 255 for unused slots (weight 0).
            if weight[k] > 0 {
                if bone[k] == 255 || bone[k] as usize >= bones {
                    return Err(format!("blend {what} {i}: invalid bone {}", bone[k]));
                }
                inf.joints[k] = bone[k];
                inf.weights[k] = weight[k] as f32 / sum as f32;
            }
        }
        out.push(inf);
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: usize = 244 + 2 * (BONE_SIZE + BONEINFO_SIZE);
    const VERTS: usize = MODEL + 112;
    const NORMS: usize = VERTS + 16;

    fn fixture() -> Vec<u8> {
        let mut d = vec![0; NORMS + 8];
        for (off, value) in [
            (HDR_FLAGS, STUDIO_HAS_BONEINFO | STUDIO_HAS_BONEWEIGHTS),
            (HDR_NUM_BONES, 2),
            (HDR_BONE_INDEX, 244),
            (MODEL + MODEL_NUM_VERTS, 2),
            (MODEL + MODEL_NUM_NORMS, 1),
            (MODEL + MODEL_BLEND_VERT_INFO, VERTS as u32),
            (MODEL + MODEL_BLEND_NORM_INFO, NORMS as u32),
        ] {
            d[off..off + 4].copy_from_slice(&value.to_le_bytes());
        }
        let offset = MODEL - BONEINFO_SIZE + 12;
        d[offset..offset + 4].copy_from_slice(&7f32.to_le_bytes());
        d[VERTS..VERTS + 8].copy_from_slice(&[128, 128, 0, 0, 0, 1, 255, 255]);
        d[VERTS + 8..NORMS].copy_from_slice(&[255, 0, 0, 0, 0, 255, 255, 255]);
        d[NORMS..].copy_from_slice(&[255, 0, 0, 0, 1, 255, 255, 255]);
        d
    }

    #[test]
    fn reads_pose_and_normalizes_rounded_weights() {
        let d = fixture();
        assert_eq!(inverse_bind(&d, 1).unwrap().unwrap()[0][3], 7.);
        let v = influences(&d, MODEL, false).unwrap().unwrap();
        assert_eq!(v[0].joints, [0, 1, 0, 0]);
        assert_eq!(v[0].weights, [0.5, 0.5, 0., 0.]);
        assert_eq!(v[1].weights, [1., 0., 0., 0.]);
        assert_eq!(
            influences(&d, MODEL, true).unwrap().unwrap()[0].joints,
            [1, 0, 0, 0]
        );
    }

    #[test]
    fn rejects_invalid_skin_before_upload() {
        let mut d = fixture();
        assert!(inverse_bind(&d, 2).is_err());
        assert!(inverse_bind(&d[..MODEL - 1], 1).is_err());
        assert!(influences(&d[..NORMS + 7], MODEL, true).is_err());
        assert!(influences(&d, usize::MAX, false).is_err());
        d[VERTS + 5] = 2;
        assert!(influences(&d, MODEL, false).is_err());
        d[VERTS..VERTS + 4].fill(0);
        assert!(influences(&d, MODEL, false).is_err());
    }
}
