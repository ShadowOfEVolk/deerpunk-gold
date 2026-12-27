//! GoldSrc-style StudioModel `.mdl` parser (studiomdl version 10).
//!
//! Turns a `.mdl` into [`deerpunk_engine_sdk::engine::resource::mesh::Mesh`] parts plus decoded
//! RGBA textures, for static (bind-pose) props such as the TV and the clock.
//! Mesh vertices are still baked with the bone **rest** pose (no skinning
//! here), but the skeleton and the sequences are parsed out alongside:
//! [`StudioModelData::bones`] carries the rest pose and
//! [`StudioModelData::sequences`] the RLE-decompressed per-frame animation
//! keys, which the game feeds into the engine's `v1:anim:*` bind pose / clip
//! builders.
//!
//! Format notes (verified byte-by-byte against every `.mdl` in `gamedir`,
//! 95 files, both classic studiomdl and `pxstudiomdl` output):
//!
//! * 244-byte `studiohdr_t` header, magic `IDST`, version 10. `pxstudiomdl`
//!   files pad the header (e.g. `boneindex` 308 > 244); all sections are
//!   reached through the header index fields, so the padding is skipped.
//! * Textures are embedded: per texture 8-bit palettized `width × height`
//!   bytes (rows stored **top-first**) followed by a 256-entry RGB palette
//!   (not BGR). The texture `index` field is an absolute file offset.
//! * `mstudiobone_t` is 112 bytes; `mstudiobodyparts_t` 76; `mstudiotexture_t`
//!   80; `mstudiomodel_t` **112** with a 64-byte name field (fields: type,
//!   boundingradius, nummesh, meshindex, numverts, vertinfoindex, vertindex,
//!   numnorms, norminfoindex, normindex, …). `mstudiomesh_t` is 20 bytes:
//!   `numtris, triindex, skinref, numnorms, flags`.
//! * Triangles are a GoldSrc command stream of `i16`: count (negative = fan,
//!   positive = strip, 0 = end), then `|count| × (vertex, normal, s, t)`
//!   `i16` quads. Strip→list conversion must alternate the vertex order;
//!   the native winding is clockwise-front, flipped here to the CCW the
//!   deerpunk renderer culls against.
//! * `s`/`t` are pixel units of the assigned texture; UVs are normalized as
//!   `s / width`, `t / height` (no V flip: `t = 0` is the top texture row).
//!   Exception: a texture flagged `STUDIO_NF_UV_COORDS` (Xash3D extension)
//!   stores `s`/`t` as IEEE half floats already normalized to 0..1 — the
//!   engine uses them verbatim (`HalfToFloat`, no texture-size division).

use std::path::Path;

use deerpunk_engine_sdk::engine::resource::mesh::Mesh;

/// Embedded model texture, decoded to RGBA8 (sRGB), rows top-first.
#[derive(Clone, Debug)]
pub struct StudioTexture {
    pub name: String,
    /// Raw `mstudiotexture_t.flags` (e.g. [`STUDIO_NF_ADDITIVE`]).
    pub flags: u32,
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` bytes, row-major from the top row.
    pub rgba: Vec<u8>,
}

/// One renderable part of a resolved model: a merged mesh bound to a texture.
#[derive(Clone, Debug)]
pub struct StudioPart {
    /// Index into [`StudioModelData::textures`].
    pub texture_index: usize,
    pub mesh: Mesh,
}

/// A raw (unresolved) mesh: one `mstudiomesh_t` of one submodel, with
/// vertices baked into the game's static model space. UVs are normalized
/// against the default (first) skin family.
#[derive(Clone, Debug)]
pub struct StudioPartRaw {
    pub bodypart_index: usize,
    /// Variant (submodel) index within the bodypart.
    pub model_index: usize,
    /// Index into a skin-family row; resolved through [`StudioModelData::skins`].
    pub skinref: usize,
    /// UVs are pre-normalized half floats when true.
    pub half_uv: bool,
    pub mesh: Mesh,
}

/// Bodygroup: `nummodels` variants selectable through the `body` integer.
#[derive(Clone, Debug)]
pub struct StudioBodypart {
    pub name: String,
    /// Body-integer weight of this group (`body / base` picks the variant).
    pub base: u32,
    pub nummodels: u32,
}

/// Parts of one resolved (body, skin) combination.
#[derive(Clone, Debug)]
pub struct StudioResolved {
    /// Meshes sharing a resolved texture are merged into a single part.
    pub parts: Vec<StudioPart>,
}

pub mod components;
pub mod sequence_meta;
pub mod weights;

/// One skeleton bone, in MDL order.
#[derive(Clone, Debug, PartialEq)]
pub struct StudioBone {
    pub name: String,
    /// Parent bone index; -1 for roots.
    pub parent: i32,
    /// Rest pose relative to the parent: position xyz, then rotation
    /// (r, p, y) in radians — the `mstudiobone_t.value` fields.
    pub rest: [f32; 6],
}

/// One decompressed key of an animation track.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackKey {
    /// Seconds from the sequence start (`frame / fps`).
    pub time: f32,
    /// Bone-local pos xyz, then rot (r, p, y) radians — component `j` is
    /// `rest[j] + raw × bone.scale[j]` for present tracks, plain `rest[j]`
    /// for absent ones.
    pub value: [f32; 6],
}

/// Animation track of one bone (`tracks[i]` ↔ bone `i`).
///
/// Empty [`Track::keys`] = the bone carries no animation data in this
/// sequence; the caller substitutes the bone's rest pose.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    /// One key per frame, `keys[f].time == f / fps`.
    pub keys: Vec<TrackKey>,
}

/// One studio sequence, decompressed to per-frame keys (blend 0).
#[derive(Clone, Debug)]
pub struct StudioSequence {
    pub label: String,
    pub fps: f32,
    /// `mstudioseqdesc_t.flags & STUDIO_LOOPING (1)`.
    pub looping: bool,
    /// Frame count the RLE data covers; non-empty tracks carry this many keys.
    pub frames: u32,
    /// Per-bone tracks in MDL order; bones without data have empty tracks.
    pub tracks: Vec<Track>,
}

/// Parsed StudioModel.
#[derive(Clone, Debug)]
pub struct StudioModelData {
    pub textures: Vec<StudioTexture>,
    pub parts: Vec<StudioPartRaw>,
    pub bodyparts: Vec<StudioBodypart>,
    /// Skin-family remap rows (`numskinfamilies × numskinref` texture indices).
    pub skins: Vec<Vec<u16>>,
    /// True when the file carries PrimeXT bone weights
    /// (`STUDIO_HAS_BONEWEIGHTS`); its vertex positions and normals are
    /// then already compiled into model space.
    pub weighted: bool,
    /// Skeleton in MDL order.
    pub bones: Vec<StudioBone>,
    /// Sequences in MDL order.
    pub sequences: Vec<StudioSequence>,
}

/// Verified byte layout of the animation sections (evidence: `standfan.mdl`,
/// plus the whole 95-file `gamedir` corpus, which walks clean under these
/// rules; all offsets are little-endian).
///
/// * Header: `numseq` @164, `seqindex` @168 (`numbones` @140 / `boneindex`
///   @144 were already in use).
/// * `mstudiobone_t` (112 B): `name[32]` @0, `parent` @32, rest `value[6]`
///   @64, anim `scale[6]` @88 (i16 key → world units factor).
/// * `mstudioseqdesc_t` (176 B): `label[32]` @0, `fps` @32, `flags` @36
///   (bit 0 = looping), `numframes` @56, `numblends` @120, `animindex` @124.
///   Unlike most seqdesc indexes, `animindex` is **file-absolute** for the
///   local seq group 0 (GoldSrc: `(byte*)studiohdr + animindex`).
/// * Anim table at `animindex`: `numblends × numbones` entries of
///   `mstudioanim_t` (12 B = six u16 track offsets, blend-major). An offset
///   is relative to the entry's own address; 0 = component absent (use the
///   bone rest value).
/// * Track stream: RLE blocks. A block is one header short — low byte
///   `valid`, high byte `total` — followed by `valid` i16 values, and it
///   covers `total` frames: the first `valid` explicitly, the rest holding
///   the block's last explicit value (GoldSrc blends into the next block's
///   first explicit value only across the block's final frame interval,
///   which key interpolation on the playback side reproduces). Stride to
///   the next block is `valid + 1` shorts — **no padding** (standfan seq 1:
///   the whole RLE region 1592..2184 is exactly 592 B). Decoded value =
///   `rest[j] + raw × scale[j]`. `valid == 0` marks a constant block whose
///   value is the header short itself re-read as i16 (GoldSrc engine quirk);
///   `pxstudiomdl` encodes constants as `{1, N}` + one explicit value.
/// * standfan.mdl evidence: hitboxes (8 × 32 B) end at 1396 = seq 0
///   `animindex`; tables at 1396/1496/2184/2932/3684/4756/5936; seq 1's RLE
///   region 1592..2184 = 592 B (fan 4 B + blades 184+216+184 B + button
///   4 B); seq 6's RLE ends at 7120 = `seqindex`.
mod offsets {}

// seqdesc fields (stride 176).
const SEQ_LABEL: usize = 0;
const SEQ_FPS: usize = 32;
const SEQ_FLAGS: usize = 36;
const SEQ_NUM_FRAMES: usize = 56;
const SEQ_NUM_BLENDS: usize = 120;
const SEQ_ANIM_INDEX: usize = 124;
const SEQDESC_SIZE: usize = 176;
const ANIM_SIZE: usize = 12; // six u16 track offsets
/// `mstudioseqdesc_t.flags`: looping playback.
const STUDIO_LOOPING: u32 = 1;

/// A single pose can be authored without a clock. Give playback a finite
/// time base without accepting zero-rate animations with multiple frames.
pub fn playback_fps(fps: f32, frames: u32) -> f32 {
    if frames == 1 && fps == 0.0 {
        1.0
    } else {
        fps
    }
}

// studiohdr_t field offsets (bytes).
const HDR_NUM_BONES: usize = 140;
const HDR_BONE_INDEX: usize = 144;
const HDR_NUM_SEQ: usize = 164;
const HDR_SEQ_INDEX: usize = 168;
const HDR_NUM_TEXTURES: usize = 180;
const HDR_TEXTURE_INDEX: usize = 184;
const HDR_NUM_SKIN_REF: usize = 192;
const HDR_NUM_SKIN_FAMILIES: usize = 196;
const HDR_SKIN_INDEX: usize = 200;
const HDR_NUM_BODYPARTS: usize = 204;
const HDR_BODYPART_INDEX: usize = 208;
const HDR_NUM_ATTACHMENTS: usize = 212;
const HDR_ATTACHMENT_INDEX: usize = 216;
const HEADER_SIZE: usize = 244;
const ATTACHMENT_SIZE: usize = 88; // name[32] type bone org[3] vectors[3][3]

const BONE_SIZE: usize = 112; // name[32] parent flags ctrl[6] value[6] scale[6]
const TEXTURE_SIZE: usize = 80; // name[64] flags width height index

/// `mstudiotexture_t.flags` bit 0x0040: masked (cutout) texture. Pixels of
/// palette index 255 decode to transparent instead of opaque.
const STUDIO_NF_MASKED: u32 = 0x0040;

/// `mstudiotexture_t.flags` bit 0x0002: chrome (environment-mapped) texture.
/// GoldSrc derives the face UVs of such parts from the reflected view vector
/// at runtime — the MDL's own tri UVs are junk constants the engine never
/// reads (e.g. every `Chrome_New1` face stores s=0, t=1) — so the client
/// routes these parts to `shaders/studio_chrome.wgsl` instead of the lit
/// path, which would sample one (dark) texel and render the model black.
pub const STUDIO_NF_CHROME: u32 = 0x0002;

/// `mstudiotexture_t.flags` bit 0x0004: fullbright (unlit) texture. The
/// part renders without lighting — the client's embedded material forces
/// the `FULLBRIGHT` shader define (the same variant the `r_fullbright`
/// cvar toggles).
pub const STUDIO_NF_FULLBRIGHT: u32 = 0x0004;

/// `mstudiotexture_t.flags` bit 0x0020: additive-blended texture. The part
/// bound to such a texture renders in the transparent pass with additive
/// blending (`shaders/studio_additive.wgsl` / `studio_skinned_additive.wgsl`).
pub const STUDIO_NF_ADDITIVE: u32 = 0x0020;

/// Xash3D extension (`engine/studio.h`): the mesh's tri stream carries
/// IEEE half-float UVs in 0..1 instead of pixel-unit `s`/`t`.
pub const STUDIO_NF_UV_COORDS: u32 = 1 << 31;

const BODYPART_SIZE: usize = 76; // name[64] nummodels base modelindex
pub const MODEL_SIZE: usize = 112; // name[64] type boundingradius nummesh … normindex …
const MESH_SIZE: usize = 20; // numtris triindex skinref numnorms flags

/// 32-byte legacy basic vertex: position f32×3, normal f32×3, uv f32×2
/// (the `#@vertex position float3, normal float3, uv float2` layout of
/// `shaders/mesh.wgsl`).
const VERTEX_STRIDE: usize = 32;
const UV_OFFSET: usize = 24;

type Matrix3x4 = [[f32; 4]; 3];

/// Local axes for static vertices and normals. Skinned rigs use clip axes.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum StaticBasis {
    Authored,
    ForwardY,
}

impl StaticBasis {
    fn transform(self, [x, y, z]: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Authored => [x, y, z],
            Self::ForwardY => [-y, x, z],
        }
    }
}

/// Parses a `.mdl` file into meshes and textures.
///
/// Errors are human-readable strings prefixed with the file name.
pub fn load(path: impl AsRef<Path>) -> Result<StudioModelData, String> {
    load_in_basis(path, StaticBasis::ForwardY)
}

/// Load bind-pose geometry in an explicit frame, before computing bounds.
pub fn load_in_basis(
    path: impl AsRef<Path>,
    basis: StaticBasis,
) -> Result<StudioModelData, String> {
    let path = path.as_ref();
    let bytes = read_studio(path)?;
    let label = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    parse(&bytes, &label, basis)
}

/// Resolve split Studio v10 files into one address space for both parsers.
/// Only use siblings derived from the model stem, never paths in the file.
pub fn read_studio(path: impl AsRef<Path>) -> Result<Vec<u8>, String> {
    let path = path.as_ref();
    let mut bytes = std::fs::read(path).map_err(|e| format!("studio: {}: {e}", path.display()))?;
    if bytes.len() < HEADER_SIZE || !bytes.starts_with(b"IDST\x0a\0\0\0") {
        return Ok(bytes); // The parser reports unsupported headers.
    }
    let field =
        |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
    let offset = |base: usize, local: usize, len: usize| -> Result<[u8; 4], String> {
        if local >= len || base + local > i32::MAX as usize {
            return Err(format!(
                "{}: invalid sidecar offset {local}",
                path.display()
            ));
        }
        Ok(((base + local) as u32).to_le_bytes())
    };
    let sibling = |suffix: &str| {
        let mut name = path.file_stem().unwrap_or_default().to_owned();
        name.push(suffix);
        path.with_file_name(name)
    };
    if field(&bytes, HDR_NUM_TEXTURES) == 0 && field(&bytes, HDR_NUM_BODYPARTS) != 0 {
        let lower = sibling("t.mdl");
        let tex_path = if lower.is_file() {
            lower
        } else {
            sibling("T.mdl")
        };
        if tex_path.is_file() {
            let mut tex =
                std::fs::read(&tex_path).map_err(|e| format!("{}: {e}", tex_path.display()))?;
            if tex.len() < HEADER_SIZE || !tex.starts_with(b"IDST\x0a\0\0\0") {
                return Err(format!("{}: invalid texture header", tex_path.display()));
            }
            let first = field(&tex, HDR_TEXTURE_INDEX);
            let count = field(&tex, HDR_NUM_TEXTURES);
            if first < HEADER_SIZE || first + count * TEXTURE_SIZE > tex.len() {
                return Err(format!("{}: invalid texture table", tex_path.display()));
            }
            for i in 0..count {
                let at = first + i * TEXTURE_SIZE + 76;
                let absolute = offset(bytes.len(), field(&tex, at), tex.len())?;
                tex[at..at + 4].copy_from_slice(&absolute);
            }
            bytes[HDR_NUM_TEXTURES..HDR_NUM_BODYPARTS]
                .copy_from_slice(&tex[HDR_NUM_TEXTURES..HDR_NUM_BODYPARTS]);
            for at in [HDR_TEXTURE_INDEX, 188, HDR_SKIN_INDEX] {
                let absolute = offset(bytes.len(), field(&tex, at), tex.len())?;
                bytes[at..at + 4].copy_from_slice(&absolute);
            }
            bytes.extend_from_slice(&tex);
        }
    }
    let groups = field(&bytes, 172);
    if groups > 1 {
        let start = field(&bytes, HDR_SEQ_INDEX);
        let count = field(&bytes, HDR_NUM_SEQ);
        if groups > 256 || start < HEADER_SIZE || start + count * SEQDESC_SIZE > bytes.len() {
            return Err(format!("{}: invalid sequence group table", path.display()));
        }
        let mut spans = vec![None; groups];
        for i in 0..count {
            let seq = start + i * SEQDESC_SIZE;
            let group = field(&bytes, seq + 156);
            if group == 0 {
                continue;
            }
            let slot = spans
                .get_mut(group)
                .ok_or_else(|| format!("invalid sequence group {group}"))?;
            let (base, len) = if let Some(span) = *slot {
                span
            } else {
                let file = sibling(&format!("{group:02}.mdl"));
                let data = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
                if !data.starts_with(b"IDSQ\x0a\0\0\0") {
                    return Err(format!("{}: invalid animation group", file.display()));
                }
                let span = (bytes.len(), data.len());
                bytes.extend_from_slice(&data);
                *slot = Some(span);
                span
            };
            let at = seq + SEQ_ANIM_INDEX;
            let absolute = offset(base, field(&bytes, at), len)?;
            bytes[at..at + 4].copy_from_slice(&absolute);
            bytes[seq + 156..seq + 160].fill(0);
        }
        bytes[172..176].copy_from_slice(&1u32.to_le_bytes());
    }
    Ok(bytes)
}
/// Position of one studio attachment in the MDL's coordinate system.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudioAttachment {
    name: [u8; 32],
    pub bone: usize,
    pub origin: [f32; 3],
    pub bind_position: [f32; 3],
}

impl StudioAttachment {
    /// Authored attachment name, excluding the fixed-width field's NUL padding.
    pub fn name(&self) -> Option<&str> {
        let len = self
            .name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.name.len());
        std::str::from_utf8(&self.name[..len]).ok()
    }

    /// Bind position in the basis used by the static meshes returned by `load`.
    pub fn static_model_position(&self) -> [f32; 3] {
        StaticBasis::ForwardY.transform(self.bind_position)
    }
}

/// Read one attachment without decoding animation, meshes or textures.
/// For animated models, transform `origin` by the sampled model-space pose of `bone`.
pub fn read_attachment(data: &[u8], index: usize) -> Result<Option<StudioAttachment>, String> {
    let rd = Rd {
        data,
        label: "MDL attachment",
    };
    rd.span(0, HEADER_SIZE, "studio header")?;
    if &data[..4] != b"IDST" || rd.u32(4)? != 10 {
        return Err(rd.err("expected IDST version 10"));
    }
    let count = rd.u32(HDR_NUM_ATTACHMENTS)? as usize;
    if index >= count {
        return Ok(None);
    }
    let table = rd.span(
        rd.u32(HDR_ATTACHMENT_INDEX)? as usize,
        count
            .checked_mul(ATTACHMENT_SIZE)
            .ok_or_else(|| rd.err("invalid attachment count"))?,
        "attachment table",
    )?;
    let start = index * ATTACHMENT_SIZE;
    let bone = u32::from_le_bytes(table[start + 36..start + 40].try_into().unwrap()) as usize;
    let origin = f32x3(&table[start + 40..start + 52]);
    let count = rd.u32(HDR_NUM_BONES)? as usize;
    if bone >= count {
        return Err(rd.err(format!("attachment {index} names missing bone {bone}")));
    }
    let bones = rd.span(
        rd.u32(HDR_BONE_INDEX)? as usize,
        count
            .checked_mul(BONE_SIZE)
            .ok_or_else(|| rd.err("invalid bone count"))?,
        "bone array",
    )?;
    let mut current = bone;
    let mut position = origin;
    loop {
        let row = &bones[current * BONE_SIZE..][..BONE_SIZE];
        let parent = i32::from_le_bytes(row[32..36].try_into().unwrap());
        let [x, y, z] = f32x3(&row[64..76]);
        let [roll, pitch, yaw] = f32x3(&row[76..88]);
        position = transform_point(&bone_local_matrix(&[x, y, z, roll, pitch, yaw]), position);
        if parent == -1 {
            break;
        }
        if parent < 0 || parent as usize >= current {
            return Err(rd.err(format!("invalid parent {parent} for bone {current}")));
        }
        current = parent as usize;
    }
    if !position.iter().all(|v| v.is_finite()) {
        return Err(rd.err(format!("non-finite position for attachment {index}")));
    }
    Ok(Some(StudioAttachment {
        name: table[start..start + 32].try_into().unwrap(),
        bone,
        origin,
        bind_position: position,
    }))
}

struct Rd<'a> {
    data: &'a [u8],
    label: &'a str,
}

impl<'a> Rd<'a> {
    fn err(&self, what: impl std::fmt::Display) -> String {
        format!("{}: {}", self.label, what)
    }

    fn span(&self, off: usize, len: usize, what: &str) -> Result<&'a [u8], String> {
        let end = off
            .checked_add(len)
            .ok_or_else(|| self.err(format!("{what} range {off}+{len} overflows")))?;
        self.data.get(off..end).ok_or_else(|| {
            self.err(format!(
                "{what} at {off} needs {len} bytes but the file ends at {}",
                self.data.len()
            ))
        })
    }

    fn u32(&self, off: usize) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            self.span(off, 4, "dword")?.try_into().unwrap(),
        ))
    }

    fn u16(&self, off: usize) -> Result<u16, String> {
        Ok(u16::from_le_bytes(
            self.span(off, 2, "short")?.try_into().unwrap(),
        ))
    }
}

/// One decoded stream corner: vertex, normal and the raw `s`/`t` values
/// (pixel units for ST models, 0..1 floats for `STUDIO_NF_UV_COORDS` ones).
pub type Corner = (u16, u16, f32, f32);

struct RawMesh {
    corners: Vec<Corner>,
    /// Triangles as corner slots into [`RawMesh::corners`], still carrying the
    /// file's clockwise-front winding.
    tris: Vec<[u16; 3]>,
    skinref: usize,
    /// The assigned texture carries `STUDIO_NF_UV_COORDS` — `s`/`t` are
    /// already normalized; the bake must not divide by the texture size.
    half_uv: bool,
}

struct RawModel {
    /// Baked model-space vertex positions.
    positions: Vec<[f32; 3]>,
    /// Baked model-space normals (indexed like `positions`' source normals).
    normals: Vec<[f32; 3]>,
    meshes: Vec<RawMesh>,
}

struct RawBodypart {
    name: String,
    base: u32,
    nummodels: u32,
    models: Vec<RawModel>,
}

/// GoldSrc `AngleQuaternion`: (roll, pitch, yaw) radians → (x, y, z, w).
fn angle_quaternion(angles: [f32; 3]) -> [f32; 4] {
    let (sy, cy) = (angles[2] * 0.5).sin_cos();
    let (sp, cp) = (angles[1] * 0.5).sin_cos();
    let (sr, cr) = (angles[0] * 0.5).sin_cos();
    [
        sr * cp * cy - cr * sp * sy, // x
        cr * sp * cy + sr * cp * sy, // y
        cr * cp * sy - sr * sp * cy, // z
        cr * cp * cy + sr * sp * sy, // w
    ]
}

/// GoldSrc `QuaternionMatrix`: unit quaternion → row-major rotation with
/// `v' = M·v` (translation kept in column 3).
fn quaternion_matrix(q: [f32; 4]) -> Matrix3x4 {
    let [x, y, z, w] = q;
    [
        [
            1.0 - 2.0 * y * y - 2.0 * z * z,
            2.0 * x * y - 2.0 * z * w,
            2.0 * x * z + 2.0 * y * w,
            0.0,
        ],
        [
            2.0 * x * y + 2.0 * z * w,
            1.0 - 2.0 * x * x - 2.0 * z * z,
            2.0 * y * z - 2.0 * x * w,
            0.0,
        ],
        [
            2.0 * x * z - 2.0 * y * w,
            2.0 * y * z + 2.0 * x * w,
            1.0 - 2.0 * x * x - 2.0 * y * y,
            0.0,
        ],
    ]
}

fn bone_local_matrix(value: &[f32; 6]) -> Matrix3x4 {
    let mut m = quaternion_matrix(angle_quaternion([value[3], value[4], value[5]]));
    m[0][3] = value[0];
    m[1][3] = value[1];
    m[2][3] = value[2];
    m
}

/// `out = parent ∘ local` (apply `local` first, then `parent`).
fn concat_transforms(parent: &Matrix3x4, local: &Matrix3x4) -> Matrix3x4 {
    let mut out = [[0.0f32; 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = parent[r][0] * local[0][c]
                + parent[r][1] * local[1][c]
                + parent[r][2] * local[2][c];
        }
        out[r][3] = parent[r][0] * local[0][3]
            + parent[r][1] * local[1][3]
            + parent[r][2] * local[2][3]
            + parent[r][3];
    }
    out
}

fn transform_point(m: &Matrix3x4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// Little-endian `f32×3` out of a 12-byte slice.
fn f32x3(bytes: &[u8]) -> [f32; 3] {
    let b: [u8; 12] = bytes.try_into().unwrap();
    [
        f32::from_le_bytes(b[0..4].try_into().unwrap()),
        f32::from_le_bytes(b[4..8].try_into().unwrap()),
        f32::from_le_bytes(b[8..12].try_into().unwrap()),
    ]
}

fn rotate_vector(m: &Matrix3x4, n: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * n[0] + m[0][1] * n[1] + m[0][2] * n[2],
        m[1][0] * n[0] + m[1][1] * n[1] + m[1][2] * n[2],
        m[2][0] * n[0] + m[2][1] * n[1] + m[2][2] * n[2],
    ]
}

/// Decode only the texture table of a model returned by `read_studio`.
pub fn decode_textures(data: &[u8], label: &str) -> Result<Vec<StudioTexture>, String> {
    let rd = Rd { data, label };
    let count = rd.u32(HDR_NUM_TEXTURES)? as usize;
    let index = rd.u32(HDR_TEXTURE_INDEX)? as usize;
    let table = rd.span(index, count * TEXTURE_SIZE, "texture array")?;
    let mut textures = Vec::with_capacity(count);
    for (i, entry) in table.chunks_exact(TEXTURE_SIZE).enumerate() {
        let name =
            String::from_utf8_lossy(entry[..64].split(|&b| b == 0).next().unwrap()).into_owned();
        let flags = u32::from_le_bytes(entry[64..68].try_into().unwrap());
        let width = u32::from_le_bytes(entry[68..72].try_into().unwrap());
        let height = u32::from_le_bytes(entry[72..76].try_into().unwrap());
        let start = u32::from_le_bytes(entry[76..80].try_into().unwrap()) as usize;
        if width == 0 || height == 0 {
            return Err(rd.err(format!(
                "texture {i} ({name}) has zero size {width}x{height}"
            )));
        }
        let pixels = width as usize * height as usize;
        let indices = rd.span(start, pixels, "texture pixels")?;
        let palette = rd.span(start + pixels, 768, "texture palette")?;
        let mut rgba = Vec::with_capacity(pixels * 4);
        for &idx in indices {
            if flags & STUDIO_NF_MASKED != 0 && idx == 255 {
                rgba.extend_from_slice(&[0; 4]);
            } else {
                let c = idx as usize * 3;
                rgba.extend_from_slice(&[palette[c], palette[c + 1], palette[c + 2], 255]);
            }
        }
        textures.push(StudioTexture {
            name,
            flags,
            width,
            height,
            rgba,
        });
    }
    Ok(textures)
}

fn parse(data: &[u8], label: &str, basis: StaticBasis) -> Result<StudioModelData, String> {
    let rd = Rd { data, label };
    if data.len() < HEADER_SIZE {
        return Err(rd.err(format!(
            "truncated: {} bytes, need at least the {HEADER_SIZE}-byte header",
            data.len()
        )));
    }
    if &data[0..4] != b"IDST" {
        return Err(rd.err(format!(
            "bad magic {:?}, expected \"IDST\" (studiomdl v10)",
            String::from_utf8_lossy(&data[0..4])
        )));
    }
    let version = rd.u32(4)?;
    if version != 10 {
        return Err(rd.err(format!("unsupported studio version {version}, expected 10")));
    }

    let weighted = rd.u32(weights::HDR_FLAGS)? & weights::STUDIO_HAS_BONEWEIGHTS != 0;
    let num_bones = rd.u32(HDR_NUM_BONES)? as usize;
    let bone_index = rd.u32(HDR_BONE_INDEX)? as usize;
    let num_skin_ref = rd.u32(HDR_NUM_SKIN_REF)? as usize;
    let num_skin_families = rd.u32(HDR_NUM_SKIN_FAMILIES)? as usize;
    let skin_index = rd.u32(HDR_SKIN_INDEX)? as usize;
    let num_bodyparts = rd.u32(HDR_NUM_BODYPARTS)? as usize;
    let bodypart_index = rd.u32(HDR_BODYPART_INDEX)? as usize;

    if (num_skin_ref == 0) != (num_skin_families == 0) {
        return Err(rd.err(format!(
            "inconsistent skin table: {num_skin_families} families × {num_skin_ref} refs"
        )));
    }

    // --- bones: rest pose + model-space matrices ------------------------------
    let bone_span = rd.span(bone_index, num_bones * BONE_SIZE, "bone array")?;
    let mut bones: Vec<StudioBone> = Vec::with_capacity(num_bones);
    let mut bone_scales: Vec<[f32; 6]> = Vec::with_capacity(num_bones);
    let mut bone_world: Vec<Matrix3x4> = Vec::with_capacity(num_bones);
    for i in 0..num_bones {
        let base = i * BONE_SIZE;
        let name = String::from_utf8_lossy(&bone_span[base..base + 32])
            .split('\0')
            .next()
            .unwrap_or_default()
            .to_owned();
        let parent = i32::from_le_bytes(bone_span[base + 32..base + 36].try_into().unwrap());
        let mut value = [0.0f32; 6];
        let mut scale = [0.0f32; 6];
        for (j, v) in value.iter_mut().enumerate() {
            *v = f32::from_le_bytes(
                bone_span[base + 64 + j * 4..base + 68 + j * 4]
                    .try_into()
                    .unwrap(),
            );
        }
        for (j, s) in scale.iter_mut().enumerate() {
            *s = f32::from_le_bytes(
                bone_span[base + 88 + j * 4..base + 92 + j * 4]
                    .try_into()
                    .unwrap(),
            );
        }
        bones.push(StudioBone {
            name,
            parent,
            rest: value,
        });
        bone_scales.push(scale);
        let local = bone_local_matrix(&value);
        let world = if parent < 0 {
            local
        } else {
            let parent = parent as usize;
            if parent >= i {
                return Err(rd.err(format!(
                    "bone {i} ({:?}) has forward/self parent {parent}",
                    String::from_utf8_lossy(&bone_span[base..base + 32])
                )));
            }
            concat_transforms(&bone_world[parent], &local)
        };
        bone_world.push(world);
    }

    // --- sequences: decompressed per-frame animation keys ---------------------
    let num_seq = rd.u32(HDR_NUM_SEQ)? as usize;
    let seq_index = rd.u32(HDR_SEQ_INDEX)? as usize;
    let mut sequences = Vec::with_capacity(num_seq);
    for s in 0..num_seq {
        let desc = seq_index + s * SEQDESC_SIZE;
        let seq_span = rd.span(desc, SEQDESC_SIZE, &format!("sequence {s} desc"))?;
        let label = String::from_utf8_lossy(&seq_span[SEQ_LABEL..SEQ_LABEL + 32])
            .split('\0')
            .next()
            .unwrap_or_default()
            .to_owned();
        let fps = f32::from_le_bytes(seq_span[SEQ_FPS..SEQ_FPS + 4].try_into().unwrap());
        let flags = u32::from_le_bytes(seq_span[SEQ_FLAGS..SEQ_FLAGS + 4].try_into().unwrap());
        let numframes = i32::from_le_bytes(
            seq_span[SEQ_NUM_FRAMES..SEQ_NUM_FRAMES + 4]
                .try_into()
                .unwrap(),
        );
        let numblends = i32::from_le_bytes(
            seq_span[SEQ_NUM_BLENDS..SEQ_NUM_BLENDS + 4]
                .try_into()
                .unwrap(),
        );
        let animindex = i32::from_le_bytes(
            seq_span[SEQ_ANIM_INDEX..SEQ_ANIM_INDEX + 4]
                .try_into()
                .unwrap(),
        );
        let fps = playback_fps(fps, numframes as u32);
        if !fps.is_finite() || fps <= 0.0 {
            return Err(rd.err(format!("sequence {s} ({label}) has bad fps {fps}")));
        }
        if numframes <= 0 || numblends <= 0 || animindex < 0 {
            return Err(rd.err(format!(
                "sequence {s} ({label}) has bad counts (frames {numframes}, blends {numblends}, animindex {animindex})"
            )));
        }
        // Anim table: `numblends × numbones` `mstudioanim_t` entries
        // (blend-major); only blend 0 is decoded here.
        let table = rd.span(
            animindex as usize,
            numblends as usize * num_bones * ANIM_SIZE,
            &format!("sequence {s} ({label}) anim table"),
        )?;
        let mut tracks = Vec::with_capacity(num_bones);
        for b in 0..num_bones {
            let entry = animindex as usize + b * ANIM_SIZE;
            let mut offsets = [0usize; 6];
            for (j, off) in offsets.iter_mut().enumerate() {
                *off = u16::from_le_bytes(
                    table[b * ANIM_SIZE + j * 2..b * ANIM_SIZE + j * 2 + 2]
                        .try_into()
                        .unwrap(),
                ) as usize;
            }
            if offsets == [0; 6] {
                tracks.push(Track::default());
                continue;
            }
            // Decode each present component once, then zip into per-frame keys.
            let mut comps: [Option<Vec<i16>>; 6] = [None, None, None, None, None, None];
            for (j, off) in offsets.iter().enumerate() {
                if *off != 0 {
                    comps[j] = Some(decode_anim_track(&rd, entry + off, numframes as usize)?);
                }
            }
            let (rest, scale) = (&bones[b].rest, &bone_scales[b]);
            let mut keys = Vec::with_capacity(numframes as usize);
            for f in 0..numframes as usize {
                let mut value = [0.0f32; 6];
                for j in 0..6 {
                    value[j] = match &comps[j] {
                        Some(raw) => rest[j] + raw[f] as f32 * scale[j],
                        None => rest[j],
                    };
                }
                keys.push(TrackKey {
                    time: f as f32 / fps,
                    value,
                });
            }
            tracks.push(Track { keys });
        }
        sequences.push(StudioSequence {
            label,
            fps,
            looping: flags & STUDIO_LOOPING != 0,
            frames: numframes as u32,
            tracks,
        });
    }

    let identity: Matrix3x4 = [[0.0; 4]; 3];
    let bone_for =
        |index: u8| -> Matrix3x4 { bone_world.get(index as usize).copied().unwrap_or(identity) };

    let textures = decode_textures(data, label)?;
    let num_textures = textures.len();

    // --- skin families -------------------------------------------------------
    let mut skins = Vec::with_capacity(num_skin_families);
    if num_skin_ref > 0 {
        let skin_span = rd.span(
            skin_index,
            num_skin_families * num_skin_ref * 2,
            "skin table",
        )?;
        for family in 0..num_skin_families {
            let mut row = Vec::with_capacity(num_skin_ref);
            for r in 0..num_skin_ref {
                let v = u16::from_le_bytes(
                    skin_span[(family * num_skin_ref + r) * 2..][..2]
                        .try_into()
                        .unwrap(),
                );
                if v as usize >= num_textures {
                    return Err(rd.err(format!(
                        "skin family {family} ref {r} points to texture {v} of {num_textures}"
                    )));
                }
                row.push(v);
            }
            skins.push(row);
        }
    }

    // --- bodyparts → submodels → meshes --------------------------------------
    let bp_span = rd.span(
        bodypart_index,
        num_bodyparts * BODYPART_SIZE,
        "bodypart array",
    )?;
    let mut bodyparts_raw: Vec<RawBodypart> = Vec::with_capacity(num_bodyparts);
    for i in 0..num_bodyparts {
        let base = i * BODYPART_SIZE;
        let name = String::from_utf8_lossy(&bp_span[base..base + 64])
            .split('\0')
            .next()
            .unwrap_or_default()
            .to_owned();
        let nummodels = i32::from_le_bytes(bp_span[base + 64..base + 68].try_into().unwrap());
        let group_base = u32::from_le_bytes(bp_span[base + 68..base + 72].try_into().unwrap());
        let model_index = i32::from_le_bytes(bp_span[base + 72..base + 76].try_into().unwrap());
        if group_base == 0 {
            return Err(rd.err(format!("bodypart {i} ({name}) has base 0")));
        }
        let model_span = submodel_table(data, model_index, nummodels)
            .ok_or_else(|| rd.err(format!("bodypart {i} ({name}) invalid submodel array")))?;
        let nummodels = model_span.len() / MODEL_SIZE;
        let mut models = Vec::with_capacity(nummodels);
        for m in 0..nummodels {
            let mbase = m * MODEL_SIZE;
            let nummesh =
                i32::from_le_bytes(model_span[mbase + 72..mbase + 76].try_into().unwrap());
            let meshindex =
                i32::from_le_bytes(model_span[mbase + 76..mbase + 80].try_into().unwrap());
            let numverts =
                i32::from_le_bytes(model_span[mbase + 80..mbase + 84].try_into().unwrap());
            let vertinfoindex =
                i32::from_le_bytes(model_span[mbase + 84..mbase + 88].try_into().unwrap());
            let vertindex =
                i32::from_le_bytes(model_span[mbase + 88..mbase + 92].try_into().unwrap());
            let numnorms =
                i32::from_le_bytes(model_span[mbase + 92..mbase + 96].try_into().unwrap());
            let norminfoindex =
                i32::from_le_bytes(model_span[mbase + 96..mbase + 100].try_into().unwrap());
            let normindex =
                i32::from_le_bytes(model_span[mbase + 100..mbase + 104].try_into().unwrap());
            if nummesh < 0 || numverts < 0 || numnorms < 0 {
                return Err(rd.err(format!(
                    "bodypart {i} submodel {m} has negative counts ({nummesh} meshes, {numverts} verts, {numnorms} norms)"
                )));
            }
            let (nummesh, numverts, numnorms) =
                (nummesh as usize, numverts as usize, numnorms as usize);
            let vertinfo = rd.span(
                vertinfoindex as usize,
                numverts,
                &format!("bodypart {i} submodel {m} vertex bone info"),
            )?;
            let vert_data = rd.span(
                vertindex as usize,
                numverts * 12,
                &format!("bodypart {i} submodel {m} vertices"),
            )?;
            let norminfo = rd.span(
                norminfoindex as usize,
                numnorms,
                &format!("bodypart {i} submodel {m} normal bone info"),
            )?;
            let norm_data = rd.span(
                normindex as usize,
                numnorms * 12,
                &format!("bodypart {i} submodel {m} normals"),
            )?;
            for (which, info) in [("vertex", &vertinfo[..]), ("normal", &norminfo[..])] {
                if let Some(&b) = info.iter().find(|&&b| b as usize >= num_bones) {
                    return Err(rd.err(format!(
                        "bodypart {i} submodel {m}: {which} references bone {b} of {num_bones}"
                    )));
                }
            }
            // Weighted models already store vertices and normals in model space.
            let mut positions = Vec::with_capacity(numverts);
            for v in 0..numverts {
                let p = f32x3(&vert_data[v * 12..v * 12 + 12]);
                positions.push(basis.transform(if weighted {
                    p
                } else {
                    transform_point(&bone_for(vertinfo[v]), p)
                }));
            }
            let mut normals = Vec::with_capacity(numnorms);
            for n in 0..numnorms {
                let nrm = f32x3(&norm_data[n * 12..n * 12 + 12]);
                normals.push(basis.transform(if weighted {
                    nrm
                } else {
                    rotate_vector(&bone_for(norminfo[n]), nrm)
                }));
            }
            let mesh_span = rd.span(
                meshindex as usize,
                nummesh * MESH_SIZE,
                &format!("bodypart {i} submodel {m} mesh array"),
            )?;
            let mut meshes = Vec::with_capacity(nummesh);
            for k in 0..nummesh {
                let kbase = k * MESH_SIZE;
                let numtris = i32::from_le_bytes(mesh_span[kbase..kbase + 4].try_into().unwrap());
                let triindex =
                    i32::from_le_bytes(mesh_span[kbase + 4..kbase + 8].try_into().unwrap());
                let skinref =
                    u32::from_le_bytes(mesh_span[kbase + 8..kbase + 12].try_into().unwrap())
                        as usize;
                if numtris < 0 {
                    return Err(rd.err(format!(
                        "bodypart {i} submodel {m} mesh {k} has negative triangle count {numtris}"
                    )));
                }
                if skinref >= num_skin_ref {
                    return Err(rd.err(format!(
                        "bodypart {i} submodel {m} mesh {k}: skinref {skinref} >= {num_skin_ref} skin refs"
                    )));
                }
                let half_uv = skins.first().is_some_and(|row| {
                    textures[row[skinref] as usize].flags & STUDIO_NF_UV_COORDS != 0
                });
                let (corners, tris) = decode_tri_stream(
                    data,
                    label,
                    triindex as usize,
                    numverts,
                    numnorms,
                    half_uv,
                    numtris as usize,
                )?;
                meshes.push(RawMesh {
                    corners,
                    tris,
                    skinref,
                    half_uv,
                });
            }
            models.push(RawModel {
                positions,
                normals,
                meshes,
            });
        }
        bodyparts_raw.push(RawBodypart {
            name,
            base: group_base,
            nummodels: nummodels as u32,
            models,
        });
    }

    // --- bake parts ----------------------------------------------------------
    // Normalize pixel UVs against family 0; resolve() rescales for other sizes.
    // Half-float UVs are already normalized and independent of texture size.
    let mut parts = Vec::new();
    for (bi, bp) in bodyparts_raw.iter().enumerate() {
        for (mi, model) in bp.models.iter().enumerate() {
            for mesh in &model.meshes {
                if mesh.tris.is_empty() {
                    continue;
                }
                let default_size = if mesh.half_uv {
                    (1.0, 1.0)
                } else {
                    let t = &textures[skins[0][mesh.skinref] as usize];
                    (t.width.max(1) as f32, t.height.max(1) as f32)
                };
                let mut vertex_bytes = Vec::with_capacity(mesh.corners.len() * VERTEX_STRIDE);
                let mut bounds_min = [f32::INFINITY; 3];
                let mut bounds_max = [f32::NEG_INFINITY; 3];
                for &(vi, ni, s, t) in &mesh.corners {
                    let p = model.positions[vi as usize];
                    let n = model.normals[ni as usize];
                    for k in 0..3 {
                        bounds_min[k] = bounds_min[k].min(p[k]);
                        bounds_max[k] = bounds_max[k].max(p[k]);
                    }
                    vertex_bytes.extend_from_slice(&p[0].to_le_bytes());
                    vertex_bytes.extend_from_slice(&p[1].to_le_bytes());
                    vertex_bytes.extend_from_slice(&p[2].to_le_bytes());
                    vertex_bytes.extend_from_slice(&n[0].to_le_bytes());
                    vertex_bytes.extend_from_slice(&n[1].to_le_bytes());
                    vertex_bytes.extend_from_slice(&n[2].to_le_bytes());
                    vertex_bytes.extend_from_slice(&(s / default_size.0).to_le_bytes());
                    vertex_bytes.extend_from_slice(&(t / default_size.1).to_le_bytes());
                }
                let mut indices = Vec::with_capacity(mesh.tris.len() * 3);
                for tri in &mesh.tris {
                    // GoldSrc winding is clockwise-front; flip to CCW.
                    indices.extend_from_slice(&[tri[0] as u32, tri[2] as u32, tri[1] as u32]);
                }
                let mut m = Mesh::empty();
                m.vertex_bytes = vertex_bytes;
                m.vertex_size = VERTEX_STRIDE as u32;
                m.indices = indices;
                m.bounds_min = bounds_min;
                m.bounds_max = bounds_max;
                parts.push(StudioPartRaw {
                    bodypart_index: bi,
                    model_index: mi,
                    skinref: mesh.skinref,
                    half_uv: mesh.half_uv,
                    mesh: m,
                });
            }
        }
    }

    Ok(StudioModelData {
        weighted,
        textures,
        parts,
        bodyparts: bodyparts_raw
            .into_iter()
            .map(|bp| StudioBodypart {
                name: bp.name,
                base: bp.base,
                nummodels: bp.nummodels,
            })
            .collect(),
        skins,
        bones,
        sequences,
    })
}

/// Decodes one RLE-compressed animation track (see `mod offsets`) into
/// `frames` raw `i16` values, one per frame.
///
/// Matches the GoldSrc engine at integer frames: explicit block frames carry
/// their value, the interpolated tail of a block holds the block's last
/// explicit value (the blend into the next block's first value happens only
/// across the block's final frame interval, which key interpolation on the
/// playback side reproduces).
fn decode_anim_track(rd: &Rd, base: usize, frames: usize) -> Result<Vec<i16>, String> {
    let mut out = Vec::with_capacity(frames);
    let mut pos = 0usize;
    while out.len() < frames {
        let hdr = rd.u16(base + pos * 2)?;
        let valid = (hdr & 0xFF) as usize;
        let total = (hdr >> 8) as usize;
        if total == 0 || total < valid {
            return Err(rd.err(format!(
                "anim track at {base}: bad RLE block (valid {valid}, total {total})"
            )));
        }
        if valid == 0 {
            // Constant block: the header short itself carries the value.
            out.extend(std::iter::repeat(hdr as i16).take(total));
        } else {
            let mut values = Vec::with_capacity(valid);
            for k in 0..valid {
                values.push(rd.u16(base + (pos + 1 + k) * 2)? as i16);
            }
            out.extend_from_slice(&values);
            let hold = values[valid - 1];
            out.extend(std::iter::repeat(hold).take(total - valid));
        }
        pos += valid + 1;
    }
    out.truncate(frames);
    Ok(out)
}

/// Widens an IEEE binary16 half to binary32 exactly: sign, exponent and
/// mantissa shift apart cleanly; subnormals are renormalized, and NaNs keep
/// their payload.
fn half_to_float(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            // Zero (including signed zero).
            sign
        } else {
            // Subnormal: renormalize into a binary32 normal.
            let mut e = 127 - 14;
            let mut m = man;
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 0x1f {
        // Inf / NaN: preserve payload.
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// Decodes a GoldSrc triangle command stream: `i16` count (negative = fan,
/// positive = strip, 0 = terminator), then `|count|` quads of
/// `(vertex, normal, s, t)`. UVs are signed `i16` pixels or normalized
/// binary16 values when `half_uv` is set. Strip→list conversion alternates the
/// vertex order so every triangle keeps the strip's single orientation.
pub fn decode_tri_stream(
    data: &[u8],
    label: &str,
    start: usize,
    num_verts: usize,
    num_norms: usize,
    half_uv: bool,
    numtris: usize,
) -> Result<(Vec<Corner>, Vec<[u16; 3]>), String> {
    let rd = Rd { data, label };
    let decode_uv = |bytes| {
        if half_uv {
            half_to_float(u16::from_le_bytes(bytes))
        } else {
            i16::from_le_bytes(bytes) as f32
        }
    };
    let mut corners: Vec<Corner> = Vec::new();
    let mut tris = Vec::new();
    let mut pos = start;
    loop {
        let count = rd.u16(pos)? as i16;
        pos += 2;
        if count == 0 {
            break;
        }
        let fan = count < 0;
        let len = count.unsigned_abs() as usize;
        let first = corners.len();
        if first + len > usize::from(u16::MAX) + 1 {
            return Err(rd.err(format!("triangle stream at {start}: too many corners")));
        }
        for _ in 0..len {
            let quad: [u8; 8] = rd.span(pos, 8, "triangle command")?.try_into().unwrap();
            pos += 8;
            let vi = u16::from_le_bytes(quad[0..2].try_into().unwrap());
            let ni = u16::from_le_bytes(quad[2..4].try_into().unwrap());
            let s = decode_uv(quad[4..6].try_into().unwrap());
            let t = decode_uv(quad[6..8].try_into().unwrap());
            if vi as usize >= num_verts {
                return Err(rd.err(format!(
                    "triangle stream at {start}: vertex index {vi} >= {num_verts}"
                )));
            }
            if ni as usize >= num_norms {
                return Err(rd.err(format!(
                    "triangle stream at {start}: normal index {ni} >= {num_norms}"
                )));
            }
            corners.push((vi, ni, s, t));
        }
        for i in 2..len {
            let c = (first + i) as u16;
            tris.push(if fan {
                [first as u16, c - 1, c]
            } else if i % 2 == 0 {
                [c - 2, c - 1, c]
            } else {
                [c - 1, c - 2, c]
            });
        }
    }
    // Some exporters count strip connectors, others only solid triangles.
    // Retain the original corner indices, UV seams and alternating winding.
    let decoded = tris.len();
    if decoded > numtris && numtris != 0 {
        tris.retain(|tri| {
            let [a, b, c] = tri.map(|i| corners[usize::from(i)].0);
            a != b && b != c && a != c
        });
    }
    if tris.len() != numtris {
        return Err(rd.err(format!(
            "triangle stream at {start}: decoded {decoded} triangles ({} retained), header says {numtris}",
            tris.len()
        )));
    }
    Ok((corners, tris))
}

/// A virtual bodygroup can declare a 16-bit selector but store just one
/// empty `blank` descriptor. Never extend that exception to truncated tables.
pub fn submodel_table(data: &[u8], offset: i32, count: i32) -> Option<&[u8]> {
    let data = data.get(usize::try_from(offset).ok()?..)?;
    let size = usize::try_from(count).ok()?.checked_mul(MODEL_SIZE)?;
    if count == 1 << 16 && data.starts_with(b"blank\0") {
        let desc = data.get(..MODEL_SIZE)?;
        if desc[64..].iter().all(|&byte| byte == 0) {
            return Some(desc);
        }
    }
    data.get(..size)
}

impl StudioResolved {
    /// Model-space position of every vertex, part by part — the single source
    /// of geometry that both the convex physics hull and the placement bbox
    /// are derived from. A mesh carries either an explicit position vec or the
    /// packed `VERTEX_STRIDE` vertex buffer (position first), never both.
    pub fn positions(&self) -> impl Iterator<Item = [f32; 3]> + '_ {
        self.parts.iter().flat_map(|part| {
            let mesh = &part.mesh;
            let packed: &[u8] = if mesh.positions.is_empty() {
                &mesh.vertex_bytes
            } else {
                &[]
            };
            mesh.positions
                .iter()
                .copied()
                .chain(packed.chunks_exact(VERTEX_STRIDE).map(|chunk| {
                    [0, 4, 8].map(|o| f32::from_le_bytes(chunk[o..o + 4].try_into().unwrap()))
                }))
        })
    }

    /// Axis-aligned bounds of [`Self::positions`] in model space:
    /// `(mins, maxs)`; `None` for geometry without vertices.
    pub fn bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut bounds: Option<([f32; 3], [f32; 3])> = None;
        for p in self.positions() {
            let b = bounds.get_or_insert((p, p));
            for a in 0..3 {
                b.0[a] = b.0[a].min(p[a]);
                b.1[a] = b.1[a].max(p[a]);
            }
        }
        bounds
    }
}

impl StudioModelData {
    /// Resolves the GoldSrc `body` / `skin` selection into renderable parts.
    ///
    /// * Per bodypart the variant is `(body / base) % nummodels` (GoldSrc
    ///   body-integer encoding: `body = Σ base·variant`, mixed radix wraps).
    /// * The skin family is `skin` saturated to the last family; each mesh's
    ///   `skinref` is remapped through that family's row (`pskinref`).
    /// * Meshes that resolve to the same texture are merged into one
    ///   [`StudioPart`] (vertex bytes concatenated, indices re-offset).
    pub fn resolve(&self, body: u32, skin: u32) -> StudioResolved {
        let family = (skin as usize).min(self.skins.len().saturating_sub(1));
        let default_row = self.skins.first();

        let mut merged: Vec<(usize, StudioPart)> = Vec::new();
        for (bi, bp) in self.bodyparts.iter().enumerate() {
            if bp.nummodels == 0 {
                continue;
            }
            let variant = ((body / bp.base.max(1)) % bp.nummodels) as usize;
            for part in &self.parts {
                if part.bodypart_index != bi || part.model_index != variant {
                    continue;
                }
                let skinref = part.skinref.min(self.skins[family].len().saturating_sub(1));
                let texture_index = self.skins[family][skinref] as usize;
                // Re-normalize UVs if this family's texture differs in size
                // from the one the loader normalized against (family 0).
                let uv_scale = default_row
                    .filter(|_| !part.half_uv)
                    .map(|row| {
                        let d = self.textures[row[skinref.min(row.len() - 1)] as usize].size();
                        let r = self.textures[texture_index].size();
                        (d.0 as f32 / r.0 as f32, d.1 as f32 / r.1 as f32)
                    })
                    .unwrap_or((1.0, 1.0));
                let mut mesh = part.mesh.clone();
                if uv_scale != (1.0, 1.0) {
                    for uv in mesh.vertex_bytes.chunks_exact_mut(VERTEX_STRIDE) {
                        let u =
                            f32::from_le_bytes(uv[UV_OFFSET..UV_OFFSET + 4].try_into().unwrap());
                        let v = f32::from_le_bytes(
                            uv[UV_OFFSET + 4..UV_OFFSET + 8].try_into().unwrap(),
                        );
                        uv[UV_OFFSET..UV_OFFSET + 4]
                            .copy_from_slice(&(u * uv_scale.0).to_le_bytes());
                        uv[UV_OFFSET + 4..UV_OFFSET + 8]
                            .copy_from_slice(&(v * uv_scale.1).to_le_bytes());
                    }
                }
                match merged.iter_mut().find(|(tex, _)| *tex == texture_index) {
                    Some((_, existing)) => {
                        let base = (existing.mesh.vertex_bytes.len() / VERTEX_STRIDE) as u32;
                        existing
                            .mesh
                            .vertex_bytes
                            .extend_from_slice(&mesh.vertex_bytes);
                        existing
                            .mesh
                            .indices
                            .extend(mesh.indices.iter().map(|&i| i + base));
                        for k in 0..3 {
                            existing.mesh.bounds_min[k] =
                                existing.mesh.bounds_min[k].min(mesh.bounds_min[k]);
                            existing.mesh.bounds_max[k] =
                                existing.mesh.bounds_max[k].max(mesh.bounds_max[k]);
                        }
                    }
                    None => merged.push((
                        texture_index,
                        StudioPart {
                            texture_index,
                            mesh,
                        },
                    )),
                }
            }
        }
        StudioResolved {
            parts: merged.into_iter().map(|(_, part)| part).collect(),
        }
    }
}

impl StudioTexture {
    fn size(&self) -> (u32, u32) {
        (self.width.max(1), self.height.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn command(vertices: &[u16], fan: bool) -> Vec<u8> {
        let len = vertices.len() as i16;
        let mut data = (if fan { -len } else { len }).to_le_bytes().to_vec();
        for &v in vertices {
            data.extend_from_slice(&v.to_le_bytes());
            data.extend_from_slice(&[0; 6]);
        }
        data.extend_from_slice(&[0; 2]);
        data
    }

    #[test]
    fn strip_connectors_preserve_corner_indices_and_winding() {
        let data = command(&[0, 1, 2, 2, 3, 4], false);
        let (_, solid) = decode_tri_stream(&data, "strip", 0, 5, 1, false, 2).unwrap();
        assert_eq!(solid, [[0, 1, 2], [4, 3, 5]]);
        let (_, all) = decode_tri_stream(&data, "strip", 0, 5, 1, false, 4).unwrap();
        assert_eq!(all, [[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5]]);
        for invalid in [0, 1, 3, 5] {
            assert!(decode_tri_stream(&data, "strip", 0, 5, 1, false, invalid).is_err());
        }
    }

    #[test]
    fn fan_keeps_center_and_checks_indices() {
        let data = command(&[2, 0, 1, 3], true);
        for half in [false, true] {
            let (_, tris) = decode_tri_stream(&data, "fan", 0, 4, 1, half, 2).unwrap();
            assert_eq!(tris, [[0, 1, 2], [0, 2, 3]]);
            assert!(decode_tri_stream(&data, "fan", 0, 3, 1, half, 2).is_err());
            assert!(decode_tri_stream(&data, "fan", 0, 4, 0, half, 2).is_err());
        }
    }

    #[test]
    fn virtual_bodygroup_requires_a_complete_empty_descriptor() {
        let mut desc = [0; MODEL_SIZE];
        desc[..6].copy_from_slice(b"blank\0");
        assert_eq!(submodel_table(&desc, 0, 65536), Some(desc.as_slice()));
        assert!(submodel_table(&desc, 0, 2).is_none());
        assert!(submodel_table(&desc, 1, 65536).is_none());
        assert!(submodel_table(&desc, -1, 65536).is_none());
        desc[72] = 1;
        assert!(submodel_table(&desc, 0, 65536).is_none());
    }

    #[test]
    fn half_to_float_normals_and_signed_zero() {
        assert_eq!(half_to_float(0x0000), 0.0);
        assert!(half_to_float(0x8000).is_sign_negative());
        assert_eq!(half_to_float(0x3800), 0.5);
        assert_eq!(half_to_float(0x3c00), 1.0);
        assert_eq!(half_to_float(0x7bff), 65504.0);
        assert_eq!(half_to_float(0xbc00), -1.0);
    }

    #[test]
    fn half_to_float_subnormals() {
        // Smallest positive half subnormal: 2^-24.
        assert_eq!(half_to_float(0x0001), 2f32.powi(-24));
        // Largest half subnormal: (1023/1024) * 2^-14.
        assert_eq!(half_to_float(0x03ff), 1023.0 * 2f32.powi(-24));
    }

    #[test]
    fn half_to_float_infinities_and_nan_payload() {
        assert_eq!(half_to_float(0x7c00), f32::INFINITY);
        assert_eq!(half_to_float(0xfc00), f32::NEG_INFINITY);
        let nan = half_to_float(0x7e00);
        assert!(nan.is_nan());
        assert!(nan.is_sign_positive());
        // Payload bits survive the widening.
        assert_eq!(
            half_to_float(0x7e00).to_bits(),
            f32::INFINITY.to_bits() | (0x200 << 13)
        );
    }

    #[test]
    fn attachment_inherits_bone_chain_and_rejects_invalid_parent() {
        let bone_start = HEADER_SIZE;
        let attachment_start = bone_start + 2 * BONE_SIZE;
        let mut mdl = [0u8; HEADER_SIZE + 2 * BONE_SIZE + ATTACHMENT_SIZE];
        mdl[..4].copy_from_slice(b"IDST");
        for (offset, value) in [
            (4, 10),
            (HDR_NUM_BONES, 2),
            (HDR_BONE_INDEX, bone_start as i32),
            (HDR_NUM_ATTACHMENTS, 1),
            (HDR_ATTACHMENT_INDEX, attachment_start as i32),
            (bone_start + 32, -1),
            (attachment_start + 36, 1),
        ] {
            mdl[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        for (offset, value) in [
            (bone_start + 76, std::f32::consts::FRAC_PI_2),
            (bone_start + 80, std::f32::consts::FRAC_PI_4),
            (bone_start + 84, std::f32::consts::FRAC_PI_2),
            (bone_start + BONE_SIZE + 64, 2.0),
            (attachment_start + 44, 1.0),
        ] {
            mdl[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }

        mdl[attachment_start..attachment_start + 5].copy_from_slice(b"tip\0x");
        let attachment = read_attachment(&mdl, 0).unwrap().unwrap();
        assert_eq!(attachment.name(), Some("tip"));
        // Hamilton product q_z(90°) * q_y(45°) * q_x(90°).
        let (s, c) = (std::f32::consts::FRAC_PI_4 * 0.5).sin_cos();
        let a = (c - s) * 0.5;
        let b = (c + s) * 0.5;
        let [x, y, z] = transform_point(&quaternion_matrix([a, b, a, b]), [2.0, 1.0, 0.0]);
        for (actual, expected) in attachment
            .static_model_position()
            .into_iter()
            .zip([-y, x, z])
        {
            assert!((actual - expected).abs() < 1e-5);
        }
        assert_eq!(read_attachment(&mdl, 1).unwrap(), None);

        let parent = bone_start + BONE_SIZE + 32;
        mdl[parent..parent + 4].copy_from_slice(&1i32.to_le_bytes());
        assert!(read_attachment(&mdl, 0).is_err());
    }

    /// `models/` under `$GOLD_GAMEDIR`; `None` when the env var is unset.
    fn models_dir() -> Option<std::path::PathBuf> {
        Some(std::path::Path::new(&std::env::var("GOLD_GAMEDIR").ok()?).join("models"))
    }

    fn check_common(data: &StudioModelData, resolved: &StudioResolved) {
        assert!(!data.textures.is_empty());
        for tex in &data.textures {
            assert!(tex.width > 0 && tex.height > 0, "bad size {tex:?}");
            assert_eq!(
                tex.rgba.len(),
                (tex.width * tex.height * 4) as usize,
                "rgba size for {}",
                tex.name
            );
        }
        assert!(
            !resolved.parts.is_empty(),
            "no resolved parts for default body/skin"
        );
        for part in &resolved.parts {
            assert!(
                part.texture_index < data.textures.len(),
                "texture_index {} out of range",
                part.texture_index
            );
            assert!(!part.mesh.indices.is_empty(), "empty indices");
            assert_eq!(part.mesh.vertex_size, 32);
            assert_eq!(
                part.mesh.vertex_bytes.len(),
                32 * part.mesh.vertex_count(),
                "vertex_bytes != 32 * vertex_count"
            );
            for k in 0..3 {
                assert!(
                    part.mesh.bounds_min[k] < part.mesh.bounds_max[k],
                    "degenerate bounds axis {k}: {:?}..{:?}",
                    part.mesh.bounds_min,
                    part.mesh.bounds_max
                );
            }
        }
    }

    #[test]
    fn parses_clock() {
        let Some(dir) = models_dir() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        let data = load(dir.join("clock.mdl")).expect("clock.mdl parses");
        assert!(!data.weighted, "classic model must stay unweighted");
        assert_eq!(data.textures.len(), 1);
        let tex = &data.textures[0];
        assert_eq!(tex.name, "clock.bmp");
        // Halved from 512×512 by the `mdl_shrink` pass (UVs rescaled with it).
        assert_eq!((tex.width, tex.height), (256, 256));
        assert!(tex.width.is_power_of_two() && tex.height.is_power_of_two());
        assert!(tex.rgba.iter().any(|&b| b != 0), "texture decoded empty");

        let resolved = data.resolve(0, 0);
        check_common(&data, &resolved);
        // One bodypart, one variant, one mesh bound to the only texture.
        assert_eq!(resolved.parts.len(), 1);
        assert_eq!(resolved.parts[0].texture_index, 0);
        assert_eq!(resolved.parts[0].mesh.indices.len(), 156 * 3);
        // After the model yaw, the clock is thin along X and wide along Y.
        let (min, max) = (
            resolved.parts[0].mesh.bounds_min,
            resolved.parts[0].mesh.bounds_max,
        );
        assert!(
            (1.0..4.0).contains(&(max[0] - min[0])),
            "x span {:?}",
            max[0] - min[0]
        );
        assert!(max[2] - min[2] > 20.0, "z span {:?}", max[2] - min[2]);
        assert!(max[1] - min[1] > 20.0, "y span {:?}", max[1] - min[1]);
    }

    #[test]
    fn explicit_map_yaw_preserves_clock_geometry_and_shading() {
        let Some(dir) = models_dir() else {
            return;
        };
        let path = dir.join("clock.mdl");
        let authored = load_in_basis(&path, StaticBasis::Authored).unwrap();
        let legacy = load(&path).unwrap();
        let raw = authored.resolve(0, 0);
        let rotated = legacy.resolve(0, 0);
        let clock = &raw.parts[0].mesh;
        let expected = &rotated.parts[0].mesh;
        assert!(clock.bounds_max[0] - clock.bounds_min[0] > 20.0);
        assert!((1.0..4.0).contains(&(clock.bounds_max[1] - clock.bounds_min[1])));
        assert_eq!(clock.indices, expected.indices);
        assert_eq!(clock.vertex_bytes.len(), expected.vertex_bytes.len());
        for (a, b) in clock
            .vertex_bytes
            .chunks_exact(VERTEX_STRIDE)
            .zip(expected.vertex_bytes.chunks_exact(VERTEX_STRIDE))
        {
            for off in [0, 12] {
                let [x, y, z] = f32x3(&a[off..off + 12]);
                assert_eq!([-y, x, z], f32x3(&b[off..off + 12]));
            }
            assert_eq!(&a[UV_OFFSET..], &b[UV_OFFSET..]);
        }
    }

    #[test]
    fn parses_tv_prop() {
        let Some(dir) = models_dir() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        let data = load(dir.join("tv_prop.mdl")).expect("tv_prop.mdl parses");
        assert_eq!(data.textures.len(), 3);
        assert_eq!(data.textures[0].name, "body.bmp");
        assert_eq!(
            (data.textures[0].width, data.textures[0].height),
            (256, 256)
        );
        for tex in &data.textures[1..] {
            assert_eq!((tex.width, tex.height), (64, 64), "{}", tex.name);
        }

        let resolved = data.resolve(0, 0);
        check_common(&data, &resolved);
        // Three meshes (body / antenna / screen), one texture each.
        assert_eq!(resolved.parts.len(), 3);
        let texture_indices: Vec<_> = resolved.parts.iter().map(|p| p.texture_index).collect();
        assert_eq!(texture_indices, vec![0, 1, 2]);
        assert_eq!(
            resolved
                .parts
                .iter()
                .map(|p| p.mesh.indices.len() / 3)
                .sum::<usize>(),
            126 + 84 + 18,
            "triangle count"
        );
        // UVs must land inside [0, 1] (s/t are pixel units of each texture).
        for part in &resolved.parts {
            for chunk in part.mesh.vertex_bytes.chunks_exact(32) {
                let u = f32::from_le_bytes(chunk[24..28].try_into().unwrap());
                let v = f32::from_le_bytes(chunk[28..32].try_into().unwrap());
                assert!(
                    (-0.001..=1.001).contains(&u) && (-0.001..=1.001).contains(&v),
                    "uv out of range: {u}, {v}"
                );
            }
        }
    }

    /// Pins the body-integer / skin resolve semantics on a synthetic model:
    /// variant saturation (no wraparound), skin-family remap and mesh merging.
    #[test]
    fn resolve_body_skin_semantics() {
        let tex = |r: u8| StudioTexture {
            name: String::new(),
            flags: 0,
            width: 2,
            height: 2,
            rgba: vec![r; 16],
        };
        let tri_mesh = |texture_index_marker: u8| {
            let mut m = Mesh::empty();
            m.vertex_size = 32;
            // Three 32-byte vertices; bounds distinct per marker.
            m.vertex_bytes
                .extend_from_slice(&[texture_index_marker; 32]);
            m.vertex_bytes
                .extend_from_slice(&[texture_index_marker; 32]);
            m.vertex_bytes
                .extend_from_slice(&[texture_index_marker; 32]);
            m.indices = vec![0, 2, 1];
            m.bounds_min = [0.0; 3];
            m.bounds_max = [1.0; 3];
            m
        };
        let data = StudioModelData {
            textures: vec![tex(1), tex(2), tex(3)],
            parts: vec![
                // Bodypart 0, variant 0: two meshes → merged into one part.
                StudioPartRaw {
                    bodypart_index: 0,
                    model_index: 0,
                    skinref: 0,
                    half_uv: false,
                    mesh: tri_mesh(0),
                },
                StudioPartRaw {
                    bodypart_index: 0,
                    model_index: 0,
                    skinref: 0,
                    half_uv: false,
                    mesh: tri_mesh(0),
                },
                // Bodypart 0, variant 1: one mesh.
                StudioPartRaw {
                    bodypart_index: 0,
                    model_index: 1,
                    skinref: 0,
                    half_uv: false,
                    mesh: tri_mesh(1),
                },
                // Bodypart 1 (base 2), variant picked by body bit 1.
                StudioPartRaw {
                    bodypart_index: 1,
                    model_index: 0,
                    skinref: 1,
                    half_uv: false,
                    mesh: tri_mesh(2),
                },
                StudioPartRaw {
                    bodypart_index: 1,
                    model_index: 1,
                    skinref: 1,
                    half_uv: false,
                    mesh: tri_mesh(2),
                },
            ],
            bodyparts: vec![
                StudioBodypart {
                    name: "main".into(),
                    base: 1,
                    nummodels: 2,
                },
                StudioBodypart {
                    name: "extra".into(),
                    base: 2,
                    nummodels: 2,
                },
            ],
            // Two skin families: default maps refs to textures 0/1, the
            // alternate family remaps ref 0 to texture 2.
            skins: vec![vec![0, 1], vec![2, 1]],
            bones: Vec::new(),
            weighted: false,
            sequences: Vec::new(),
        };

        // body=0: variant 0 of both groups → merged pair + extra.
        let resolved = data.resolve(0, 0);
        assert_eq!(resolved.parts.len(), 2);
        assert_eq!(resolved.parts[0].texture_index, 0);
        assert_eq!(resolved.parts[0].mesh.vertex_count(), 6, "merged pair");
        assert_eq!(resolved.parts[0].mesh.indices, vec![0, 2, 1, 3, 5, 4]);
        assert_eq!(resolved.parts[1].texture_index, 1);

        // body=1: variant 1 of bodypart 0 only.
        let resolved = data.resolve(1, 0);
        assert_eq!(resolved.parts.len(), 2);
        assert_eq!(resolved.parts[0].texture_index, 0);
        assert_eq!(resolved.parts[0].mesh.vertex_count(), 3, "single mesh");
        assert_eq!(resolved.parts[1].texture_index, 1);

        // body=7 wraps both variants (mixed radix: 7%2=1, 7/2%2=1).
        let resolved = data.resolve(7, 0);
        assert_eq!(resolved.parts[0].mesh.vertex_count(), 3);

        // skin=1 remaps ref 0 to texture 2 (and keeps ref 1 → texture 1).
        let resolved = data.resolve(0, 1);
        assert_eq!(resolved.parts[0].texture_index, 2);
        assert_eq!(resolved.parts[1].texture_index, 1);
    }
    /// GoldSrc mixed-radix body encoding with the player-model layout:
    /// `body=8` selects the alternate head without changing the other parts.
    #[test]
    fn resolve_body_mixed_radix_wraps() {
        let tex = |r: u8| StudioTexture {
            name: String::new(),
            flags: 0,
            width: 2,
            height: 2,
            rgba: vec![r; 16],
        };
        let tri = |marker: u8| {
            let mut m = Mesh::empty();
            m.vertex_size = 32;
            m.vertex_bytes.extend_from_slice(&[marker; 32]);
            m.indices = vec![0, 1, 2];
            m.bounds_min = [0.0; 3];
            m.bounds_max = [1.0; 3];
            m
        };
        let mut parts = Vec::new();
        for (bi, &base) in [1usize, 2, 4, 8].iter().enumerate() {
            for variant in 0..2 {
                let skinref = bi * 2 + variant; // unique per (bi, variant)
                parts.push(StudioPartRaw {
                    bodypart_index: bi,
                    model_index: variant,
                    skinref,
                    half_uv: false,
                    mesh: tri(base as u8),
                });
            }
        }
        let data = StudioModelData {
            textures: (0..8).map(tex).collect(),
            parts,
            bodyparts: [1, 2, 4, 8]
                .iter()
                .map(|&base| StudioBodypart {
                    name: String::new(),
                    base,
                    nummodels: 2,
                })
                .collect(),
            skins: vec![(0..8).collect()],
            bones: Vec::new(),
            weighted: false,
            sequences: Vec::new(),
        };

        let resolved = data.resolve(8, 0);
        let mut texs: Vec<_> = resolved.parts.iter().map(|p| p.texture_index).collect();
        texs.sort_unstable();
        assert_eq!(texs, vec![0, 2, 4, 7]);

        // body=3: bases 1 and 2 → variant 1 (skinrefs 1,3), bases 4 and 8
        // → variant 0 (skinrefs 4,6).
        let resolved = data.resolve(3, 0);
        let mut texs: Vec<_> = resolved.parts.iter().map(|p| p.texture_index).collect();
        texs.sort_unstable();
        assert_eq!(texs, vec![1, 3, 4, 6], "body=3 mixed-radix selection");
    }

    /// Skeleton + sequences of the fan model (verified against the file's
    /// bytes; see `mod offsets` for the layout and the evidence offsets).
    #[test]
    fn parses_standalone_fan_bones_and_sequences() {
        let Some(dir) = models_dir() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        let data = load(dir.join("standfan.mdl")).expect("standfan.mdl parses");

        assert_eq!(data.bones.len(), 8);
        let names: Vec<&str> = data.bones.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "fan",
                "motor",
                "blades",
                "knob",
                "cage",
                "button_low",
                "button_med",
                "button_hi"
            ]
        );
        assert_eq!(data.bones[0].parent, -1);
        assert_eq!(data.bones[1].parent, 0);
        assert_eq!(data.bones[2].parent, 1);
        // Pinned rest pose of `blades` (pos y).
        assert_eq!(data.bones[2].rest[1], -10.949350357055664);

        assert_eq!(data.sequences.len(), 7);
        let labels: Vec<&str> = data.sequences.iter().map(|s| s.label.as_str()).collect();
        assert_eq!(
            labels,
            [
                "idle",
                "low",
                "med",
                "hi",
                "swing low",
                "swing med",
                "swing hi"
            ]
        );
        let fps: Vec<f32> = data.sequences.iter().map(|s| s.fps).collect();
        assert_eq!(fps, [30.0, 20.0, 20.0, 22.0, 20.0, 20.0, 22.0]);
        let frames: Vec<u32> = data.sequences.iter().map(|s| s.frames).collect();
        assert_eq!(frames, [1, 107, 107, 107, 101, 107, 107]);
        assert!(!data.sequences[0].looping);
        assert!(data.sequences[1..].iter().all(|s| s.looping));

        // Every sequence has one track per bone; a track is either empty
        // (bone static) or carries exactly `frames` keys with sane times.
        for seq in &data.sequences {
            assert_eq!(seq.tracks.len(), data.bones.len());
            for track in &seq.tracks {
                assert!(
                    track.keys.is_empty() || track.keys.len() == seq.frames as usize,
                    "{}: {} keys for {} frames",
                    seq.label,
                    track.keys.len(),
                    seq.frames
                );
                if let (Some(first), Some(last)) = (track.keys.first(), track.keys.last()) {
                    assert_eq!(first.time, 0.0);
                    assert_eq!(last.time, (seq.frames - 1) as f32 / seq.fps);
                }
            }
        }

        // idle: only the `fan` root is animated — it carries the +90° yaw the
        // static bake applies by hand; every other bone sits at rest.
        let idle = &data.sequences[0];
        for (bi, track) in idle.tracks.iter().enumerate() {
            if bi == 0 {
                assert_eq!(track.keys.len(), 1);
                let yaw = track.keys[0].value[5];
                assert!(
                    (yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-3,
                    "fan rest yaw {yaw}"
                );
            } else {
                assert!(track.keys.is_empty(), "bone {bi} animated in idle");
            }
        }

        // low: the fan root holds its yaw for the whole loop, the blades
        // animate on all three rotation axes, the low button is pressed in.
        let low = &data.sequences[1];
        assert_eq!(low.tracks[0].keys.len(), 107);
        assert!(low.tracks[0]
            .keys
            .iter()
            .all(|k| (k.value[5] - std::f32::consts::FRAC_PI_2).abs() < 1e-3));
        assert_eq!(low.tracks[2].keys.len(), 107);
        assert!(low.tracks[3].keys.is_empty(), "knob must not move in low");
        // Spot-check a non-constant track: blades rot y at frame 4 is a
        // quarter turn (raw 32767 × scale[4]).
        let key = &low.tracks[2].keys[4];
        assert_eq!(key.time, 4.0 / 20.0);
        assert!(
            (key.value[4] - std::f32::consts::FRAC_PI_2).abs() < 1e-3,
            "blades rot y @4 = {}",
            key.value[4]
        );
        // Button low: pos y = rest − 89 × scale (pressed down).
        let pressed = low.tracks[5].keys[0].value[1];
        let expected = data.bones[5].rest[1] - 89.0 * 0.003906369209289551;
        assert!(
            (pressed - expected).abs() < 1e-5,
            "button y {pressed} vs {expected}"
        );

        // swing low: motor and knob sway (101 keys, non-constant).
        let swing = &data.sequences[4];
        assert_eq!(swing.tracks[1].keys.len(), 101);
        assert_eq!(swing.tracks[3].keys.len(), 101);
        assert_ne!(swing.tracks[1].keys[1].value, swing.tracks[1].keys[0].value);
        assert_ne!(swing.tracks[3].keys[1].value, swing.tracks[3].keys[0].value);
    }

    /// Raw standfan.mdl bytes plus the offsets needed to poke the texture
    /// record and to re-read pixel/palette data independently of the parser.
    /// Returns `(bytes, texture_record, pixel_off, palette_off, num_pixels)`.
    fn standfan_fixture(dir: &std::path::Path) -> (Vec<u8>, usize, usize, usize, usize) {
        let bytes = std::fs::read(dir.join("standfan.mdl")).expect("read standfan.mdl");
        let record = u32::from_le_bytes(
            bytes[HDR_TEXTURE_INDEX..HDR_TEXTURE_INDEX + 4]
                .try_into()
                .unwrap(),
        ) as usize;
        let width = u32::from_le_bytes(bytes[record + 68..record + 72].try_into().unwrap());
        let height = u32::from_le_bytes(bytes[record + 72..record + 76].try_into().unwrap());
        let pixel_off =
            u32::from_le_bytes(bytes[record + 76..record + 80].try_into().unwrap()) as usize;
        let num_pixels = (width * height) as usize;
        (bytes, record, pixel_off, pixel_off + num_pixels, num_pixels)
    }

    /// Masked-flag decode on the real standfan texture: parsing the file and
    /// the same bytes with only the masked flag cleared must differ exactly
    /// at palette-index-255 texels — transparent RGB-zeroed vs opaque
    /// palette RGB — and nowhere else.
    #[test]
    fn texture_mask_flag_decodes_binary_alpha() {
        let Some(dir) = models_dir() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        let (mut bytes, record, pixel_off, palette_off, num_pixels) = standfan_fixture(&dir);
        let masked = parse(&bytes, "standfan.mdl", StaticBasis::ForwardY)
            .expect("standfan parses")
            .textures
            .remove(0);

        // Clear only the masked bit of the texture record flags.
        let flags_off = record + 64;
        let flags = u32::from_le_bytes(bytes[flags_off..flags_off + 4].try_into().unwrap());
        bytes[flags_off..flags_off + 4].copy_from_slice(&(flags & !STUDIO_NF_MASKED).to_le_bytes());

        let plain = parse(&bytes, "standfan.mdl", StaticBasis::ForwardY)
            .expect("flag-cleared standfan parses")
            .textures
            .remove(0);
        assert_eq!(masked.rgba.len(), plain.rgba.len());

        let (mut seen_mask, mut seen_opaque) = (false, false);
        for (i, &idx) in bytes[pixel_off..pixel_off + num_pixels].iter().enumerate() {
            let m = &masked.rgba[i * 4..i * 4 + 4];
            let p = &plain.rgba[i * 4..i * 4 + 4];
            if idx == 255 {
                seen_mask = true;
                assert_eq!(
                    m,
                    &[0, 0, 0, 0],
                    "masked texel {i}: transparent, RGB zeroed"
                );
                let c = 255 * 3;
                assert_eq!(
                    p,
                    &[
                        bytes[palette_off + c],
                        bytes[palette_off + c + 1],
                        bytes[palette_off + c + 2],
                        255
                    ],
                    "unmasked texel {i}: palette RGB, opaque"
                );
            } else {
                seen_opaque = true;
                assert_eq!(m, p, "texel {i} must not depend on the mask flag");
                assert_eq!(m[3], 255, "opaque texel {i} (index {idx})");
            }
        }
        assert!(
            seen_mask && seen_opaque,
            "fixture must exercise both a mask and an opaque texel"
        );
    }
}
