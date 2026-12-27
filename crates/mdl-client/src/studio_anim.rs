//! Skinned StudioModel path: `.mdl` bones and sequences → engine animation
//! resources (`v1:anim:skeleton_build`, `v1:anim:bind_set`,
//! `v1:anim:animation_build`), client entities with `SkinnedMesh3D` +
//! `AnimationPlayer` under the replicated `StudioModel` entity; the bone
//! palettes are written by the engine playback system, sequence and gait
//! selection are the replicated hot `StudioAnim { sequence, gait_sequence }`
//! component. The gait rides `AnimationPlayer.upper[0]` on the lower-body
//! joint mask, stride-clocked by the client-measured plane speed
//! (`sync_sequences`; `0` = absent — the legs stay on the base clip).
//!
//! Differences from the static path (`crate::visual::load_studio_model`):
//!
//! * Vertex buffer is the 64-byte `legacy_skinned` layout
//!   (position/normal/uv + joints uint4 + weights float4). Rigid MDLs bind
//!   one bone per vertex (`JOINTS_0` from the submodel vertinfo, weights
//!   `(1,0,0,0)`). PrimeXT weighted MDLs (`STUDIO_HAS_BONEINFO` +
//!   `STUDIO_HAS_BONEWEIGHTS` header flags) carry four normalized
//!   joint/weight pairs per vertex/normals (`blendvertinfoindex` /
//!   `blendnorminfoindex`) and the true inverse bind
//!   (`mstudioboneinfo_t.poseToBone`); their stored vertices/normals are
//!   already in MODEL space (pre-skinned), so the rest-world bake is skipped
//!   and the palette is `pose ∘ poseToBone` — one transform, no double
//!   application (see `gold_mdl_common::weights`).
//! * Positions/normals are built from the RAW file data in model space
//!   WITHOUT the temporary +90° yaw the static parser bakes into the vertices
//!   (`[-y, x, z]`). No yaw compensation is needed in the skeleton root/entity
//!   and none is done on purpose: the +90° yaw lives in the sequences
//!   themselves — `standfan.mdl`'s root bone 0 `fan` animates the yaw channel
//!   (value[5]) with `32767 × scale ≈ +90°` in ALL 7 sequences, so playing any
//!   clip brings the model into the same space the static parser bakes the
//!   vertices into. The only consequence is that while the palette is still
//!   identity (the first frame before the animation system's first tick), the
//!   mesh stands in the raw rest pose.
//! * The `mstudioseqdesc_t` format of pxstudiomdl files is extended to 176
//!   bytes (112 for classic); the fps/flags/numframes offsets match in both,
//!   only animindex differs (92 vs 124) — the stride is detected by
//!   validating the whole table. animvalue values are signed i16 (as in
//!   HLSDK); the span decode is 1:1 with `CalcBonePosition`/`CalcBoneQuaternion`
//!   (s = 0).
//!
//! `player_frame` (StudioModel, set by the spawner; semantics: "legacy player
//! model frame"): player models are authored in a different frame than normal
//! props — origin at the hull center (waist) and +90° yaw. The model is not
//! re-authored: rest/inverse-bind/mesh stay as authored, one rigid frame
//! F = Rz(+90°) + a z lift ≈ +36.64 enters through the clip root keys (palette
//! = F ∘ Xash skinner). Plus the mesh is split into body/head parts by the
//! subtree of the "Bip01 Head" bone (the LocalPlayer mask). See `build_model`
//! / `normalize_player_rig`.
//!
//! Resources are cached per model (path), not per entity: skeleton,
//! inverse-bind palette, clips and skinned meshes are shared by all entities
//! of the model (refcount). The bone buffer is per ENTITY (each instance has
//! its own palette: different sequences/phases in one buffer would corrupt
//! each other).

use std::collections::{HashMap, HashSet};

use deerpunk_engine_sdk::engine::components::{
    AnimLoopMode, AnimationPlayer, MeshGroup, MultiMesh3D, PoseOverride, SkinnedMesh3D,
    TransformComponent,
};
use deerpunk_engine_sdk::engine::material::{MaterialHandle, MeshUniformAux};
use deerpunk_engine_sdk::engine::resource::mesh::Mesh;
use deerpunk_engine_sdk::engine::resource::mesh_handle::MeshHandle;
use deerpunk_engine_sdk::{Component, EngineApi, EntityId};
use glam::{Mat3, Mat4, Quat, Vec3};
use gold_mdl_common::components::StudioAnim;
use gold_mdl_common::weights::{self, Influence, STUDIO_HAS_BONEINFO, STUDIO_HAS_BONEWEIGHTS};
use gold_mdl_common::{
    decode_tri_stream, submodel_table, MODEL_SIZE, STUDIO_NF_ADDITIVE, STUDIO_NF_UV_COORDS,
};

use crate::visual::StudioVisual;
use crate::yaw::{LookJoint, TwistJoint, YawBones};

#[path = "socket.rs"]
mod socket;
use socket::Socket;

/// Skinned variant of the studio shader (gamedir `shaders/studio_skinned.wgsl`):
/// the same LightDemo light (baked + clustered point) as `studio.wgsl`, but
/// the `skinned` family and the 64-byte vertex layout with a palette at group
/// 0 binding 1.
const SKINNED_SHADER: &str = "file://shaders/studio_skinned.wgsl";
/// Additive variant (`STUDIO_NF_ADDITIVE` textures), see `SKINNED_SHADER`.
const SKINNED_SHADER_ADDITIVE: &str = "file://shaders/studio_skinned_additive.wgsl";

/// Quaternion Rz(+90°) (x, y, z, w): canonicalizes the HL rig into the
/// entity frame (+Y forward at yaw 0) — the same as the [+90° yaw] of the
/// static path.
const RZ90_QUAT: [f32; 4] = [
    0.0,
    0.0,
    std::f32::consts::FRAC_1_SQRT_2,
    std::f32::consts::FRAC_1_SQRT_2,
];

// --- .mdl section offsets (studiohdr_t, see gold-mdl-common) ---------------

const HDR_NUM_BONES: usize = 140;
const HDR_BONE_INDEX: usize = 144;
const HDR_NUM_BONE_CONTROLLERS: usize = 148;
const HDR_BONE_CONTROLLER_INDEX: usize = 152;
const HDR_NUM_SEQ: usize = 164;
const HDR_SEQ_INDEX: usize = 168;
const HDR_NUM_SEQ_GROUPS: usize = 172;
const HDR_NUM_TEXTURES: usize = 180;
const HDR_TEXTURE_INDEX: usize = 184;
const HDR_NUM_SKIN_REF: usize = 192;
const HDR_NUM_SKIN_FAMILIES: usize = 196;
const HDR_SKIN_INDEX: usize = 200;
const HDR_NUM_BODYPARTS: usize = 204;
const HDR_BODYPART_INDEX: usize = 208;
const HEADER_SIZE: usize = 244;
/// `studiohdr_t.flags` @136: PrimeXT weighted-skinning extensions
/// ([`STUDIO_HAS_BONEINFO`] / [`STUDIO_HAS_BONEWEIGHTS`], from
/// `gold_mdl_common::weights`).
const HDR_FLAGS: usize = weights::HDR_FLAGS;

const BONE_SIZE: usize = 112; // name[32] parent flags ctrl[6] value[6] scale[6]
/// `mstudiobonecontroller_t` (GoldSrc v10): `bone type start end unused index`
/// — one `i32` wider than the old SDK header; the 5th int is unused and the
/// 6th carries the driver slot ([`MOUTH_CONTROLLER_SLOT`]).
const BONE_CONTROLLER_SIZE: usize = 24;
/// `mstudiobonecontroller_t.type` bits: local-rotation Euler channels
/// (HLSDK studio.h `STUDIO_XR`/`YR`/`ZR`). A mouth controller carries one.
const STUDIO_XR: u32 = 0x0008;
const STUDIO_YR: u32 = 0x0010;
const STUDIO_ZR: u32 = 0x0020;
/// `mstudiobonecontroller_t.index` slot of the mouth driver: 0..3 are the
/// replicated controller bytes, 4 is driven by the engine's mouth-open value
/// (Xash3D `STUDIO_MOUTH`) — where a lip-sync source maps in.
const MOUTH_CONTROLLER_SLOT: i32 = 4;
const TEXTURE_SIZE: usize = 80; // name[64] flags width height index
const BODYPART_SIZE: usize = 76; // name[64] nummodels base modelindex
const MESH_SIZE: usize = 20; // numtris triindex skinref numnorms flags
const SEQ_STRIDE_CLASSIC: usize = 112;
const SEQ_STRIDE_PX: usize = 176; // pxstudiomdl: extended descriptor

/// 64-byte skinned engine vertex layout (`legacy_skinned`).
const SKINNED_STRIDE: usize = 64;

/// Crossfade between base sequences (idle↔walk etc.).
const SEQ_FADE_SECONDS: f32 = 0.15;

/// `AnimationPlayer.upper` slot of the gait layer (`ANIM_UPPER_LAYERS` = 3;
/// slot 0 is the locomotion mix — aim/look overlays can take the others).
const GAIT_LAYER: usize = 0;
/// Fade between leg states (idle↔stride), as long as the base crossfade.
const GAIT_FADE_SECONDS: f32 = 0.15;
/// Weight the gait layer saturates at. The engine normalizes per-joint
/// blends as `weight / (1 + weight)`, so 255 leaves a <0.5% base residue:
/// visually the gait replaces the leg pose, like GoldSrc's outright
/// gait-bone substitution.
const GAIT_LAYER_WEIGHT: f32 = 255.0;
/// Plane speed clamp of the stride clock: replication teleports and hitches
/// must not whirl the legs (the legacy `gaitframe += movement/linearmovement`
/// is equally bounded by real per-frame movement).
const GAIT_SPEED_MAX: f32 = 1000.0;
/// Usable stride-clock windows: shorter than one tick is quantization noise
/// (the `!(dt >= min)` guard also rejects NaN), longer than half a second is
/// a hitch or scene gap — such windows are dropped and the previous rate and
/// ramp position hold.
const GAIT_DT_MIN: f32 = 1.0 / 240.0;
const GAIT_DT_MAX: f32 = 0.5;

type Matrix3x4 = [[f32; 4]; 3];

const IDENTITY_3X4: Matrix3x4 = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// One vertex in the space the clip pose acts on, for the sole-lift
/// measurement (see `build_clip_keys`).
enum SoleVert {
    /// Rigid: bone index + vertex in the bone's LOCAL space (rest-world
    /// inverse applied to the parsed vertex).
    Rigid(usize, [f32; 3]),
    /// Weighted: vertex in MODEL space (the file stores it pre-skinned),
    /// blended through the file poseToBone matrices.
    Weighted([f32; 3], [u8; 4], [f32; 4]),
}

// --- raw .mdl: bones + sequences + skinned meshes --------------------------

/// One `mstudiobonecontroller_t` entry of the file.
struct MdlBoneController {
    /// Bone the controller bends (MDL order = engine joints).
    bone: u32,
    /// Raw type bitfield; the mouth driver carries one rotation bit
    /// ([`STUDIO_XR`]/[`STUDIO_YR`]/[`STUDIO_ZR`]).
    type_bits: u32,
    /// Controller value at driver 0 / 1 — degrees for rotation types.
    start: f32,
    end: f32,
    /// Driver slot (0..3 controller bytes, 4 = mouth).
    index: i32,
}

struct MdlBone {
    /// Bone name from the file (for the head/neck look driver).
    name: String,
    parent: i16,
    /// File rest values (r, p, y in radians). NOT mutated: they anchor the
    /// animation deltas (`anim = rest + raw·scale`) and the rest poses; even
    /// player_frame leaves them alone (the player-model frame enters through
    /// the clips).
    value: [f32; 6],
    scale: [f32; 6],
    /// Rest local of the bone = bone_local_matrix(value), as in the file.
    /// Source of the skeleton rest pose.
    rest_local: Matrix3x4,
    /// Rest local quaternion (from value), as in the file.
    rest_quat: [f32; 4],
    /// Rest-pose world matrix in the AUTHORED model space, column-vector
    /// semantics, translation in column 3.
    world: Matrix3x4,
}

/// One bone of a CPU-sampled skeleton pose: topology + clip-local transform.
pub struct PosedBone<'a> {
    /// Bone name from the file (match case-insensitively).
    pub name: &'a str,
    /// Parent bone index, `-1` = root.
    pub parent: i16,
    /// Local translation in the parent's frame at the sampled clip time.
    pub pos: [f32; 3],
    /// Local rotation (x, y, z, w Hamilton) in the parent's frame.
    pub quat: [f32; 4],
}

/// One studio sequence, as parsed for the skinned path.
pub struct MdlSeq {
    /// Sequence label (for logs; the 0/1/4 mapping is by index, not label).
    pub label: String,
    pub fps: f32,
    pub looping: bool,
    pub numframes: u32,
    /// `mstudioseqdesc_t.linearmovement.x` — path per cycle (units);
    /// 0 — cycle in place (idle/aim) or the field is un-authored. Drives the
    /// gait clock by distance: rate = v·duration/stride (legacy gaitframe +=
    /// movement/linearmovement). Read at @76 in both descriptor strides;
    /// non-finite/negative counts as absent (0).
    pub stride: f32,
    /// Absolute offset of the sequence's mstudioanim_t block in the file.
    pub animindex: usize,
}

struct SubModel {
    /// Bone of each vertex (vertinfo). Unused when `blend` is set (rigid
    /// fallback only — the GPU path always takes `blend` for a weighted
    /// submodel).
    vertinfo: Vec<u8>,
    /// Vertices/normals baked with the bone rest pose (WITHOUT +90° yaw) for
    /// rigid submodels; already in MODEL space for weighted ones (no bake —
    /// the file stores pre-skinned positions).
    verts: Vec<[f32; 3]>,
    norms: Vec<[f32; 3]>,
    meshes: Vec<RawMesh>,
    /// Weighted submodel: (vertex, normal) influences
    /// (`blendvertinfoindex`/`blendnorminfoindex`), normalized to sum 1,
    /// unused joints zero. `None` — rigid (vertinfo binds one bone).
    blend: Option<(Vec<Influence>, Vec<Influence>)>,
}

struct RawMesh {
    /// (vertex, normal, s, t) corners of the command stream. `s`/`t` are
    /// pixel ST unless [`RawMesh::half_uv`] — then normalized UV_COORDS
    /// decoded from LE IEEE half floats.
    corners: Vec<(u16, u16, f32, f32)>,
    /// Triangles as indices into `corners` (native CW winding of the file).
    tris: Vec<[u16; 3]>,
    skinref: usize,
    /// Texture (family 0) carries `STUDIO_NF_UV_COORDS`: s/t are normalized
    /// half floats, not pixel ST.
    half_uv: bool,
}

struct Bodypart {
    /// Bodypart name from the file (`body`/`legs`/`hands`/`head` for the
    /// player) — the first-person mask disables `hands`/`head` by name
    /// (legacy `FP_HIDE_HANDS_HEAD`).
    name: String,
    base: u32,
    nummodels: u32,
    models: Vec<SubModel>,
}

/// Everything the skinned path needs from one .mdl.
struct MdlAnim {
    inverse_bind: Option<Vec<Matrix3x4>>,
    bones: Vec<MdlBone>,
    /// Bone controllers; the mouth slot is converted into
    /// [`ModelAnim::mouth`] once, at build time.
    controllers: Vec<MdlBoneController>,
    sequences: Vec<MdlSeq>,
    /// Skin-family rows (texture-index remaps).
    skins: Vec<Vec<u16>>,
    bodyparts: Vec<Bodypart>,
    /// (width, height) per texture index — for UV normalization.
    tex_sizes: Vec<(u32, u32)>,
    /// `mstudiotexture_t.flags` per texture index (only the UV_COORDS bit is
    /// consumed here).
    tex_flags: Vec<u32>,
    /// player_frame: the standing constant root lift (bind z − seq 0 frame 0
    /// root z, ≈ the hull-center to standing-sole distance). FALLBACK for
    /// poses with a lifted sole (jumps); the working compensation is now
    /// measured per frame from the sole (`build_clip_keys`).
    /// 0.0 = normalization off.
    root_z_lift: f32,
    /// player_frame: rest/clip roots canonicalized ([`normalize_player_rig`]):
    /// the same Rz(+90°) ∘ local applied to every clip root key as to the
    /// rest local, otherwise the palette (pose ∘ inverse-bind) would not match.
    root_canon: bool,
}

fn angle_quaternion(angles: [f32; 3]) -> [f32; 4] {
    // GoldSrc AngleQuaternion (HLSDK utils/common/mathlib.c): (roll, pitch,
    // yaw) → (x, y, z, w). The signs of the mixed Y/Z terms are critical: the
    // ordinary Rx⊗Ry⊗Rz product matches on single axes (standing clips are
    // almost indistinguishable) but diverges from the authored convention by
    // 100°+ on combined large angles (pelvis/legs in crouch clips) — the model
    // flips inside out.
    let (sy, cy) = (angles[2] * 0.5).sin_cos();
    let (sp, cp) = (angles[1] * 0.5).sin_cos();
    let (sr, cr) = (angles[0] * 0.5).sin_cos();
    [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]
}

fn quaternion_matrix(q: [f32; 4]) -> Matrix3x4 {
    // GoldSrc QuaternionMatrix: the standard rotation matrix R(q) for
    // column-vector `v' = R·v`, translation in column 3.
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

/// `out = parent ∘ local`.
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

/// Invert (R|t) with orthonormal R — the rest bone worlds are purely
/// rotational, no general 3x4 inverse needed.
fn invert_rigid(m: &Matrix3x4) -> Matrix3x4 {
    let mut out = [[0.0f32; 4]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = m[c][r];
        }
    }
    let t = [m[0][3], m[1][3], m[2][3]];
    for r in 0..3 {
        out[r][3] = -(out[r][0] * t[0] + out[r][1] * t[1] + out[r][2] * t[2]);
    }
    out
}

/// Values of all 6 channels of bone `i` at the whole frame `frame` of a
/// sequence (semantics of HLSDK `CalcBonePosition`/`CalcBoneQuaternion` at
/// s = 0): an unanimated channel stays at the bone rest value.
fn sample_bone_value(data: &[u8], seq: &MdlSeq, bone: &MdlBone, i: usize, frame: u32) -> [f32; 6] {
    let mut out = bone.value;
    for ch in 0..6 {
        if let Ok(Some(raw)) = sample_channel(data, seq.animindex, i, ch, frame) {
            out[ch] = bone.value[ch] + raw * bone.scale[ch];
        }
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

fn rotate_vector(m: &Matrix3x4, n: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * n[0] + m[0][1] * n[1] + m[0][2] * n[2],
        m[1][0] * n[0] + m[1][1] * n[1] + m[1][2] * n[2],
        m[2][0] * n[0] + m[2][1] * n[1] + m[2][2] * n[2],
    ]
}

/// String reader with bounds checks (mirror of `Rd` in gold-mdl-common).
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

    fn i32(&self, off: usize) -> Result<i32, String> {
        Ok(i32::from_le_bytes(
            self.span(off, 4, "dword")?.try_into().unwrap(),
        ))
    }

    fn f32(&self, off: usize) -> Result<f32, String> {
        Ok(f32::from_le_bytes(
            self.span(off, 4, "float")?.try_into().unwrap(),
        ))
    }
}

/// Reads the .mdl sections the skinned renderer needs: bones (rest +
/// parents), sequences (fps/flags/frames/animindex, stride 112|176 auto),
/// skin tables and the raw bodypart→submodel data (vertinfo + vertices/
/// normals in the rest pose, WITHOUT +90° yaw). Does not read textures —
/// `gold_mdl_common::load` decodes those.
fn parse_mdl_anim(bytes: &[u8], label: &str) -> Result<MdlAnim, String> {
    let rd = Rd { data: bytes, label };
    if bytes.len() < HEADER_SIZE {
        return Err(rd.err(format!(
            "truncated: {} bytes, need at least the {HEADER_SIZE}-byte header",
            bytes.len()
        )));
    }
    if &bytes[0..4] != b"IDST" {
        return Err(rd.err(format!(
            "bad magic {:?}, expected \"IDST\" (studiomdl v10)",
            String::from_utf8_lossy(&bytes[0..4])
        )));
    }
    let version = rd.u32(4)?;
    if version != 10 {
        return Err(rd.err(format!("unsupported studio version {version}, expected 10")));
    }

    let flags = rd.u32(HDR_FLAGS)?;
    // Weighted skinning needs BOTH PrimeXT bits: bone weights without the
    // boneinfo (poseToBone inverse bind) array cannot be skinned.
    let weighted = flags & STUDIO_HAS_BONEWEIGHTS != 0;
    if weighted && flags & STUDIO_HAS_BONEINFO == 0 {
        return Err(rd.err(
            "STUDIO_HAS_BONEWEIGHTS without STUDIO_HAS_BONEINFO (no poseToBone inverse bind)",
        ));
    }
    let num_bones = rd.u32(HDR_NUM_BONES)? as usize;
    let bone_index = rd.u32(HDR_BONE_INDEX)? as usize;
    let num_seq = rd.u32(HDR_NUM_SEQ)? as usize;
    let seq_index = rd.u32(HDR_SEQ_INDEX)? as usize;
    if rd.u32(HDR_NUM_SEQ_GROUPS)? != 1 {
        return Err(rd.err("multi-group sequences are not supported (animindex is group-relative)"));
    }
    let num_skin_ref = rd.u32(HDR_NUM_SKIN_REF)? as usize;
    let num_skin_families = rd.u32(HDR_NUM_SKIN_FAMILIES)? as usize;
    let skin_index = rd.u32(HDR_SKIN_INDEX)? as usize;
    let num_bodyparts = rd.u32(HDR_NUM_BODYPARTS)? as usize;
    let bodypart_index = rd.u32(HDR_BODYPART_INDEX)? as usize;

    if num_bones == 0 {
        return Err(rd.err("model has no bones — nothing to skin"));
    }
    if num_seq == 0 {
        return Err(rd.err("model has no sequences — nothing to animate"));
    }
    if num_seq > 256 {
        return Err(rd.err(format!("unreasonable sequence count {num_seq}")));
    }

    // --- bones: rest locals (value[6]) + rest world in the raw space -------
    let bone_span = rd.span(bone_index, num_bones * BONE_SIZE, "bone array")?;
    let mut bones: Vec<MdlBone> = Vec::with_capacity(num_bones);
    for i in 0..num_bones {
        let base = i * BONE_SIZE;
        let parent = i32::from_le_bytes(bone_span[base + 32..base + 36].try_into().unwrap());
        let mut value = [0.0f32; 6];
        let mut scale = [0.0f32; 6];
        for j in 0..6 {
            value[j] = f32::from_le_bytes(
                bone_span[base + 64 + j * 4..base + 68 + j * 4]
                    .try_into()
                    .unwrap(),
            );
            scale[j] = f32::from_le_bytes(
                bone_span[base + 88 + j * 4..base + 92 + j * 4]
                    .try_into()
                    .unwrap(),
            );
        }
        let local = bone_local_matrix(&value);
        let world = if parent < 0 {
            local
        } else {
            let parent = parent as usize;
            if parent >= i {
                return Err(rd.err(format!("bone {i} has forward/self parent {parent}")));
            }
            concat_transforms(&bones[parent].world, &local)
        };
        bones.push(MdlBone {
            name: String::from_utf8_lossy(
                bone_span[base..base + 32]
                    .split(|&b| b == 0)
                    .next()
                    .unwrap_or(&[]),
            )
            .into_owned(),
            parent: parent as i16,
            value,
            scale,
            rest_local: local,
            rest_quat: angle_quaternion([value[3], value[4], value[5]]),
            world,
        });
    }

    // --- bone controllers (mouth driver lives at slot 4) --------------------
    let num_controllers = rd.u32(HDR_NUM_BONE_CONTROLLERS)? as usize;
    let controller_index = rd.u32(HDR_BONE_CONTROLLER_INDEX)? as usize;
    let ctrl_span = rd.span(
        controller_index,
        num_controllers * BONE_CONTROLLER_SIZE,
        "bone controller array",
    )?;
    let mut controllers = Vec::with_capacity(num_controllers);
    for i in 0..num_controllers {
        let base = i * BONE_CONTROLLER_SIZE;
        controllers.push(MdlBoneController {
            bone: u32::from_le_bytes(ctrl_span[base..base + 4].try_into().unwrap()),
            type_bits: u32::from_le_bytes(ctrl_span[base + 4..base + 8].try_into().unwrap()),
            start: f32::from_le_bytes(ctrl_span[base + 8..base + 12].try_into().unwrap()),
            end: f32::from_le_bytes(ctrl_span[base + 12..base + 16].try_into().unwrap()),
            // unused @16, driver slot @20 (GoldSrc v10 layout).
            index: i32::from_le_bytes(ctrl_span[base + 20..base + 24].try_into().unwrap()),
        });
    }

    // --- sequences: stride 112 (classic) or 176 (pxstudiomdl) --------------
    // fps/flags/numframes are at the same offsets in both, animindex differs
    // (92 vs 124). Validate the WHOLE table: label, fps, frames, animindex
    // inside the file.
    let mut seq_stride = 0usize;
    let mut animindex_off = 0usize;
    'stride: for (stride, aoff) in [(SEQ_STRIDE_CLASSIC, 92usize), (SEQ_STRIDE_PX, 124usize)] {
        let Ok(table) = rd.span(seq_index, num_seq * stride, "sequence table") else {
            continue;
        };
        let mut ok = num_seq > 0;
        for s in 0..num_seq {
            let q = s * stride;
            let label_ok = table[q..q + 32]
                .split(|&b| b == 0)
                .next()
                .is_some_and(|l| l.iter().all(|&b| (0x20..0x7f).contains(&b)));
            let fps = f32::from_le_bytes(table[q + 32..q + 36].try_into().unwrap());
            let numframes = u32::from_le_bytes(table[q + 56..q + 60].try_into().unwrap());
            let fps = gold_mdl_common::playback_fps(fps, numframes);
            let animindex =
                u32::from_le_bytes(table[q + aoff..q + aoff + 4].try_into().unwrap()) as usize;
            if !label_ok
                || !fps.is_finite()
                || fps <= 0.0
                || fps > 1000.0
                || numframes == 0
                || numframes > 100_000
                || animindex == 0
                || animindex + num_bones * 12 > bytes.len()
            {
                ok = false;
                break;
            }
        }
        if ok {
            seq_stride = stride;
            animindex_off = aoff;
            break 'stride;
        }
    }
    if seq_stride == 0 {
        return Err(rd.err("sequence table does not decode as 112- or 176-byte descriptors"));
    }
    let mut sequences = Vec::with_capacity(num_seq);
    for s in 0..num_seq {
        let q = seq_index + s * seq_stride;
        let label = String::from_utf8_lossy(
            rd.span(q, 32, "sequence label")?
                .split(|&b| b == 0)
                .next()
                .unwrap_or(&[]),
        )
        .into_owned();
        let flags = rd.u32(q + 36)?;
        let numframes = rd.u32(q + 56)?;
        let fps = gold_mdl_common::playback_fps(rd.f32(q + 32)?, numframes);
        let animindex = rd.u32(q + animindex_off)? as usize;
        // linearmovement.x at @76 in both strides.
        let stride = rd.f32(q + 76).unwrap_or(0.0);
        let stride = if stride.is_finite() && stride > 0.0 {
            stride
        } else {
            0.0
        };
        // Flag bit 0 = STUDIO_LOOPING (as in HLSDK studio.h).
        sequences.push(MdlSeq {
            label,
            fps,
            looping: flags & 1 != 0,
            numframes,
            stride,
            animindex,
        });
    }

    // --- texture sizes (for UVs; RGBA decode stays in gold-mdl-common) -----
    let num_textures = rd.u32(HDR_NUM_TEXTURES)? as usize;
    let texture_index = rd.u32(HDR_TEXTURE_INDEX)? as usize;
    let tex_span = rd.span(texture_index, num_textures * TEXTURE_SIZE, "texture array")?;
    let mut tex_sizes = Vec::with_capacity(num_textures);
    let mut tex_flags = Vec::with_capacity(num_textures);
    for i in 0..num_textures {
        let base = i * TEXTURE_SIZE;
        let width = u32::from_le_bytes(tex_span[base + 68..base + 72].try_into().unwrap());
        let height = u32::from_le_bytes(tex_span[base + 72..base + 76].try_into().unwrap());
        tex_sizes.push((width, height));
        tex_flags.push(u32::from_le_bytes(
            tex_span[base + 64..base + 68].try_into().unwrap(),
        ));
    }

    // --- skin families ------------------------------------------------------
    if (num_skin_ref == 0) != (num_skin_families == 0) {
        return Err(rd.err(format!(
            "inconsistent skin table: {num_skin_families} families × {num_skin_ref} refs"
        )));
    }
    if num_skin_ref == 0 {
        return Err(rd.err("model has no skin table — skinned path needs resolved textures"));
    }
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
                row.push(v);
            }
            skins.push(row);
        }
    }

    // Built before the bodypart loop so the loop can push into it directly.
    let mut mdl = MdlAnim {
        inverse_bind: if weighted {
            Some(
                (0..num_bones)
                    .map(|i| {
                        weights::inverse_bind(bytes, i)?.ok_or_else(|| rd.err("missing poseToBone"))
                    })
                    .collect::<Result<_, _>>()?,
            )
        } else {
            None
        },
        bones,
        controllers,
        sequences,
        skins,
        bodyparts: Vec::with_capacity(num_bodyparts),
        tex_sizes,
        tex_flags,
        root_z_lift: 0.0,
        root_canon: false,
    };

    // --- bodyparts → submodels: vertinfo + raw vertices/normals -------------
    // Validate the table range (fields below are read through rd.i32).
    rd.span(
        bodypart_index,
        num_bodyparts * BODYPART_SIZE,
        "bodypart array",
    )?;
    for i in 0..num_bodyparts {
        let base = i * BODYPART_SIZE;
        let name = String::from_utf8_lossy(
            rd.span(bodypart_index + base, 64, &format!("bodypart {i} name"))?
                .split(|&b| b == 0)
                .next()
                .unwrap_or(&[]),
        )
        .into_owned();
        let nummodels = rd.i32(bodypart_index + base + 64)?;
        let group_base = rd.u32(bodypart_index + base + 68)?;
        let model_index = rd.i32(bodypart_index + base + 72)?;
        if group_base == 0 {
            return Err(rd.err(format!("bodypart {i} has base 0")));
        }
        let model_span = submodel_table(bytes, model_index, nummodels)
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
            let vertinfo = rd
                .span(
                    vertinfoindex as usize,
                    numverts,
                    &format!("bodypart {i} submodel {m} vertex bone info"),
                )?
                .to_vec();
            let norminfo = rd
                .span(
                    norminfoindex as usize,
                    numnorms,
                    &format!("bodypart {i} submodel {m} normal bone info"),
                )?
                .to_vec();
            for (which, info) in [("vertex", &vertinfo[..]), ("normal", &norminfo[..])] {
                if let Some(&b) = info.iter().find(|&&b| b as usize >= num_bones) {
                    return Err(rd.err(format!(
                        "bodypart {i} submodel {m}: {which} references bone {b} of {num_bones}"
                    )));
                }
            }
            // PrimeXT weighted submodel: per-vertex/normal four-joint
            // influences; the stored vertices/normals are already in model
            // space (pre-skinned) — the rest-world bake below must be
            // skipped, or every vertex would be double-transformed.
            let blend = if weighted {
                let model_offset = model_index as usize + mbase;
                let vinfl = weights::influences(bytes, model_offset, false)?;
                let ninfl = weights::influences(bytes, model_offset, true)?;
                let (vinfl, ninfl) = match (vinfl, ninfl) {
                    (Some(v), Some(n)) => (v, n),
                    _ => {
                        return Err(rd.err(format!(
                        "bodypart {i} submodel {m}: weighted model has no blend vertex/normal info"
                    )))
                    }
                };
                if vinfl.len() != numverts || ninfl.len() != numnorms {
                    return Err(rd.err(format!(
                        "bodypart {i} submodel {m}: blend info {}v/{}n vs {numverts} verts/{numnorms} norms",
                        vinfl.len(),
                        ninfl.len()
                    )));
                }
                Some((vinfl, ninfl))
            } else {
                None
            };
            // Vertices/normals in the rest pose of the matching bone — as in
            // gold-mdl-common, but WITHOUT the final [-y, x, z] (+90° yaw).
            // Weighted submodels skip the bake (see `blend` above).
            let vert_data = rd.span(
                vertindex as usize,
                numverts * 12,
                &format!("bodypart {i} submodel {m} vertices"),
            )?;
            let mut verts = Vec::with_capacity(numverts);
            for v in 0..numverts {
                let raw: [u8; 12] = vert_data[v * 12..v * 12 + 12].try_into().unwrap();
                let [x, y, z] = [
                    f32::from_le_bytes(raw[0..4].try_into().unwrap()),
                    f32::from_le_bytes(raw[4..8].try_into().unwrap()),
                    f32::from_le_bytes(raw[8..12].try_into().unwrap()),
                ];
                verts.push(if blend.is_some() {
                    [x, y, z]
                } else {
                    transform_point(&mdl.bones[vertinfo[v] as usize].world, [x, y, z])
                });
            }
            let norm_data = rd.span(
                normindex as usize,
                numnorms * 12,
                &format!("bodypart {i} submodel {m} normals"),
            )?;
            let mut norms = Vec::with_capacity(numnorms);
            for n in 0..numnorms {
                let raw: [u8; 12] = norm_data[n * 12..n * 12 + 12].try_into().unwrap();
                let [x, y, z] = [
                    f32::from_le_bytes(raw[0..4].try_into().unwrap()),
                    f32::from_le_bytes(raw[4..8].try_into().unwrap()),
                    f32::from_le_bytes(raw[8..12].try_into().unwrap()),
                ];
                norms.push(if blend.is_some() {
                    [x, y, z]
                } else {
                    rotate_vector(&mdl.bones[norminfo[n] as usize].world, [x, y, z])
                });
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
                if num_skin_ref > 0 && skinref >= num_skin_ref {
                    return Err(rd.err(format!(
                        "bodypart {i} submodel {m} mesh {k}: skinref {skinref} >= {num_skin_ref} skin refs"
                    )));
                }
                // Family 0 decides the texture (and its UV convention); other
                // families only remap to textures sharing the same layout.
                let ti = mdl
                    .skins
                    .first()
                    .and_then(|row| row.get(skinref))
                    .copied()
                    .unwrap_or(0) as usize;
                let half_uv = mdl
                    .tex_flags
                    .get(ti)
                    .is_some_and(|f| f & STUDIO_NF_UV_COORDS != 0);
                let (corners, tris) = decode_tri_stream(
                    bytes,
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
            models.push(SubModel {
                vertinfo,
                verts,
                norms,
                meshes,
                blend,
            });
        }
        mdl.bodyparts.push(Bodypart {
            name,
            base: group_base,
            nummodels: nummodels as u32,
            models,
        });
    }

    Ok(mdl)
}

// --- sequence frames → clips -----------------------------------------------

/// Value of channel `ch` of bone `bone` at the whole frame `frame` of a
/// sequence (semantics of HLSDK `CalcBonePosition`/`CalcBoneQuaternion` at
/// s = 0): `None` — the channel is unanimated (offset 0), use the rest value.
fn sample_channel(
    data: &[u8],
    animindex: usize,
    bone: usize,
    ch: usize,
    frame: u32,
) -> Result<Option<f32>, String> {
    let base = animindex + bone * 12;
    let off = u16::from_le_bytes(
        data.get(base + ch * 2..base + ch * 2 + 2)
            .ok_or("anim block out of range")?
            .try_into()
            .unwrap(),
    );
    if off == 0 {
        return Ok(None);
    }
    let mut p = base + off as usize;
    let mut k = frame;
    // Spans (valid, total): walk while the frame is outside the current span.
    while p + 2 <= data.len() {
        let header = u16::from_le_bytes(data[p..p + 2].try_into().unwrap());
        let valid = (header & 0xFF) as u32;
        let total = (header >> 8) as u32;
        if total == 0 {
            break; // corrupt tail — hold the last value
        }
        if total <= k {
            k -= total;
            p += 2 + valid as usize * 2;
            continue;
        }
        // Frame inside the span: values start at the 1st u16 after the header;
        // beyond valid — the last valid one (hold).
        let idx = k.min(valid.saturating_sub(1)) as usize;
        let value = i16::from_le_bytes(data[p + 2 + idx * 2..p + 4 + idx * 2].try_into().unwrap());
        return Ok(Some(value as f32));
    }
    Ok(Some(0.0)) // data ended before the frame — zero delta
}

// The authored mesh and rest transforms are identical for every sequence.
fn sole_vertices(mdl: &MdlAnim) -> Vec<SoleVert> {
    if !mdl.root_canon {
        return Vec::new();
    }
    let mut rest_hl: Vec<Matrix3x4> = Vec::with_capacity(mdl.bones.len());
    for bone in &mdl.bones {
        let local = bone_local_matrix(&bone.value);
        rest_hl.push(if bone.parent < 0 {
            local
        } else {
            concat_transforms(&rest_hl[bone.parent as usize], &local)
        });
    }
    // Every vertex in the space the clip pose acts on (AUTHORED model
    // space, no canon/lift): rigid — the bone-local raw (rest-world
    // inverse applied to the parsed vertex); weighted — the file vertex
    // is already model space, the pose blends through the file
    // poseToBone matrices (`SoleVert::Weighted`).
    let mut raw: Vec<SoleVert> = Vec::new();
    for bp in &mdl.bodyparts {
        for model in &bp.models {
            match &model.blend {
                Some((vinfl, _)) => {
                    for (v, inf) in model.verts.iter().zip(vinfl) {
                        raw.push(SoleVert::Weighted(*v, inf.joints, inf.weights));
                    }
                }
                None => {
                    for (v, &bone) in model.verts.iter().zip(&model.vertinfo) {
                        raw.push(SoleVert::Rigid(
                            bone as usize,
                            transform_point(&invert_rigid(&rest_hl[bone as usize]), *v),
                        ));
                    }
                }
            }
        }
    }
    raw
}

type ClipKeys = (f32, u32, Vec<f32>);

/// Clip keys (12 f32: track i32, time, t xyz, q xyzw, scale xyz) for one
/// sequence: per-frame sampling of every channel of every bone, 1:1 with
/// HLSDK `CalcBonePosition`/`CalcBoneQuaternion` at s = 0 (the engine
/// interpolates between keys itself). Signed i16 values × bone.scale +
/// bone.value. Looping sequences get an extra key at `t = duration` with the
/// frame-0 pose — a smooth cycle wrap.
fn build_clip_keys(mdl: &MdlAnim, data: &[u8], seq: usize, raw: &[SoleVert]) -> Option<ClipKeys> {
    let seq = &mdl.sequences[seq];
    let fps = if seq.fps > 0.0 { seq.fps } else { return None };
    let numframes = seq.numframes;
    // GoldSrc loops numframes−1 frames: exporters duplicate frame 0 as the
    // last authored frame, so playing all numframes frames holds the first
    // pose for two frame-times every cycle — the hitch in every loop.
    let loop_frames = if seq.looping {
        numframes.saturating_sub(1).max(1)
    } else {
        numframes
    };
    let duration = loop_frames as f32 / fps;
    if !duration.is_finite() || duration <= 0.0 {
        return None;
    }
    // player_frame: the file origin = HULL CENTER (lower in a crouch — the
    // center-to-sole distance depends on the pose), the entity origin = FLOOR.
    // So the root lift is measured from POSES: lift(f) = −(min z of the
    // vertices in the authored world of the frame, HLSDK math) — the sole
    // stands on the origin. Poses with a moving sole (jumps/flight: max−min >
    // SOLE_BAND) fall back to the standing constant root_z_lift.
    const SOLE_BAND: f32 = 6.0;
    let sole_lifts: Vec<f32> = if !mdl.root_canon {
        Vec::new()
    } else {
        let n = if seq.looping { loop_frames } else { numframes } as usize;
        let mut sole: Vec<f32> = Vec::with_capacity(n);
        let mut locals: Vec<Matrix3x4> = Vec::with_capacity(mdl.bones.len());
        let (mut lowest, mut highest) = (f32::INFINITY, f32::NEG_INFINITY);
        for f in 0..n {
            locals.clear();
            for (i, bone) in mdl.bones.iter().enumerate() {
                let local = bone_local_matrix(&sample_bone_value(data, seq, bone, i, f as u32));
                locals.push(if bone.parent < 0 {
                    local
                } else {
                    concat_transforms(&locals[bone.parent as usize], &local)
                });
            }
            if let Some(bind) = &mdl.inverse_bind {
                for (pose, inv) in locals.iter_mut().zip(bind) {
                    *pose = concat_transforms(pose, inv);
                }
            }
            let lo = raw
                .iter()
                .map(|r| match r {
                    SoleVert::Rigid(b, p) => transform_point(&locals[*b], *p)[2],
                    SoleVert::Weighted(p, joints, ws) => joints
                        .iter()
                        .zip(ws)
                        .filter(|(_, w)| **w > 0.0)
                        .map(|(&j, w)| w * transform_point(&locals[j as usize], *p)[2])
                        .sum::<f32>(),
                })
                .fold(f32::INFINITY, f32::min);
            lowest = lowest.min(lo);
            highest = highest.max(lo);
            // The range only grows: no remaining frame can turn this jump
            // back into a grounded clip.
            if highest - lowest > SOLE_BAND {
                sole.clear();
                sole.resize(n, mdl.root_z_lift);
                break;
            }
            sole.push(-lo);
        }
        sole
    };
    let root_lift = |b: usize, f: u32| -> f32 {
        if b == 0 && !sole_lifts.is_empty() {
            sole_lifts[(f as usize).min(sole_lifts.len() - 1)]
        } else {
            0.0
        }
    };
    let track_count = mdl.bones.len() as u32;
    let mut keys: Vec<f32> = Vec::new();
    let push_key = |keys: &mut Vec<f32>, track: usize, time: f32, t: [f32; 3], q: [f32; 4]| {
        keys.reserve(12);
        keys.push(f32::from_bits(track as u32));
        keys.push(time);
        keys.extend_from_slice(&t);
        keys.extend_from_slice(&q);
        keys.extend_from_slice(&[1.0, 1.0, 1.0]);
    };
    for (b, bone) in mdl.bones.iter().enumerate() {
        // Is any channel of this bone animated in the sequence?
        let mut animated = [false; 6];
        for (ch, a) in animated.iter_mut().enumerate() {
            let base = seq.animindex + b * 12;
            *a = data
                .get(base + ch * 2..base + ch * 2 + 2)
                .map(|s| u16::from_le_bytes(s.try_into().unwrap()) != 0)
                .unwrap_or(false);
        }
        let sample = |frame: u32| -> [f32; 6] {
            let mut out = bone.value;
            for ch in 0..6 {
                if !animated[ch] {
                    continue;
                }
                if let Ok(Some(raw)) = sample_channel(data, seq.animindex, b, ch, frame) {
                    out[ch] = bone.value[ch] + raw * bone.scale[ch];
                }
            }
            out
        };
        // player_frame: the player-model frame F = Rz(+90°) + lift enters
        // through the root LOCAL (the root of the pose chain ⇒ pose_j = F ∘ W_j
        // for all bones): rotation on the left, translation via [-y, x, z],
        // z lift — measured from the pose sole (sole_lifts, above). Rest/
        // inverse-bind/mesh stay as authored, so the palette =
        // F ∘ (Xash skinner on the raw vertices) 1:1.
        let canon_root = mdl.root_canon && b == 0;
        let push_pose = |keys: &mut Vec<f32>, track: usize, time: f32, v: [f32; 6]| {
            let (t, q) = if canon_root {
                (
                    [-v[1], v[0], v[2]],
                    quat_mul(RZ90_QUAT, angle_quaternion([v[3], v[4], v[5]])),
                )
            } else {
                ([v[0], v[1], v[2]], angle_quaternion([v[3], v[4], v[5]]))
            };
            push_key(keys, track, time, t, q);
        };
        if !animated.iter().any(|&a| a) {
            // Bone not animated: one rest-pose key at t = 0 (a one-key track
            // is a constant).
            push_pose(&mut keys, b, 0.0, bone.value);
            continue;
        }
        if seq.looping {
            // Authored frames 0..loop_frames, then a wrap key with pose 0 at
            // t = duration: the engine wraps the clock without interpolating
            // across the boundary, so the last segment must reach pose 0.
            for f in 0..loop_frames {
                let mut v = sample(f);
                v[2] += root_lift(b, f);
                push_pose(&mut keys, b, f as f32 / fps, v);
            }
            let mut v = sample(0);
            v[2] += root_lift(b, 0);
            push_pose(&mut keys, b, duration, v);
            continue;
        }
        for f in 0..numframes {
            let mut v = sample(f);
            v[2] += root_lift(b, f);
            push_pose(&mut keys, b, f as f32 / fps, v);
        }
    }
    Some((duration, track_count, keys))
}

// Pipeline CPU sampling with owner-thread handle creation. Each lane retains
// at most one queued result, and sequence order is independent of scheduling.
fn prepare_clips(mdl: &MdlAnim, data: &[u8], mut install: impl FnMut(usize, Option<ClipKeys>)) {
    let raw = sole_vertices(mdl);
    let sample = |i| build_clip_keys(mdl, data, i, &raw);
    let count = mdl.sequences.len();
    let lanes = if mdl.root_canon && count >= 8 {
        std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(1).clamp(1, 6))
    } else {
        1
    };
    if lanes == 1 {
        for i in 0..count {
            install(i, sample(i));
        }
        return;
    }
    std::thread::scope(|scope| {
        let receivers: Vec<_> = (0..lanes)
            .map(|lane| {
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                std::thread::Builder::new()
                    .name("mdl-keys".into())
                    .spawn_scoped(scope, move || {
                        for i in (lane..count).step_by(lanes) {
                            if tx.send(sample(i)).is_err() {
                                break;
                            }
                        }
                    })
                    .ok()
                    .map(|_| rx)
            })
            .collect();
        for i in 0..count {
            let keys = match &receivers[i % lanes] {
                Some(rx) => rx.recv().expect("MDL sampling worker stopped"),
                None => sample(i),
            };
            install(i, keys);
        }
    });
}

// --- skinned visual of one model --------------------------------------------

/// Resources of one model (path): skeleton, inverse-bind palette, clips
/// (per sequence, with a looping flag), the skinned visual (ONE per model:
/// all bodygroups in one mesh) and the parsed .mdl (for lazy visual build).
/// Shared by all entities of the model; freed when the refcount drops to 0.
struct ModelAnim {
    skeleton: u32,
    bind: u32,
    joints: usize,
    /// (clip handle, looping) per sequence index 1:1 — every sequence of the
    /// file (non-built clips = 0, error in the log).
    clips: Vec<(u32, bool)>,
    /// Parsed .mdl (bones/sequences/submodels) for the lazy variants.
    mdl: MdlAnim,
    /// Raw .mdl bytes: re-sampled by [`AnimState::posed_look_joints`] (the
    /// engine does not expose the sampled pose, so gold rebuilds the chain's
    /// current-frame worlds itself).
    data: Vec<u8>,
    /// Look-driver bones (head, neck): the biped head and its parent.
    /// `None` — no head (not a biped). Bone order = skeleton joints.
    head_neck: Option<(u32, u32)>,
    /// Mouth-driver joint, converted from the model's bone controller
    /// (`index == 4`). `None` — the model has no mouth-driven joint.
    mouth: Option<MouthJoint>,
    /// Torso twist chain + look pair ([`YawBones`]). `None` — not a biped.
    yaw: Option<YawBones>,
    // Preserve request indices even when a model lacks some joints.
    sockets: Box<[Option<Socket>]>,
    /// "Upper body" mask (subtree of the biped spine: spine chain, arms, neck,
    /// head) for the aim overlay of layers. `None` — no spine (not a biped).
    upper_mask: Option<[u64; 4]>,
    /// "Lower body" mask (both leg subtrees; the root/pelvis ancestors and
    /// the spine subtree stay with the base clip) — the joint mask of the
    /// gait layer. `None` — not a biped: `StudioAnim.gait_sequence` is
    /// ignored (warned once).
    lower_mask: Option<[u64; 4]>,
    /// Model visual (ONE per model: all bodygroups in one mesh, groups as
    /// index ranges, masks per (body, skin)). `None` = not built yet; empty
    /// tables = poisoned (build failed).
    visual: Option<SkinnedVisual>,
    refs: usize,
}

struct SkinnedVisual {
    base: StudioVisual,
    /// Resolved embedded texture per group (after skin-family remapping).
    group_textures: Vec<usize>,
    /// Sparse decorations share the vertex buffer, not hundreds of hidden
    /// scene rows per instance. The boxed tables live as long as the model.
    compact: HashMap<(u32, u32), Box<[MeshGroup]>>,
}

impl SkinnedVisual {
    fn groups_with_overrides(
        &self,
        overrides: &[(usize, MaterialHandle)],
    ) -> Option<Box<[MeshGroup]>> {
        if overrides.is_empty() {
            return None;
        }
        let base = self.base.tables[0].as_slice();
        let mut replacements =
            self.group_textures
                .iter()
                .zip(base)
                .enumerate()
                .filter_map(|(i, (&tex_i, group))| {
                    let &(_, material) = overrides.iter().find(|(index, _)| *index == tex_i)?;
                    (material != group.material).then_some((i, material))
                });

        // No matching changes: use the model's original table directly.
        let (i, material) = replacements.next()?;
        let mut groups: Box<[MeshGroup]> = base.into();
        groups[i].material = material;
        for (i, material) in replacements {
            groups[i].material = material;
        }
        Some(groups)
    }

    fn multimesh_value(
        &mut self,
        body: u32,
        skin: u32,
        fp_hide: bool,
        override_groups: Option<&[MeshGroup]>,
    ) -> MultiMesh3D {
        let mut value = self.base.multimesh_value(0, body, skin, fp_hide);
        if let Some(groups) = override_groups {
            value.groups = groups.as_ptr();
        } else if value.group_count > 64 && !self.base.group_keys.iter().any(|key| key.3) {
            // A first-person mirror needs both masks in the same index space.
            // Leave those models (and dense selections) on the mask-only path.
            let row = &self.base.masks[&(body, skin)];
            let count: u32 = row.iter().map(|bits| bits.count_ones()).sum();
            if (1..=64).contains(&count) {
                let groups = self.compact.entry((body, skin)).or_insert_with(|| {
                    let mut selected = Vec::with_capacity(count as usize);
                    for (word, &bits) in row.iter().enumerate() {
                        let mut bits = bits;
                        while bits != 0 {
                            let index = word * 64 + bits.trailing_zeros() as usize;
                            selected.push(self.base.tables[0][index]);
                            bits &= bits - 1;
                        }
                    }
                    selected.into_boxed_slice()
                });
                value.groups = groups.as_ptr();
                value.group_count = count;
                value.mask = [u64::MAX >> (64 - count), 0, 0, 0];
                value.mask_words = 1;
            }
        }
        value
    }
}

/// Model cache key: path + rig-normalization flag. The bake changes the
/// skeleton/clips/meshes — flag variants do not share resources.
type ModelKey = (String, bool);

/// Skinned visual of one replicated entity.
struct AnimEntry {
    /// Model key (path + player_frame) — mesh/groups/skeleton are per
    /// normalization variant; a (body, skin, fp_hide) change is one mask.
    key: ModelKey,
    /// This entity's bone palette (one for all groups).
    bone_buffer: u32,
    /// Selected variant — compared per frame, a change = one mask.
    body: u32,
    skin: u32,
    /// Mask without the `hands`/`head` bodyparts (LocalPlayer, first person).
    fp_hide: bool,
    overrides: Vec<(usize, MaterialHandle)>,
    /// Immutable while the carrier or its mirror child points here.
    override_groups: Option<Box<[MeshGroup]>>,
    /// Optional second view draws only the parts suppressed by the first-person mask.
    extra_view: Option<(EntityId, Box<[u64]>)>,
    /// Last written `StudioAnim.sequence` value.
    last_sequence: Option<u32>,
    /// Last applied `StudioAnim.gait_sequence` value.
    last_gait: Option<u32>,
    /// Gait layer ramp position (perceived leg blend 0..1); the layer's
    /// weight is [`gait_layer_weight`] of this.
    gait_weight: f32,
    /// Plane speed held across short measurement windows.
    gait_speed: f32,
    /// (scene time, position) of the previous gait pass — the stride-clock
    /// window. `None` until a transform is seen.
    gait_motion: Option<(f32, [f32; 3])>,
}

/// Skinned-path cache; owned by the caller.
pub struct AnimState {
    socket_joints: &'static [&'static str],
    models: HashMap<ModelKey, ModelAnim>,
    entries: HashMap<EntityId, AnimEntry>,
    /// Models already warned about an out-of-range sequence.
    warned_sequence: HashSet<String>,
    /// Models already warned about an unplayable/ignored gait sequence.
    warned_gait: HashSet<String>,
}

impl Default for AnimState {
    fn default() -> Self {
        Self {
            socket_joints: &[],
            models: HashMap::new(),
            entries: HashMap::new(),
            warned_sequence: HashSet::new(),
            warned_gait: HashSet::new(),
        }
    }
}

/// Free the engine resources of a model (clips, skeleton, inverse-bind
/// palette). Meshes are not pinned: entity components reference their handle
/// (engine mesh-adopt), the registry cleans up itself.
fn free_model(api: &EngineApi, model: ModelAnim) {
    for (clip, _) in model.clips {
        if clip != 0 {
            api.anim.animation_free(clip);
        }
    }
    if model.skeleton != 0 {
        api.anim.skeleton_free(model.skeleton);
    }
    if model.bind != 0 {
        api.anim.bind_free(model.bind);
    }
}

impl AnimEntry {
    fn remove_extra_view(&mut self, api: &EngineApi) {
        if let Some((child, _mask)) = self.extra_view.take() {
            if api.client_world.is_alive(child) {
                api.client_world.destroy(child);
            }
        }
    }
}

/// Detach secondary geometry before its palette and group tables disappear.
fn destroy_entry(api: &EngineApi, models: &mut HashMap<ModelKey, ModelAnim>, mut entry: AnimEntry) {
    entry.remove_extra_view(api);
    if entry.bone_buffer != 0 {
        api.bone_buffer.free(entry.bone_buffer);
    }
    if let Some(model) = models.get_mut(&entry.key) {
        model.refs = model.refs.saturating_sub(1);
        if model.refs == 0 {
            let model = models.remove(&entry.key).unwrap();
            free_model(api, model);
        }
    }
}

impl AnimState {
    /// Retain joint chains for CPU attachment sampling in the requested order.
    pub fn with_sockets(joints: &'static [&'static str]) -> Self {
        Self {
            socket_joints: joints,
            ..Self::default()
        }
    }

    /// Show the first-person-hidden parts on a separate render layer without
    /// allocating another palette or evaluating the animation twice.
    pub fn show_hidden_parts(&mut self, api: &EngineApi, entity: EntityId, layer: u32) {
        let Some(entry) = self.entries.get_mut(&entity).filter(|e| e.fp_hide) else {
            return;
        };
        let w = &api.client_world;
        if entry.extra_view.is_none() {
            let Some(visual) = self
                .models
                .get_mut(&entry.key)
                .and_then(|m| m.visual.as_mut())
            else {
                return;
            };
            let groups = entry.override_groups.as_deref();
            let mut full = visual.multimesh_value(entry.body, entry.skin, false, groups);
            let visible = visual.multimesh_value(entry.body, entry.skin, true, groups);
            // SAFETY: both rows are owned by this live visual, with matching group order.
            let (all, first) = unsafe { (full.mask_words_slice(), visible.mask_words_slice()) };
            let extra: Box<[u64]> = all.iter().zip(first).map(|(a, b)| a & !b).collect();
            if extra.len() <= full.mask.len() {
                full.mask[..extra.len()].copy_from_slice(&extra);
            } else {
                full.mask[0] = extra.as_ptr() as u64;
            }
            full.layer_mask = layer;
            let child = w.spawn();
            use deerpunk_engine_sdk::engine::components::TransformComponent;
            w.set(
                child,
                TransformComponent::index(),
                TransformComponent::default(),
            );
            w.set_parent(child, Some(entity));
            w.set(
                child,
                SkinnedMesh3D::index(),
                SkinnedMesh3D::new(entry.bone_buffer),
            );
            w.set(child, MultiMesh3D::index(), full);
            entry.extra_view = Some((child, extra));
        }
        if let Some((child, _)) = &entry.extra_view {
            let id = MeshUniformAux::index();
            if let Some(aux) = w.get::<MeshUniformAux>(entity, id) {
                if w.get::<MeshUniformAux>(*child, id).map(|a| a.value) != Some(aux.value) {
                    w.set(*child, id, aux);
                }
            }
        }
    }

    /// Model-local pose of the primary attachment.
    pub fn socket_pose(&self, api: &EngineApi, entity: EntityId) -> Option<(Vec3, Quat)> {
        self.socket_pose_at(api, entity, 0)
    }

    /// Sample a joint by its index in `with_sockets` before changing the
    /// player's clip/layers/overrides for the next animation tick.
    pub fn socket_pose_at(
        &self,
        api: &EngineApi,
        entity: EntityId,
        index: usize,
    ) -> Option<(Vec3, Quat)> {
        let entry = self.entries.get(&entity)?;
        let socket = self.models.get(&entry.key)?.sockets.get(index)?.as_ref()?;
        let world = &api.client_world;
        let player = world.get(entity, AnimationPlayer::index())?;
        let overrides = world.get(
            entity,
            deerpunk_engine_sdk::engine::components::PoseOverride::index(),
        );
        socket.pose(&player, overrides.as_ref())
    }

    /// Number of built models in the cache — signals the loading screen that
    /// this frame's studio pass loaded nothing new (the "MODELS" marker).
    pub fn models_loaded(&self) -> usize {
        self.models.len()
    }

    /// `true` when no entity has a skinned visual yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Does the entity have a skinned visual (bone buffer). The transform
    /// observer uses this to decide whether to re-sample aux without touching
    /// the mesh/groups/clip.
    pub fn has_entry(&self, e: EntityId) -> bool {
        self.entries.contains_key(&e)
    }

    /// Look-driver bones (head, neck) of the entity's skinned model: biped
    /// head and its parent. No entry/bones — `None` (a prop without a
    /// head gets no look pose).
    pub fn look_bones(&self, e: EntityId) -> Option<(u32, u32)> {
        let key = &self.entries.get(&e)?.key;
        self.models.get(key)?.head_neck
    }

    /// Torso twist chain + look pair of the entity's skinned model (pelvis →
    /// last spine bone below the neck, plus head/neck). No entry / not a biped
    /// — `None`.
    pub fn yaw_bones(&self, e: EntityId) -> Option<&YawBones> {
        let key = &self.entries.get(&e)?.key;
        self.models.get(key)?.yaw.as_ref()
    }

    /// Look joints (head, neck) with axes in each bone's parent frame AS POSED
    /// by the entity's clip `clip` at `time` — the frame the engine applies an
    /// additive `PoseOverride` delta in (see [`posed_look_joints_at`]). The
    /// engine does not expose the sampled pose, so gold re-samples the clip
    /// keys it built. `None` — no entry/clip (the caller keeps the rest-frame
    /// [`YawBones`], a few degrees off while the spine bends).
    pub fn posed_look_joints(
        &self,
        e: EntityId,
        clip: u8,
        time: f32,
    ) -> Option<(LookJoint, LookJoint)> {
        let key = &self.entries.get(&e)?.key;
        let model = self.models.get(key)?;
        let s = model.mdl.sequences.get(clip as usize)?;
        if !(s.fps > 0.0) {
            return None;
        }
        let frame = ((time.max(0.0) * s.fps) as u32).min(s.numframes.saturating_sub(1));
        posed_look_joints_at(&model.mdl, &model.data, clip as usize, frame)
    }

    /// Full skeleton pose for CPU consumers: per-bone topology + the clip-local
    /// (pos, quat) at `(clip, time)`, sampled from the raw .mdl exactly as the
    /// engine palette is (`root_canon` applied; the engine interpolates between
    /// the same integer keys, so this is the pose at the nearest key frame).
    /// `None` — no entry / bad sequence.
    pub fn posed_skeleton(
        &self,
        e: EntityId,
        clip: u8,
        time: f32,
    ) -> Option<impl Iterator<Item = PosedBone<'_>>> {
        let key = &self.entries.get(&e)?.key;
        let model = self.models.get(key)?;
        let s = model.mdl.sequences.get(clip as usize)?;
        if !(s.fps > 0.0) {
            return None;
        }
        let frame = ((time.max(0.0) * s.fps) as u32).min(s.numframes.saturating_sub(1));
        Some(model.mdl.bones.iter().enumerate().map(move |(i, bone)| {
            let v = sample_bone_value(&model.data, s, bone, i, frame);
            let mut quat = angle_quaternion([v[3], v[4], v[5]]);
            let mut pos = [v[0], v[1], v[2]];
            if i == 0 && model.mdl.root_canon {
                quat = quat_mul(RZ90_QUAT, quat);
                pos = [-v[1], v[0], v[2]];
            }
            PosedBone {
                name: &bone.name,
                parent: bone.parent,
                pos,
                quat,
            }
        }))
    }

    /// This entity's per-sequence (clip handle, looping) table, or `None` when
    /// it has no skinned entry.
    pub fn clips(&self, e: EntityId) -> Option<&[(u32, bool)]> {
        let key = &self.entries.get(&e)?.key;
        self.models.get(key).map(|m| m.clips.as_slice())
    }

    /// This entity's parsed sequence table, or `None` when it has no skinned
    /// entry.
    pub fn sequences(&self, e: EntityId) -> Option<&[MdlSeq]> {
        let key = &self.entries.get(&e)?.key;
        self.models.get(key).map(|m| m.mdl.sequences.as_slice())
    }

    /// This entity's "upper body" mask (spine subtree), or `None` when the
    /// model has no spine (not a biped) or the entity has no skinned entry.
    pub fn upper_mask(&self, e: EntityId) -> Option<[u64; 4]> {
        let key = &self.entries.get(&e)?.key;
        self.models.get(key)?.upper_mask
    }

    /// Mouth/lip-sync layer for entity `e` from its model's bone controller
    /// (`index == 4`, the engine's mouth slot — a ZR jaw controller on
    /// scientist/barney, XR on gman): one additive local rotation on the
    /// controller's joint, mapped linearly from `open` over the controller's
    /// `start..end` exactly as GoldSrc maps the mouth byte. Idempotent
    /// read-modify-write of the entity's `PoseOverride`: entries of other
    /// drivers (other joints) are preserved, our previous delta is replaced.
    /// `open <= 0` (or a NaN one) removes our delta; models without a mouth
    /// controller and entities without a skinned entry (call after
    /// [`ensure_entity`]) are no-ops.
    pub fn mouth(&self, api: &EngineApi, e: EntityId, open: f32) {
        let Some(entry) = self.entries.get(&e) else {
            return;
        };
        let Some(model) = self.models.get(&entry.key) else {
            return;
        };
        let Some(mouth) = model.mouth.as_ref() else {
            return;
        };
        let pose_id = PoseOverride::index();
        let mut layer = api
            .client_world
            .get::<PoseOverride>(e, pose_id)
            .unwrap_or_default();
        let removed = remove_joint_entries(&mut layer, mouth.joint);
        if open > 0.0 {
            // Z is the outermost Euler rotation: its delta is independent of
            // the playing clip. Only X/Y need the jaw's current orientation.
            let mut angles = mouth.base;
            if mouth.channel != 2 {
                if let Some(player) = api
                    .client_world
                    .get::<AnimationPlayer>(e, AnimationPlayer::index())
                {
                    if let Some(seq) = model.mdl.sequences.get(player.clip as usize) {
                        let frame =
                            ((player.time * seq.fps) as u32).min(seq.numframes.saturating_sub(1));
                        let joint = mouth.joint as usize;
                        let v = sample_bone_value(
                            &model.data,
                            seq,
                            &model.mdl.bones[joint],
                            joint,
                            frame,
                        );
                        angles = [v[3], v[4], v[5]];
                    }
                }
            }
            layer.push(mouth.joint, mouth_delta(mouth, open, angles), 1.0);
        } else if !removed {
            return; // nothing of ours on the layer — skip the write
        }
        api.client_world.set(e, pose_id, layer);
    }

    /// Joint mask for an explicit bone-name list (case-insensitive), bit `i`
    /// per matching bone in skeleton order — the same caller-joint order as
    /// [`Self::upper_mask`]. `None` — no entry or no name matched.
    pub fn bone_mask(&self, e: EntityId, names: &[String]) -> Option<[u64; 4]> {
        let key = &self.entries.get(&e)?.key;
        let model = self.models.get(key)?;
        let mut mask = [0u64; 4];
        let mut any = false;
        for (i, bone) in model.mdl.bones.iter().enumerate().take(256) {
            if names.iter().any(|n| bone.name.eq_ignore_ascii_case(n)) {
                mask[i / 64] |= 1 << (i % 64);
                any = true;
            }
        }
        any.then_some(mask)
    }

    /// Full reset (scene flush / reconnect / epoch bump): the client entities
    /// are already destroyed by the engine, only buffers and resources remain
    /// to be freed.
    pub fn on_scene_reset_inner(&mut self, api: &EngineApi) {
        for (_, entry) in self.entries.drain() {
            if entry.bone_buffer != 0 {
                api.bone_buffer.free(entry.bone_buffer);
            }
        }
        for (_, model) in self.models.drain() {
            free_model(api, model);
        }
        self.warned_sequence.clear();
        self.warned_gait.clear();
    }

    /// Stream-out/destroy: the client SDK has no OnRemove observer, so entries
    /// of entities the engine destroyed are swept by liveness — the bone buffer
    /// is freed and the model refcount dropped (0 refs frees the model's
    /// clips/skeleton/meshes too).
    pub fn prune(&mut self, api: &EngineApi) {
        if self.entries.is_empty() {
            return;
        }
        let w = &api.client_world;
        let gone: Vec<EntityId> = self
            .entries
            .keys()
            .copied()
            .filter(|&e| !w.is_alive(e))
            .collect();
        for e in gone {
            if let Some(entry) = self.entries.remove(&e) {
                destroy_entry(api, &mut self.models, entry);
            }
        }
    }

    /// The entity no longer needs a skinned visual (StudioAnim disappeared,
    /// the skinned build failed) — remove the bone buffer, return the
    /// refcount. No entry — does nothing.
    pub fn drop_entry(&mut self, api: &EngineApi, e: EntityId) {
        if let Some(entry) = self.entries.remove(&e) {
            // The carrier can outlive the visual. Detach the borrowed group
            // table and palette before releasing their backing resources.
            let w = &api.client_world;
            if w.is_alive(e) {
                w.remove(e, MultiMesh3D::index());
                w.remove(e, AnimationPlayer::index());
                w.remove(e, SkinnedMesh3D::index());
            }
            destroy_entry(api, &mut self.models, entry);
        }
    }
}

/// Skinned visual for entity `e` (StudioModel { path, body, skin,
/// player_frame } + StudioAnim; `fp_hide` — the mask without `hands`/`head`
/// for LocalPlayer). Idempotent: resources are built once; a model/
/// normalization-flag change rebuilds, a (body, skin, fp_hide) change is one
/// mask on the same mesh/groups (the engine's mask-only fast path).
///
/// `overrides` is a complete set of material replacements keyed by resolved
/// embedded texture index (after skin-family remapping), not mesh skinref.
/// Unmatched indices are ignored; if an index repeats, the first wins.
/// Pass `&[]` for the original materials. The caller owns the handles and
/// must keep them valid while bound, with shaders matching the skinned layout.
///
/// `false` — the model could not be prepared (the caller stays on the static path).
#[allow(clippy::too_many_arguments)]
pub fn ensure_entity(
    api: &EngineApi,
    anim: &mut AnimState,
    aux: u32,
    tex_uploaded: &mut HashSet<String>,
    e: EntityId,
    path: &str,
    body: u32,
    skin: u32,
    fp_hide: bool,
    player_frame: bool,
    overrides: &[(usize, MaterialHandle)],
) -> bool {
    let w = &api.client_world;
    let mm_id = MultiMesh3D::index();
    let pose_id = PoseOverride::index();
    let (skinned_mesh_id, anim_player_id, mesh_aux_id) = (
        SkinnedMesh3D::index(),
        AnimationPlayer::index(),
        MeshUniformAux::index(),
    );
    // Baked probe light at the entity position, already packed by the caller
    // (Light Grid first, BSP probe fallback) for `MeshUniform.material_data.y`
    // on the multimesh carrier rows — so the grid sample never double-applies.
    if let Some(entry) = anim.entries.get_mut(&e) {
        if entry.key.0 == path && entry.key.1 == player_frame {
            let mask_changed = entry.body != body || entry.skin != skin || entry.fp_hide != fp_hide;
            let overrides_changed = entry.overrides.as_slice() != overrides;
            if !mask_changed && !overrides_changed {
                return true;
            }
            let Some(visual) = anim
                .models
                .get_mut(&entry.key)
                .and_then(|m| m.visual.as_mut())
            else {
                return false;
            };
            let new_groups = if overrides_changed {
                visual.groups_with_overrides(overrides)
            } else {
                None
            };
            let groups = if overrides_changed {
                new_groups.as_deref()
            } else {
                entry.override_groups.as_deref()
            };
            let table_changed =
                overrides_changed && (groups.is_some() || entry.override_groups.is_some());
            if mask_changed || table_changed {
                let mut value = visual.multimesh_value(body, skin, fp_hide, groups);
                if mask_changed {
                    entry.remove_extra_view(api);
                } else if let Some(current) = w.get::<MultiMesh3D>(e, mm_id) {
                    value.layer_mask = current.layer_mask;
                }
                w.set(e, mm_id, value);
                if let Some((child, _)) = &entry.extra_view {
                    if let Some(mut extra) = w.get::<MultiMesh3D>(*child, mm_id) {
                        extra.groups = value.groups;
                        w.set(*child, mm_id, extra);
                    }
                }
            }
            if overrides_changed {
                // Release the old table only after both components have stopped
                // borrowing it. The renderer detects replacements by pointer.
                entry.override_groups = new_groups;
                entry.overrides.clear();
                entry.overrides.extend_from_slice(overrides);
            }
            entry.body = body;
            entry.skin = skin;
            entry.fp_hide = fp_hide;
            return true;
        }
        // Model (or player_frame variant) changed — rebuild (different
        // mesh/groups/skeleton). The old model's mouth delta lives on its own
        // joint: clear it before the rebuild, or a bone-index reuse across
        // models would inherit it.
        let old_mouth = anim
            .models
            .get(&anim.entries[&e].key)
            .and_then(|m| m.mouth.as_ref())
            .map(|m| m.joint);
        if let Some(joint) = old_mouth {
            if let Some(mut layer) = w.get::<PoseOverride>(e, pose_id) {
                if remove_joint_entries(&mut layer, joint) {
                    w.set(e, pose_id, layer);
                }
            }
        }
        anim.drop_entry(api, e);
    }
    let Some(model) = ensure_model(api, anim, path, player_frame) else {
        return false;
    };
    // The model visual (ONE per model) is built lazily; empty tables =
    // poisoned build — not rebuilt every frame.
    if model.visual.is_none() {
        match build_model_visual(
            api,
            tex_uploaded,
            path,
            &model.mdl,
            &model.data,
            player_frame,
        ) {
            Ok(visual) => {
                model.visual = Some(visual);
            }
            Err(err) => {
                log::error!("[gold-mdl] studio anim '{path}': skinned visual: {err}");
                // Poison — do not rebuild every frame.
                model.visual = Some(SkinnedVisual {
                    base: StudioVisual::poisoned(),
                    group_textures: Vec::new(),
                    compact: HashMap::new(),
                });
                return false;
            }
        }
    }
    let Some(visual) = model.visual.as_mut() else {
        unreachable!("built above");
    };
    if visual.base.is_poisoned() {
        return false;
    }
    let bone_buffer = api.bone_buffer.alloc(model.joints as u32);
    if bone_buffer == 0 {
        log::error!("[gold-mdl] studio anim '{path}': bone buffer alloc failed");
        return false;
    }
    let clip_handles: Vec<u32> = model.clips.iter().map(|&(c, _)| c).collect();
    let player = AnimationPlayer::new(model.skeleton, model.bind, &clip_handles);
    let override_groups = visual.groups_with_overrides(overrides);
    let value = visual.multimesh_value(body, skin, fp_hide, override_groups.as_deref());

    // The engine ticks the animation player and palette on the carrier.
    w.set(e, skinned_mesh_id, SkinnedMesh3D::new(bone_buffer));
    w.set(e, anim_player_id, player);
    if mesh_aux_id != 0 {
        w.set(e, mesh_aux_id, MeshUniformAux { value: aux });
    }
    w.set(e, mm_id, value);
    model.refs += 1;
    anim.entries.insert(
        e,
        AnimEntry {
            key: (path.to_owned(), player_frame),
            bone_buffer,
            body,
            skin,
            fp_hide,
            overrides: overrides.to_vec(),
            override_groups,
            extra_view: None,
            last_sequence: None,
            last_gait: None,
            gait_weight: 0.0,
            gait_speed: 0.0,
            gait_motion: None,
        },
    );
    true
}

/// Reaction to hot `StudioAnim.sequence` (u32) changes: index → clip
/// (1:1, .mdl sequence index), loop mode from the STUDIO_LOOPING flag, clock
/// restart. A sequence without a clip falls back through `fallback` (the
/// caller's policy: e.g. prefer an "idle" clip, else the first built one),
/// which receives the model's clip table and parsed sequences. The
/// `AnimationPlayer` lives on the entity itself (the bone palette is there
/// too — the engine tick reads the pair on the same entity).
///
/// `skip` excludes entities whose playback the caller drives itself (e.g. a
/// client animation graph) — they are not touched, so there is no same-frame
/// competing write to the base clip. That includes the gait: a skipped
/// entity's driver owns `AnimationPlayer.upper` too.
///
/// The gait (`StudioAnim.gait_sequence`, hot like the sequence) rides the
/// same snapshot: it plays the gait clip on `AnimationPlayer.upper[0]` over
/// the model's lower-body joints (the leg subtrees; the root/pelvis
/// ancestors and the spine chain stay with the base clip), ramped in over
/// [`GAIT_FADE_SECONDS`]. `0` = absent — the layer weight decays back to 0
/// and the legs stay on the base clip, i.e. the non-gait behaviour exactly.
/// While a gait is up, the layer's rate clocks the cycle by distance —
/// plane speed ÷ the gait's `linearmovement.x` stride, the speed measured
/// from the entity's interpolated transform (the legacy
/// `gaitframe += movement/linearmovement`), so the feet match the actual
/// displacement at any speed.
pub fn sync_sequences(
    api: &EngineApi,
    anim: &mut AnimState,
    fallback: impl Fn(&[(u32, bool)], &[MdlSeq]) -> Option<(usize, u32, bool)>,
    skip: impl Fn(EntityId) -> bool,
) {
    let w = &api.client_world;
    let studio_anim_id = StudioAnim::index();
    let anim_player_id = AnimationPlayer::index();
    if anim.entries.is_empty() {
        return;
    }
    // Snapshot the sequences before mutating (hot component).
    let snapshot: Vec<(EntityId, u32, u32)> = anim
        .entries
        .keys()
        .copied()
        .filter(|&e| !skip(e))
        .filter_map(|e| {
            w.get::<StudioAnim>(e, studio_anim_id)
                .map(|s| (e, s.sequence, s.gait_sequence))
        })
        .collect();
    for (e, sequence, _) in snapshot.iter().copied() {
        let Some(entry) = anim.entries.get_mut(&e) else {
            continue;
        };
        if entry.last_sequence == Some(sequence) {
            continue;
        }
        let Some(model) = anim.models.get(&entry.key) else {
            continue;
        };
        // Clip key: file sequence index → clip 1:1. A nonexistent, unbuilt or
        // u8-overflowing sequence falls back (first "idle" by name, else the
        // first built clip): a "standing" pose instead of an unset bind pose.
        // last_sequence is remembered regardless — otherwise the fallback
        // would overwrite the player clock every frame.
        let idx_req = sequence as usize;
        let playable = model.clips.len().min(u8::MAX as usize);
        let chosen = match model.clips.get(idx_req) {
            Some(&(clip, looping)) if clip != 0 && idx_req < playable => (idx_req, clip, looping),
            _ => match fallback(&model.clips, &model.mdl.sequences) {
                Some(fallback) => fallback,
                // Neither the requested nor a fallback clip — keep the pose.
                None => continue,
            },
        };
        if chosen.0 != idx_req && anim.warned_sequence.insert(entry.key.0.clone()) {
            log::warn!(
                "[gold-mdl] studio anim '{}': sequence {sequence} not playable \
                 ({} built, {} in file) — falling back to clip {}",
                entry.key.0,
                model.clips.iter().filter(|&&(c, _)| c != 0).count(),
                model.mdl.sequences.len(),
                chosen.0
            );
        }
        let (idx, _clip, looping) = chosen;
        let switching = entry.last_sequence.replace(sequence).is_some();
        let loop_mode = if looping {
            AnimLoopMode::Loop as u8
        } else {
            AnimLoopMode::Once as u8
        };
        if let Some(mut player) = w.get::<AnimationPlayer>(e, anim_player_id) {
            // A newly spawned model has no previous pose. Clip zero can
            // intentionally park an entire decoration outside the map.
            if switching && player.clip != idx as u8 {
                // Short crossfade between sequences (idle↔walk, sit/stand):
                // the engine brings the weight to 1 itself and clears the
                // fields.
                player.fade_from_clip = player.clip;
                player.fade_from_time = player.time;
                player.fade_duration = SEQ_FADE_SECONDS;
                player.fade_weight = 0.0;
            }
            player.clip = idx as u8;
            player.time = 0.0;
            player.loop_mode = loop_mode;
            player.playing = 1;
            w.set(e, anim_player_id, player);
        }
    }

    // Gait pass — every frame, even when the replicated indices are
    // unchanged: the stride clock follows the client-measured plane speed
    // and the leg-state weight ramps over GAIT_FADE_SECONDS. (The engine
    // advances layer clocks itself; only weight/rate/clip are game-owned.)
    let transform_id = TransformComponent::index();
    let time = api.client.scene_time();
    for (e, _, gait) in snapshot.iter().copied() {
        let Some(entry) = anim.entries.get_mut(&e) else {
            continue;
        };
        if gait == 0 && entry.gait_weight == 0.0 {
            entry.last_gait = None;
            entry.gait_motion = None;
            continue;
        }
        let key = &entry.key;
        let Some(model) = anim.models.get(key) else {
            continue;
        };
        let Some(position) = w
            .get::<TransformComponent>(e, transform_id)
            .map(|t| t.position.to_array())
        else {
            continue;
        };
        // Accumulate sub-240 Hz windows instead of discarding every sample
        // on a fast client. A scene-time discontinuity starts a new window.
        let mut dt = 0.0;
        if let Some((start, previous)) = entry.gait_motion {
            let elapsed = time - start;
            if let Some(speed) = gait_speed(previous, position, elapsed) {
                entry.gait_speed = speed;
                dt = elapsed;
            } else if (0.0..GAIT_DT_MIN).contains(&elapsed) && entry.last_gait == Some(gait) {
                continue;
            }
        }
        entry.gait_motion = Some((time, position));
        let want = model.lower_mask.and_then(|mask| {
            gait_layer(gait, entry.gait_speed, &model.clips, &model.mdl.sequences)
                .map(|layer| (mask, layer))
        });
        let target = u32::from(want.is_some()) as f32;
        let step = (dt / GAIT_FADE_SECONDS).min(1.0);
        entry.gait_weight += (target - entry.gait_weight).clamp(-step, step);
        let Some(mut player) = w.get::<AnimationPlayer>(e, anim_player_id) else {
            continue;
        };
        let layer = &mut player.upper[GAIT_LAYER];
        let mut dirty = false;
        if let Some((mask, (clip, loop_mode, rate))) = want {
            if entry.last_gait != Some(gait) {
                // (Re-)select the gait clip: restart the cycle, drive the
                // leg mask, fade in from weight 0.
                layer.clip = clip;
                layer.loop_mode = loop_mode;
                layer.joints = mask;
                layer.time = 0.0;
                dirty = true;
            }
            if (layer.rate - rate).abs() > 1e-3 {
                layer.rate = rate;
                dirty = true;
            }
        } else if gait != 0 && entry.last_gait != Some(gait) {
            // The model cannot play this gait — say why, once per model.
            if anim.warned_gait.insert(key.0.clone()) {
                if model.lower_mask.is_none() {
                    log::warn!(
                        "[gold-mdl] studio anim '{}': gait sequence {gait} ignored — \
                         no biped leg mask",
                        key.0
                    );
                } else {
                    log::warn!(
                        "[gold-mdl] studio anim '{}': gait sequence {gait} not playable \
                         ({} in file) — the legs stay on the base clip",
                        key.0,
                        model.mdl.sequences.len()
                    );
                }
            }
        }
        // The ramp writes only while it moves; at rest the layer sits
        // unchanged (weight 0 skips the layer in the engine entirely).
        let weight = gait_layer_weight(entry.gait_weight);
        if (layer.weight - weight).abs() > 1e-3 {
            layer.weight = weight;
            dirty = true;
        }
        if dirty {
            w.set(e, anim_player_id, player);
        }
        entry.last_gait = Some(gait);
    }
}

/// Model from the cache, built on first access. An error is cached as a
/// "poisoned" record (skeleton = 0) so the file is not re-read every frame
/// (the same trick as the static path's empty group list).
fn ensure_model<'a>(
    api: &EngineApi,
    anim: &'a mut AnimState,
    path: &str,
    player_frame: bool,
) -> Option<&'a mut ModelAnim> {
    let key: ModelKey = (path.to_owned(), player_frame);
    if !anim.models.contains_key(&key) {
        match build_model(api, path, player_frame, anim.socket_joints) {
            Ok(model) => {
                anim.models.insert(key.clone(), model);
            }
            Err(e) => {
                log::error!("[gold-mdl] studio anim model '{path}': {e}");
                anim.models.insert(
                    key.clone(),
                    ModelAnim {
                        skeleton: 0,
                        bind: 0,
                        joints: 0,
                        clips: Vec::new(),
                        mdl: MdlAnim {
                            inverse_bind: None,
                            bones: Vec::new(),
                            controllers: Vec::new(),
                            sequences: Vec::new(),
                            skins: Vec::new(),
                            bodyparts: Vec::new(),
                            tex_sizes: Vec::new(),
                            tex_flags: Vec::new(),
                            root_z_lift: 0.0,
                            root_canon: false,
                        },
                        data: Vec::new(),
                        head_neck: None,
                        mouth: None,
                        yaw: None,
                        sockets: Box::default(),
                        upper_mask: None,
                        lower_mask: None,
                        visual: None,
                        refs: 0,
                    },
                );
            }
        }
    }
    let model = anim.models.get_mut(&key)?;
    if model.skeleton == 0 {
        return None;
    }
    Some(model)
}

/// player_frame: the legacy player-model frame (a pure function — tested on
/// the real nikita.mdl). GoldSrc player models differ from normal studio
/// models by FRAME, not rig: the model is authored with the origin at the
/// hull center (waist; feet at −36.6) and +90° yaw against normal props.
/// One rigid frame F = Rz(+90°), a z lift (bind z − seq 0 root z ≈ +36.64),
/// applied UNIFORMLY through every product of the model: the root rest local
/// (rest_local/rest_quat/world — source of the skeleton rest pose and the
/// inverse-binds), the clip root keys ([`build_clip_keys`]) and the visual
/// vertex bake ([`build_model_visual`]). `value` is not mutated: the file
/// rest anchors the animation deltas.
fn normalize_player_rig(mdl: &mut MdlAnim, bytes: &[u8]) {
    if mdl.bones.is_empty() || mdl.bones[0].parent >= 0 {
        return; // nothing to normalize (not a skeletal rig) — flag silently empty
    }
    let lift = mdl.bones[0].value[2]
        - sample_channel(bytes, mdl.sequences[0].animindex, 0, 2, 0)
            .ok()
            .flatten()
            .map(|raw| mdl.bones[0].value[2] + raw * mdl.bones[0].scale[2])
            .unwrap_or(mdl.bones[0].value[2]);
    // Canonicalize the root rest local: Rz(+90°) ∘ local. For the matrix it is
    // a ROW swap (row0 ← −row1, row1 ← row0), translation via [-y, x, z]; the
    // quaternion is the same left rotation. Both representations of the rest
    // local must describe ONE pose: rest_quat travels into the skeleton rest
    // pose, rest_local into the rest world (inverse-bind palette).
    let root = &mut mdl.bones[0];
    root.rest_quat = quat_mul(RZ90_QUAT, root.rest_quat);
    let [x, y, z] = [
        root.rest_local[0][3],
        root.rest_local[1][3],
        root.rest_local[2][3],
    ];
    let m = root.rest_local;
    root.rest_local = [
        [-m[1][0], -m[1][1], -m[1][2], -y],
        [m[0][0], m[0][1], m[0][2], x],
        [m[2][0], m[2][1], m[2][2], z],
    ];
    mdl.root_z_lift = lift;
    mdl.root_canon = true;
    // Rebuild the rest-world matrices (parse computed them before the
    // mutation; MDL order = parents before children, validated by parse).
    for i in 0..mdl.bones.len() {
        mdl.bones[i].world = if mdl.bones[i].parent < 0 {
            mdl.bones[i].rest_local
        } else {
            let parent = mdl.bones[i].parent as usize;
            concat_transforms(&mdl.bones[parent].world, &mdl.bones[i].rest_local)
        };
    }
}

/// Hamilton quaternion product (x, y, z, w): `a ∘ b`.
fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

/// Mouth-driver joint of a model: the bone-controller entry at slot
/// [`MOUTH_CONTROLLER_SLOT`] whose type carries a rotation bit, converted to
/// what [`AnimState::mouth`] needs — the engine joint (MDL bone order) and
/// the local-rotation delta the controller maps `open` into.
struct MouthJoint {
    /// Engine joint index (MDL bone order).
    joint: u32,
    /// Rotation Euler channel of the controller's type bit (XR→0, YR→1,
    /// ZR→2 — the engine's X/Y/Z precedence).
    channel: usize,
    /// Controller value at `open` 0 / 1, file units (degrees).
    start: f32,
    end: f32,
    /// Rest rotation for entities without an active clip.
    base: [f32; 3],
}

/// Mouth driver of the model: the first bone controller at slot 4 whose type
/// carries a rotation bit (XR/YR/ZR), converted per [`MouthJoint`]. Slot
/// 0..3 entries (e.g. the head aim controller on scientist/barney/gman) are
/// user drivers, not the mouth. `None` — the model has no mouth-driven
/// joint.
fn mouth_joint(mdl: &MdlAnim) -> Option<MouthJoint> {
    let (ctrl, channel) = mdl
        .controllers
        .iter()
        .filter(|&c| c.index == MOUTH_CONTROLLER_SLOT && (c.bone as usize) < mdl.bones.len())
        .find_map(|c| {
            let channel = [(STUDIO_XR, 0usize), (STUDIO_YR, 1), (STUDIO_ZR, 2)]
                .iter()
                .find_map(|&(bit, ch)| (c.type_bits & bit != 0).then_some(ch))?;
            Some((c, channel))
        })?;
    let base = {
        let value = &mdl.bones[ctrl.bone as usize].value;
        [value[3], value[4], value[5]]
    };
    Some(MouthJoint {
        joint: ctrl.bone,
        channel,
        start: ctrl.start,
        end: ctrl.end,
        base,
    })
}

/// `PoseOverride` left-multiplies the sampled rotation. In Z·Y·X order,
/// rotate the controller axis by just the factors to its left.
fn mouth_delta(mouth: &MouthJoint, open: f32, angles: [f32; 3]) -> Quat {
    let value = mouth.start + (mouth.end - mouth.start) * open.clamp(0.0, 1.0);
    let axis = match mouth.channel {
        0 => Quat::from_rotation_z(angles[2]) * (Quat::from_rotation_y(angles[1]) * Vec3::X),
        1 => Quat::from_rotation_z(angles[2]) * Vec3::Y,
        _ => Vec3::Z,
    };
    Quat::from_axis_angle(axis, value.to_radians())
}

/// Drop every layer entry targeting `joint` (compacting the array); `true` —
/// something was dropped.
fn remove_joint_entries(layer: &mut PoseOverride, joint: u32) -> bool {
    let count = (layer.count as usize).min(layer.entries.len());
    let mut kept = 0;
    for i in 0..count {
        if layer.entries[i].bone != joint {
            layer.entries[kept] = layer.entries[i];
            kept += 1;
        }
    }
    if kept == count {
        return false;
    }
    layer.count = kept as u32;
    true
}

/// The numeric suffix identifies a biped instance, not a joint type.
/// Match the complete role so "Spine1" cannot stand in for "Spine".
fn biped_joint(bones: &[MdlBone], role: &str) -> Option<usize> {
    bones.iter().position(|bone| {
        let Some((prefix, name)) = bone.name.split_once(' ') else {
            return false;
        };
        let prefix = prefix.as_bytes();
        name.eq_ignore_ascii_case(role)
            && prefix.len() > 3
            && prefix[..3].eq_ignore_ascii_case(b"bip")
            && prefix[3..].iter().all(u8::is_ascii_digit)
    })
}

fn biped_legs(bones: &[MdlBone]) -> Option<[usize; 2]> {
    let left = biped_joint(bones, "L Leg").or_else(|| biped_joint(bones, "L Thigh"))?;
    let right = biped_joint(bones, "R Leg").or_else(|| biped_joint(bones, "R Thigh"))?;
    let pelvis = bones[left].parent;
    (pelvis >= 0 && pelvis == bones[right].parent).then_some([left, right])
}

/// Look-driver bones: the biped head and its parent, in skeleton order.
fn head_neck_bones(bones: &[MdlBone]) -> Option<(u32, u32)> {
    let head = biped_joint(bones, "Head")?;
    let parent = bones[head].parent;
    (parent >= 0).then_some((head as u32, parent as u32))
}

/// Model axis row `row` (0 = `+X` right, 2 = `+Z` up) expressed in `child`'s
/// PARENT REST frame — the row of the parent's rest world rotation (`Wᵀ·e_row`).
/// Exact for a yaw about the model up (invariant to a parent yaw, the twist);
/// the pitch needs the parent's POSED frame ([`posed_look_joints_at`]). The rest
/// worlds are orthonormal, so the row is unit; a degenerate one is rejected.
fn parent_axis(bones: &[MdlBone], child: usize, row: usize) -> Option<[f32; 3]> {
    let parent = bones[child].parent;
    // No parent: the authored model axes (identity frame).
    let a = if parent < 0 {
        [(row == 0) as u8 as f32, 0.0, (row == 2) as u8 as f32]
    } else {
        let w = bones[parent as usize].world;
        [w[row][0], w[row][1], w[row][2]]
    };
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    (len > 1e-6).then(|| [a[0] / len, a[1] / len, a[2] / len])
}

/// The look joint of `bone`: model up (yaw) and model right (pitch) in its
/// parent REST frame — the yaw half is exact, the pitch half is only a fallback
/// (the parent's POSED frame is what the engine's `delta × sampled` acts in;
/// see [`posed_look_joints_at`]). `None` if either axis is degenerate.
fn look_joint(bones: &[MdlBone], bone: usize) -> Option<LookJoint> {
    Some(LookJoint {
        bone: bone as u32,
        yaw_axis: parent_axis(bones, bone, 2)?,
        pitch_axis: parent_axis(bones, bone, 0)?,
    })
}

/// Look joints with the axes in each bone's PARENT frame AS POSED by sequence
/// `seq` at `frame` — the frame an additive `PoseOverride` delta really acts in
/// (`apply_pose_overrides` left-multiplies the SAMPLED local, i.e. the parent's
/// current-clip frame, not its rest frame: model-up survives a parent yaw but
/// model-right does not, so a rest-frame pitch axis rolls the head). Rebuilds
/// the chain's model-space worlds from the file exactly as the clip does
/// (per-frame GoldSrc pose; the engine interpolates between the same keys).
/// `None` — not a biped / bad sequence / degenerate axis.
fn posed_look_joints_at(
    mdl: &MdlAnim,
    data: &[u8],
    seq: usize,
    frame: u32,
) -> Option<(LookJoint, LookJoint)> {
    let (head, neck) = head_neck_bones(&mdl.bones)?;
    let s = mdl.sequences.get(seq)?;
    // Model-space worlds of the chain root..=neck (MDL order = parents first).
    let mut worlds: Vec<Matrix3x4> = Vec::with_capacity(neck as usize + 1);
    for i in 0..=neck as usize {
        let bone = &mdl.bones[i];
        let v = sample_bone_value(data, s, bone, i, frame);
        let mut q = angle_quaternion([v[3], v[4], v[5]]);
        let (mut tx, ty, tz) = (v[0], v[1], v[2]);
        if i == 0 && mdl.root_canon {
            // Same player_frame canonicalization as [`build_clip_keys`].
            q = quat_mul(RZ90_QUAT, q);
            tx = -v[1];
        }
        let mut local = quaternion_matrix(q);
        local[0][3] = tx;
        local[1][3] = ty;
        local[2][3] = tz;
        let world = if bone.parent < 0 {
            local
        } else {
            concat_transforms(&worlds[bone.parent as usize], &local)
        };
        worlds.push(world);
    }
    let axis = |child: usize, row: usize| -> Option<[f32; 3]> {
        let p = mdl.bones[child].parent;
        if p < 0 {
            return None;
        }
        let w = &worlds[p as usize];
        let a = [w[row][0], w[row][1], w[row][2]];
        let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        (len > 1e-6).then(|| [a[0] / len, a[1] / len, a[2] / len])
    };
    Some((
        LookJoint {
            bone: head,
            yaw_axis: axis(head as usize, 2)?,
            pitch_axis: axis(head as usize, 0)?,
        },
        LookJoint {
            bone: neck,
            yaw_axis: axis(neck as usize, 2)?,
            pitch_axis: axis(neck as usize, 0)?,
        },
    ))
}

/// Torso twist chain of a biped: the pelvis (the bone that roots BOTH legs)
/// up to the last spine bone below the neck, root→head order, plus the
/// head/neck look pair. Each joint carries the model-up axis in its parent
/// frame (see [`parent_axis`]). `None` — not a biped (no legs / no pelvis /
/// the spine does not hang off the pelvis / a degenerate axis). Bone order =
/// skeleton joints.
fn torso_yaw_bones(bones: &[MdlBone]) -> Option<YawBones> {
    let head = biped_joint(bones, "Head")?;
    let neck = bones[head].parent;
    if neck < 0 {
        return None;
    }
    let neck = neck as usize;
    // The pelvis roots both legs: their (common) parent.
    let [left, _] = biped_legs(bones)?;
    let pelvis = bones[left].parent as usize;
    // Chain: walk up from the neck's parent to the pelvis (inclusive), then
    // flip to root→head order. A hierarchy that never reaches the pelvis is
    // not the biped shape we drive.
    let mut chain = Vec::new();
    let mut cur = neck;
    loop {
        let p = bones[cur].parent;
        if p < 0 || chain.len() >= crate::yaw::YAW_CHAIN_MAX {
            return None;
        }
        let p = p as usize;
        chain.push(p as u32);
        if p == pelvis {
            break;
        }
        cur = p;
    }
    chain.reverse();
    // Each joint twists about the model up axis expressed in its parent frame.
    let chain = chain
        .into_iter()
        .map(|bone| parent_axis(bones, bone as usize, 2).map(|axis| TwistJoint { bone, axis }))
        .collect::<Option<Vec<_>>>()?;
    Some(YawBones {
        chain,
        head: look_joint(bones, head)?,
        neck: look_joint(bones, neck)?,
    })
}

/// First-person mask (legacy `FP_HIDE_HANDS_HEAD`): the `hands` and `head`
/// bodyparts are disabled entirely, `body`/`legs` stay visible. Matched by
/// name from the model file, case-insensitive.
fn is_fp_hidden_part(name: &str) -> bool {
    name.eq_ignore_ascii_case("hands") || name.eq_ignore_ascii_case("head")
}

/// Build the resources of one model: skeleton (parents + rest-pose SoA),
/// inverse-bind palette, clips per sequence. The visual (ONE per model) is
/// built lazily in [`build_model_visual`].
fn build_model(
    api: &EngineApi,
    path: &str,
    player_frame: bool,
    socket_joints: &[&str],
) -> Result<ModelAnim, String> {
    let start = std::time::Instant::now();
    let bytes = gold_mdl_common::read_studio(path)?;
    let read_ms = start.elapsed().as_secs_f64() * 1000.0;
    let label = std::path::Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_owned());
    let mut mdl = parse_mdl_anim(&bytes, &label)?;
    let parse_ms = start.elapsed().as_secs_f64() * 1000.0 - read_ms;
    let joints = mdl.bones.len();

    // --- player_frame: the legacy player-model frame -----------------------
    if player_frame {
        normalize_player_rig(&mut mdl, &bytes);
    }

    // --- skeleton: parents (i16, MDL order = depth-first) + rest-pose SoA ---
    let head_neck = head_neck_bones(&mdl.bones);
    let yaw = torso_yaw_bones(&mdl.bones);
    let upper_mask = upper_body_mask(&mdl.bones);
    let lower_mask = lower_body_mask(&mdl.bones, upper_mask);
    let mouth = mouth_joint(&mdl);
    let parents: Vec<i16> = mdl.bones.iter().map(|b| b.parent).collect();
    let elements = joints.div_ceil(4);
    let mut rest_soa = vec![0.0f32; elements * 40];
    for (i, bone) in mdl.bones.iter().enumerate() {
        let (e, l) = (i / 4, i % 4);
        // Rest from the file as authored (player_frame does not touch the
        // rest: the player-model frame enters through the clips).
        let q = bone.rest_quat;
        // translation lanes 0..2, rotation lanes 3..6, scale lanes 7..9
        rest_soa[e * 40 + l] = bone.rest_local[0][3];
        rest_soa[e * 40 + 4 + l] = bone.rest_local[1][3];
        rest_soa[e * 40 + 8 + l] = bone.rest_local[2][3];
        rest_soa[e * 40 + 12 + l] = q[0];
        rest_soa[e * 40 + 16 + l] = q[1];
        rest_soa[e * 40 + 20 + l] = q[2];
        rest_soa[e * 40 + 24 + l] = q[3];
        rest_soa[e * 40 + 28 + l] = 1.0;
        rest_soa[e * 40 + 32 + l] = 1.0;
        rest_soa[e * 40 + 36 + l] = 1.0;
    }
    let skeleton = api.anim.skeleton_build(&parents, &rest_soa, None);
    if skeleton == 0 {
        return Err("skeleton_build failed (see engine log)".into());
    }

    // --- inverse-bind palette ----------------------------------------------
    // PrimeXT weighted model: the file carries the TRUE inverse bind
    // (`mstudioboneinfo_t.poseToBone`) — use it verbatim. The rest-world
    // inverse would double-transform the pre-skinned stored vertices (at the
    // bind pose, pose ∘ poseToBone = I leaves them untouched). The
    // player_frame Rz(+90°) is carried by the clip root keys (pose), not by
    // the palette — one F, no double rotation. Unweighted: inverse
    // (world_rest(j)) in MDL order (the bind-pose palette = identity).
    let inverse_binds: Vec<_> = match &mdl.inverse_bind {
        Some(bind) => bind.iter().map(to_mat4).collect(),
        None => mdl
            .bones
            .iter()
            .map(|b| to_mat4(&b.world).inverse())
            .collect(),
    };
    let bind = api.anim.bind_set(&inverse_binds);
    if bind == 0 {
        api.anim.skeleton_free(skeleton);
        return Err("bind_set failed (see engine log)".into());
    }

    // --- clips for ALL sequences: clip index = sequence index 1:1,
    // AnimationPlayer holds 255 (u8 index), models with a larger table are
    // cut by parse ---------------------------------------------------------
    let mut sockets: Box<[_]> = socket_joints
        .iter()
        .map(|name| Socket::new(&mdl.bones, name))
        .collect();
    let mut clips = Vec::with_capacity(mdl.sequences.len());
    prepare_clips(&mdl, &bytes, |i, keys| {
        let seq = &mdl.sequences[i];
        let built = keys.and_then(|(duration, track_count, keys)| {
            let handle = api.anim.animation_build(duration, track_count, &keys);
            (handle != 0).then_some((handle, duration, keys))
        });
        for socket in sockets.iter_mut().flatten() {
            socket.push_clip(
                seq.fps,
                built
                    .as_ref()
                    .map(|(_, duration, keys)| (*duration, keys.as_slice())),
            );
        }
        match built {
            Some((handle, _, _)) => clips.push((handle, seq.looping)),
            None => {
                log::error!(
                    "[gold-mdl] studio anim '{path}': clip for sequence {i} \
                     ('{}') failed to build — sequence {i} will not play",
                    seq.label
                );
                clips.push((0, seq.looping));
            }
        }
    });
    log::info!(
        "[map-load] mdl={path} read_ms={read_ms:.2} parse_ms={parse_ms:.2} skeleton_clips_ms={:.2}",
        start.elapsed().as_secs_f64() * 1000.0 - read_ms - parse_ms
    );
    Ok(ModelAnim {
        skeleton,
        bind,
        joints,
        clips,
        mdl,
        data: bytes,
        head_neck,
        mouth,
        yaw,
        sockets,
        upper_mask,
        lower_mask,
        visual: None,
        refs: 0,
    })
}

/// Matrix3x4 (row-major, column-vector) → glam Mat4 (columns).
fn to_mat4(m: &Matrix3x4) -> Mat4 {
    Mat4::from_cols_array(&[
        m[0][0], m[1][0], m[2][0], 0.0, //
        m[0][1], m[1][1], m[2][1], 0.0, //
        m[0][2], m[1][2], m[2][2], 0.0, //
        m[0][3], m[1][3], m[2][3], 1.0,
    ])
}

/// Rigid binding lookup (vertinfo bone `i` → joints `[i,0,0,0]`, weights
/// `(1,0,0,0)`) — the same packing as a weighted file, one table.
fn rigid_influence(bone: u8) -> Influence {
    Influence {
        joints: [bone, 0, 0, 0],
        weights: [1.0, 0.0, 0.0, 0.0],
    }
}

/// 32 bytes of JOINTS_0/WEIGHTS_0 for the 64-byte `legacy_skinned` layout:
/// four u32 joint indices and four normalized weight floats.
fn skinning_bytes(inf: &Influence) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (k, w) in inf.weights.iter().enumerate() {
        out[k * 4..k * 4 + 4].copy_from_slice(&u32::from(inf.joints[k]).to_le_bytes());
        out[16 + k * 4..20 + k * 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// Authored attachment offset and its pose in the baked static-mesh basis.
pub struct StaticAttachment {
    pub bone: String,
    pub origin: Vec3,
    pub position: Vec3,
    pub rotation: Quat,
}

pub fn static_attachment(path: &str, index: usize) -> Result<StaticAttachment, String> {
    let bytes = gold_mdl_common::read_studio(path)?;
    let attachment = gold_mdl_common::read_attachment(&bytes, index)?
        .ok_or_else(|| format!("missing attachment {index}"))?;
    let mdl = parse_mdl_anim(&bytes, path)?;
    let bone = &mdl.bones[attachment.bone];
    let m = bone.world;
    let rotation = Quat::from_mat3(&Mat3::from_cols_array(&[
        m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2],
    ]));
    Ok(StaticAttachment {
        bone: bone.name.clone(),
        origin: Vec3::from_array(attachment.origin),
        position: Vec3::from_array(attachment.static_model_position()),
        rotation: Quat::from_array(RZ90_QUAT) * rotation,
    })
}

/// Skinned visual of the model (ONE per model): all bodygroups of all
/// bodyparts in one mesh (64-byte layout). Vertices/normals load AS AUTHORED
/// (HL frame): the player_frame frame (Rz(+90°)+lift) is carried by the
/// PALETTE through the clip root keys ([`build_clip_keys`]) — the geometry
/// needs no bake, pose ∘ inverse-bind rotates the raw vertices itself. One
/// group per (bodypart, variant, skin-family texture) as an index range; the
/// group carries the bodypart FP flag — the LocalPlayer mask disables the
/// `hands`/`head` groups (legacy `FP_HIDE_HANDS_HEAD`) with body/legs
/// visible. Bounds — a conservative box of the whole model (rest-AABB center
/// ± 2·diagonal, 1:1 with the old skinned path: the pose pushes vertices
/// outside the rest-AABB, and the engine culling only sees these bounds).
/// Masks per (body, skin) ± FP bodyparts are computed lazily in
/// [`StudioVisual`]. Reuse the model bytes already loaded for animation.
fn build_model_visual(
    api: &EngineApi,
    tex_uploaded: &mut HashSet<String>,
    path: &str,
    mdl: &MdlAnim,
    data: &[u8],
    player_frame: bool,
) -> Result<SkinnedVisual, String> {
    if mdl.skins.is_empty() {
        return Err("empty skin table".into());
    }
    // RGBA texture decode — the same gold_mdl_common path as the static path.
    let start = std::time::Instant::now();
    let textures = gold_mdl_common::decode_textures(data, path)?;
    let decode_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut upload = std::time::Duration::ZERO;
    let mut materials = vec![None; textures.len()];
    // A model pack can provide lighting for its own skinned surfaces.
    // Keep material lookup local to game content, never traverse a BSP path.
    let pack_shader = path
        .strip_prefix("models/")
        .and_then(|p| p.rsplit_once('/'))
        .map(|(dir, _)| dir)
        .filter(|dir| {
            dir.split('/').all(|s| {
                !s.is_empty()
                    && s.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
            })
        })
        .map(|dir| format!("shaders/models/{dir}/studio_skinned.wgsl"))
        .filter(|p| std::path::Path::new(p).is_file())
        .map(|p| format!("file://{p}"));

    // player_frame: the frame bake into the geometry ([-y, x, z]; the lift
    // lives in the clip root keys) — consistent with the rest/clip
    // canonicalization ([`normalize_player_rig`]).
    let bake = |[x, y, z]: [f32; 3]| -> [f32; 3] {
        if player_frame && mdl.inverse_bind.is_none() {
            [-y, x, z]
        } else {
            [x, y, z]
        }
    };

    // One buffer per model: all bodyparts × all variants back-to-back.
    let mut vertex_bytes: Vec<u8> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut group_keys: Vec<(usize, u32, u32, bool)> = Vec::new();
    let mut bodyparts_meta: Vec<(u32, u32)> = Vec::new();
    let mut groups: Vec<MeshGroup> = Vec::new();
    let mut group_textures = Vec::new();
    // Conservative box of the whole model (see the doc) — shared by all groups.
    let mut mmin = [f32::INFINITY; 3];
    let mut mmax = [f32::NEG_INFINITY; 3];
    for (bi, bp) in mdl.bodyparts.iter().enumerate() {
        // The placeholder keeps group_keys' bodypart index aligned (empty
        // bodyparts carry no groups).
        bodyparts_meta.push(if bp.nummodels == 0 {
            (0, 0)
        } else {
            (bp.base, bp.nummodels)
        });
        if bp.nummodels == 0 {
            continue;
        }
        // First person: the `hands`/`head` bodyparts are disabled entirely
        // (legacy `FP_HIDE_HANDS_HEAD`), `body`/`legs` stay.
        let fp_hide = is_fp_hidden_part(&bp.name);
        for mi in 0..bp.nummodels as usize {
            let Some(sub) = bp.models.get(mi) else {
                continue;
            };
            for mesh in &sub.meshes {
                // The decoder's indices already refer to the corner stream.
                // Connectors can leave a few unused corners, but remapping
                // every index with a linear search costs quadratic load time.
                {
                    let base_v = (vertex_bytes.len() / SKINNED_STRIDE) as u32;
                    let first_index = indices.len() as u32;
                    // Family 0 remap (as in the material loop) → texture size;
                    // half-UV textures store normalized UVs verbatim.
                    let ti0 = mdl
                        .skins
                        .first()
                        .and_then(|row| row.get(mesh.skinref))
                        .copied()
                        .unwrap_or(0) as usize;
                    let (tw, th) = mdl.tex_sizes.get(ti0).copied().unwrap_or((1, 1));
                    let (tw, th) = (tw.max(1) as f32, th.max(1) as f32);
                    for &(vi, ni, s, t) in &mesh.corners {
                        let p = bake(sub.verts[vi as usize]);
                        let n = bake(sub.norms[ni as usize]);
                        // JOINTS_0/WEIGHTS_0: weighted submodels carry the
                        // file blend info (four joints, normalized weights);
                        // rigid ones bind the single vertinfo bone. The
                        // normal index may pick a normal with different blend
                        // bones than the vertex (separate blendnorminfo) —
                        // the GPU path transforms it with the vertex's
                        // palette (standard single-matrix skinning; on
                        // well-authored files the two agree).
                        let skinning = match &sub.blend {
                            Some((vinfl, _)) => skinning_bytes(&vinfl[vi as usize]),
                            None => skinning_bytes(&rigid_influence(sub.vertinfo[vi as usize])),
                        };
                        vertex_bytes.extend_from_slice(&p[0].to_le_bytes());
                        vertex_bytes.extend_from_slice(&p[1].to_le_bytes());
                        vertex_bytes.extend_from_slice(&p[2].to_le_bytes());
                        vertex_bytes.extend_from_slice(&n[0].to_le_bytes());
                        vertex_bytes.extend_from_slice(&n[1].to_le_bytes());
                        vertex_bytes.extend_from_slice(&n[2].to_le_bytes());
                        // STUDIO_NF_UV_COORDS: already normalized half floats —
                        // write verbatim; otherwise pixel ST ÷ texture size.
                        let (u, v) = if mesh.half_uv {
                            (s, t)
                        } else {
                            (s / tw, t / th)
                        };
                        vertex_bytes.extend_from_slice(&u.to_le_bytes());
                        vertex_bytes.extend_from_slice(&v.to_le_bytes());
                        vertex_bytes.extend_from_slice(&skinning);
                        for k in 0..3 {
                            mmin[k] = mmin[k].min(p[k]);
                            mmax[k] = mmax[k].max(p[k]);
                        }
                    }
                    for tri in &mesh.tris {
                        // GoldSrc winding — CW-front; flip to CCW for the renderer.
                        indices.extend_from_slice(&[
                            base_v + tri[0] as u32,
                            base_v + tri[2] as u32,
                            base_v + tri[1] as u32,
                        ]);
                    }
                    let index_count = (mesh.tris.len() * 3) as u32;
                    for (family, row) in mdl.skins.iter().enumerate() {
                        let skinref = mesh.skinref.min(row.len().saturating_sub(1));
                        let tex_i = row[skinref] as usize;
                        let Some(tex) = textures.get(tex_i) else {
                            return Err(format!("part texture {tex_i} out of range"));
                        };
                        let material = if let Some(handle) = materials[tex_i] {
                            handle
                        } else {
                            let uri = format!("mdl://{path}#tex:{tex_i}");
                            if !tex_uploaded.contains(&uri) {
                                let t = std::time::Instant::now();
                                api.textures
                                    .update_texture_fmt(&uri, tex.width, tex.height, &tex.rgba, 0)
                                    .map_err(|e| format!("texture '{uri}': {e}"))?;
                                upload += t.elapsed();
                            }
                            let shader = if tex.flags & STUDIO_NF_ADDITIVE != 0 {
                                SKINNED_SHADER_ADDITIVE
                            } else {
                                pack_shader.as_deref().unwrap_or(SKINNED_SHADER)
                            };
                            let props =
                                format!("[[\"_BaseMap\",\"{}\"]]", gold_common::json_escape(&uri));
                            tex_uploaded.insert(uri);
                            let mat = api.materials.create(shader, "", props.as_bytes());
                            if mat == 0 {
                                return Err(format!("material create failed for part {tex_i}"));
                            }
                            let handle = MaterialHandle(mat);
                            materials[tex_i] = Some(handle);
                            handle
                        };
                        groups.push(MeshGroup {
                            first_index,
                            index_count,
                            vertex_offset: 0,
                            material,
                            // Shared conservative model box: bodyparts deform
                            // with the pose, the per-part rest-AABB is not honest.
                            bounds_min: [0.0; 3], // filled in below
                            bounds_max: [0.0; 3],
                        });
                        group_keys.push((bi, mi as u32, family as u32, fp_hide));
                        group_textures.push(tex_i);
                    }
                }
            }
        }
    }
    if groups.is_empty() {
        return Err("no meshes".into());
    }
    let diag = (mmax[0] - mmin[0]).hypot((mmax[1] - mmin[1]).hypot(mmax[2] - mmin[2]));
    let center = [
        (mmin[0] + mmax[0]) * 0.5,
        (mmin[1] + mmax[1]) * 0.5,
        (mmin[2] + mmax[2]) * 0.5,
    ];
    let bounds_min = [
        center[0] - 2.0 * diag,
        center[1] - 2.0 * diag,
        center[2] - 2.0 * diag,
    ];
    let bounds_max = [
        center[0] + 2.0 * diag,
        center[1] + 2.0 * diag,
        center[2] + 2.0 * diag,
    ];
    for group in &mut groups {
        group.bounds_min = bounds_min;
        group.bounds_max = bounds_max;
    }
    // The mesh is uploaded last: a material/texture failure above leaves no
    // dead GPU handles behind.
    let mut m = Mesh::empty();
    m.vertex_bytes = vertex_bytes;
    m.vertex_size = SKINNED_STRIDE as u32;
    m.indices = indices;
    m.bounds_min = bounds_min;
    m.bounds_max = bounds_max;
    let mesh = api.mesh.create_from_mesh(&m);
    if mesh == MeshHandle::INVALID {
        return Err("mesh upload failed".into());
    }
    log::info!("[map-load] mdl={path} textures={} decode_ms={decode_ms:.2} upload_ms={:.2} visual_ms={:.2}",textures.len(),upload.as_secs_f64()*1000.0,start.elapsed().as_secs_f64()*1000.0);
    Ok(SkinnedVisual {
        base: StudioVisual {
            mesh,
            tables: vec![groups],
            masks: HashMap::new(),
            masks_fp_hidden: HashMap::new(),
            group_keys,
            bodyparts: bodyparts_meta,
            families: mdl.skins.len(),
        },
        group_textures,
        compact: HashMap::new(),
    })
}

/// Parents come before children in MDL order, so one pass suffices.
fn subtree_mask(bones: &[MdlBone], roots: &[usize]) -> [u64; 4] {
    let mut mask = [0u64; 4];
    for (i, bone) in bones.iter().enumerate() {
        if i >= 256 {
            break;
        }
        let parent = bone.parent;
        let covered = roots.contains(&i)
            || (parent >= 0
                && (parent as usize) < i
                && (mask[parent as usize / 64] >> (parent as usize % 64)) & 1 == 1);
        if covered {
            mask[i / 64] |= 1u64 << (i % 64);
        }
    }
    mask
}

/// The aim overlay drives the spine subtree, including arms, neck and head.
fn upper_body_mask(bones: &[MdlBone]) -> Option<[u64; 4]> {
    Some(subtree_mask(bones, &[biped_joint(bones, "Spine")?]))
}

// --- gait (lower-body locomotion overlay) -----------------------------------

/// Leave the pelvis, torso and hip-mounted equipment on the base clip.
fn lower_body_mask(bones: &[MdlBone], upper: Option<[u64; 4]>) -> Option<[u64; 4]> {
    let upper = upper?;
    let roots = biped_legs(bones)?;
    if roots.iter().any(|&i| i >= 256) {
        return None;
    }
    let legs = subtree_mask(bones, &roots);
    legs.iter()
        .zip(upper)
        .all(|(l, u)| l & u == 0)
        .then_some(legs)
}

/// Plane speed (XY; Z is up) over one stride-clock window. `None` — the
/// window is unusable ([`GAIT_DT_MIN`]..[`GAIT_DT_MAX`], NaN-safe): hold the
/// previous rate and freeze the ramp.
fn gait_speed(prev: [f32; 3], now: [f32; 3], dt: f32) -> Option<f32> {
    if !(GAIT_DT_MIN..=GAIT_DT_MAX).contains(&dt) {
        return None;
    }
    let dx = now[0] - prev[0];
    let dy = now[1] - prev[1];
    Some((dx * dx + dy * dy).sqrt() / dt)
}

/// The gait layer for replicated index `gait` at plane `speed`:
/// `(clip index, loop mode, stride rate)`. `None` — layer off: `0` = absent
/// (preserve the non-gait behaviour), or the index is out of range / its
/// clip failed to build (the caller warns once; the legs stay on the base
/// clip). The rate clocks the cycle by distance — plane speed ÷ the
/// sequence's `linearmovement.x` stride, clamped at [`GAIT_SPEED_MAX`]; a
/// gait without an authored path length plays at the authored fps. The rate
/// is quantized to 1/128 (<0.4% clock jitter — invisible) so replicated
/// speed noise does not rewrite the player every frame.
fn gait_layer(
    gait: u32,
    speed: f32,
    clips: &[(u32, bool)],
    sequences: &[MdlSeq],
) -> Option<(u8, u8, f32)> {
    if gait == 0 {
        return None;
    }
    let idx = gait as usize;
    if idx >= u8::MAX as usize {
        return None;
    }
    let (&(handle, looping), seq) = clips.get(idx).zip(sequences.get(idx))?;
    if handle == 0 {
        return None;
    }
    let rate = if seq.stride > 0.0 {
        // The engine clock is in seconds, not cycles. Loop exporters
        // duplicate the first frame at the end (see build_clip_keys).
        let frames = seq.numframes.saturating_sub(u32::from(looping)).max(1);
        let duration = frames as f32 / seq.fps;
        (speed.min(GAIT_SPEED_MAX) * duration / seq.stride * 128.0).round() / 128.0
    } else {
        1.0
    };
    Some((
        idx as u8,
        if looping {
            AnimLoopMode::Loop as u8
        } else {
            AnimLoopMode::Once as u8
        },
        rate,
    ))
}

/// Perceived leg blend `p` (0..1, the ramped [`AnimEntry::gait_weight`]) →
/// engine layer weight. The engine normalizes each joint's blend as
/// `weight / (1 + weight)`, so a linear ramp in the raw weight would flash
/// through its whole visible range in the first frames; this maps the linear
/// ramp onto the normalized blend (`weight/(1+weight) == p·k/(1+k)`),
/// saturating at [`GAIT_LAYER_WEIGHT`].
fn gait_layer_weight(p: f32) -> f32 {
    let p = p.clamp(0.0, 1.0);
    let k = GAIT_LAYER_WEIGHT;
    p * k / (1.0 + k - p * k)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn material_override_visual() -> SkinnedVisual {
        SkinnedVisual {
            base: StudioVisual {
                mesh: MeshHandle(1),
                tables: vec![(0..6)
                    .map(|i| MeshGroup {
                        first_index: i * 3,
                        index_count: 3,
                        material: MaterialHandle(10 + i),
                        bounds_min: [-1.0; 3],
                        bounds_max: [1.0; 3],
                        vertex_offset: 0,
                    })
                    .collect()],
                masks: HashMap::new(),
                masks_fp_hidden: HashMap::new(),
                group_keys: vec![
                    (0, 0, 0, false),
                    (0, 0, 1, false),
                    (1, 0, 0, true),
                    (1, 0, 1, true),
                    (0, 1, 0, false),
                    (0, 1, 1, false),
                ],
                bodyparts: vec![(1, 2), (1, 1)],
                families: 2,
            },
            group_textures: vec![7, 2, 2, 7, 7, 2],
            compact: HashMap::new(),
        }
    }

    #[test]
    fn sparse_selections_keep_ranges_and_materials_across_mask_words() {
        let mut visual = material_override_visual();
        let base = &mut visual.base;
        base.bodyparts = vec![(1, 150), (150, 1)];
        base.families = 1;
        base.group_keys = (0..150).map(|v| (0, v, 0, false)).collect();
        base.group_keys.push((1, 0, 0, false));
        let template = base.tables[0][0];
        base.tables[0] = (0..151)
            .map(|i| MeshGroup {
                first_index: 3 * i,
                material: MaterialHandle(i + 1),
                ..template
            })
            .collect();
        let first = visual.multimesh_value(129, 0, false, None);
        for body in 0..150 {
            let m = visual.multimesh_value(body, 0, false, None);
            assert_eq!((m.group_count, m.mask_words, m.mask[0]), (2, 1, 3));
            // SAFETY: both tables are owned by the live visual.
            let selected = unsafe { m.copy_groups() };
            assert_eq!(selected[0], visual.base.tables[0][body as usize]);
            assert_eq!(selected[1], visual.base.tables[0][150]);
        }
        assert_eq!(
            first.groups,
            visual.multimesh_value(129, 0, false, None).groups
        );
    }

    #[test]
    fn animated_material_overrides_follow_resolved_textures() {
        let visual = material_override_visual();
        assert!(visual.groups_with_overrides(&[]).is_none());
        assert!(visual
            .groups_with_overrides(&[(1, MaterialHandle(90))])
            .is_none());

        let groups = visual
            .groups_with_overrides(&[(2, MaterialHandle(91)), (2, MaterialHandle(92))])
            .unwrap();
        let base = &visual.base.tables[0];
        assert_eq!(groups.len(), base.len());
        for (i, (&group, &original)) in groups.iter().zip(base).enumerate() {
            let expected = match i {
                1 | 2 | 5 => MeshGroup {
                    material: MaterialHandle(91),
                    ..original
                },
                _ => original,
            };
            assert_eq!(group, expected);
        }
        assert_eq!(base[2].material, MaterialHandle(12));
    }

    #[test]
    fn animated_material_overrides_keep_body_skin_and_fp_masks() {
        let mut visual = material_override_visual();
        let groups = visual.groups_with_overrides(&[(2, MaterialHandle(91))]);
        let full = visual.multimesh_value(0, 0, false, groups.as_deref());
        let first_person = visual.multimesh_value(0, 0, true, groups.as_deref());
        let other_family_and_body = visual.multimesh_value(1, 1, true, groups.as_deref());
        assert_eq!(full.groups, first_person.groups);
        assert_eq!(full.groups, other_family_and_body.groups);
        assert_eq!(full.mask[0] & !first_person.mask[0], 1 << 2);
        assert_eq!(first_person.mask[0], 1 << 0);
        assert_eq!(other_family_and_body.mask[0], 1 << 5);

        let changed = visual.groups_with_overrides(&[(2, MaterialHandle(92))]);
        let changed_value = visual.multimesh_value(0, 0, true, changed.as_deref());
        let original = visual.multimesh_value(0, 0, true, None);
        assert_ne!(changed_value.groups, first_person.groups);
        assert_eq!(original.groups, visual.base.tables[0].as_ptr());
        assert_eq!(changed_value.mesh, first_person.mesh);
        assert_eq!(original.mesh, first_person.mesh);
        assert_eq!(changed_value.mask, first_person.mask);
        assert_eq!(original.mask, first_person.mask);
    }

    /// The gamedir root for tests needing real `.mdl` assets; `None` skips.
    fn gamedir() -> Option<std::path::PathBuf> {
        std::env::var_os("GOLD_GAMEDIR").map(std::path::PathBuf::from)
    }

    fn read_mdl(rel: &str) -> Option<Vec<u8>> {
        let path = gamedir()?.join(rel);
        // The model is optional, but a missing or broken sequence group isn't.
        path.is_file()
            .then(|| gold_mdl_common::read_studio(path).expect(rel))
    }

    #[test]
    fn static_casing_has_a_finite_pose_without_an_authored_clock() {
        let Some(mut bytes) = read_mdl("models/shotgunshell.mdl") else {
            return;
        };
        let mdl = parse_mdl_anim(&bytes, "casing").unwrap();
        let (duration, _, keys) = build_clip_keys(&mdl, &bytes, 0, &sole_vertices(&mdl)).unwrap();
        assert!(duration.is_finite() && duration > 0.);
        assert!(!keys.is_empty() && keys.iter().all(|v| v.is_finite()));
        let model =
            gold_mdl_common::load(gamedir().unwrap().join("models/shotgunshell.mdl")).unwrap();
        assert!(!model.parts.is_empty());
        let seq = u32::from_le_bytes(bytes[HDR_SEQ_INDEX..HDR_SEQ_INDEX + 4].try_into().unwrap())
            as usize;
        bytes[seq + 32..seq + 36].copy_from_slice(&0f32.to_le_bytes());
        bytes[seq + 56..seq + 60].copy_from_slice(&2u32.to_le_bytes());
        assert!(parse_mdl_anim(&bytes, "invalid animation").is_err());
    }

    /// Real nikita.mdl — the player model (player_frame is the subject of the
    /// tests below; 40 bones, pxstudiomdl rig).
    fn nikita_mdl() -> Option<(MdlAnim, Vec<u8>)> {
        let bytes = read_mdl("models/player/nikita.mdl")?;
        let mdl = parse_mdl_anim(&bytes, "nikita.mdl").expect("parse nikita.mdl");
        Some((mdl, bytes))
    }

    /// player.mdl — the same rig family (40 bones, 77 sequences, the same
    /// root rest/sequences) — a second model for ground-truth cross-checking.
    fn player_mdl() -> Option<(MdlAnim, Vec<u8>)> {
        let bytes = read_mdl("models/player/player.mdl")?;
        let mdl = parse_mdl_anim(&bytes, "player.mdl").expect("parse player.mdl");
        Some((mdl, bytes))
    }

    /// A real fan map prop: 8 bones, 7 sequences (pxstudiomdl, stride 176).
    fn fan_mdl() -> Option<(MdlAnim, Vec<u8>)> {
        let bytes = read_mdl("models/standfan.mdl")?;
        let mdl = parse_mdl_anim(&bytes, "standfan.mdl").expect("parse standfan.mdl");
        Some((mdl, bytes))
    }

    fn test_bone(name: &str, parent: i16) -> MdlBone {
        let value = [1.0, 2.0, 3.0, 0.1, 0.2, 0.3];
        MdlBone {
            name: name.into(),
            parent,
            value,
            scale: [0.0; 6],
            rest_local: bone_local_matrix(&value),
            rest_quat: angle_quaternion([value[3], value[4], value[5]]),
            world: bone_local_matrix(&value),
        }
    }

    /// One-bone rig for the mouth-extraction unit tests.
    fn mouth_rig() -> MdlAnim {
        MdlAnim {
            inverse_bind: None,
            bones: vec![test_bone("Bone01", -1)],
            controllers: Vec::new(),
            sequences: Vec::new(),
            skins: Vec::new(),
            bodyparts: Vec::new(),
            tex_sizes: Vec::new(),
            tex_flags: Vec::new(),
            root_z_lift: 0.0,
            root_canon: false,
        }
    }

    fn quat_close(a: [f32; 4], b: [f32; 4], eps: f32) -> bool {
        // Allow the double-cover sign flip.
        a.iter().zip(b).all(|(x, y)| (*x - y).abs() < eps)
            || a.iter().zip(b).all(|(x, y)| (*x + y).abs() < eps)
    }

    /// The mouth delta composes exactly — `delta ∘ AQ(base) = AQ(base + value
    /// on the controller's channel)` for every channel (the GoldSrc Euler
    /// composition is NOT the plain axis product, so a wrong multiplication
    /// order or a radian slip diverges on a non-trivial base), 0 maps to the
    /// identity and out-of-range `open` clamps.
    #[test]
    fn mouth_delta_maps_open_and_composes_exactly() {
        for (channel, end_deg) in [(0usize, 30.0f32), (1, 45.0), (2, 20.0)] {
            let base = [0.1, -0.2, 0.3];
            let q = angle_quaternion(base);
            let mouth = MouthJoint {
                joint: 7,
                channel,
                start: 0.0,
                end: end_deg,
                base,
            };
            // open 0 (and clamped negatives) → identity: sampled pose untouched.
            for open in [0.0, -1.0] {
                let composed = quat_mul(mouth_delta(&mouth, open, base).to_array(), q);
                assert!(
                    quat_close(composed, q, 1e-6),
                    "open {open} ch{channel} not identity"
                );
            }
            // open 1 → exactly the controller's end value, open 0.5 → half.
            for (open, deg) in [(1.0, end_deg), (0.5, end_deg / 2.0), (4.0, end_deg)] {
                let mut adjusted = base;
                adjusted[channel] += deg.to_radians();
                let composed = quat_mul(mouth_delta(&mouth, open, base).to_array(), q);
                assert!(
                    quat_close(composed, angle_quaternion(adjusted), 1e-5),
                    "open {open} ch{channel}"
                );
            }
        }
    }

    /// The mouth driver is the slot-4 bone controller with a rotation type
    /// (XR→channel 0, YR→1, ZR→2); controller-byte slots (0..3) and
    /// position/absent types never become the mouth; a bad bone is skipped.
    #[test]
    fn mouth_joint_picks_the_slot4_rotation_controller() {
        let mut mdl = mouth_rig();
        mdl.controllers = vec![
            MdlBoneController {
                bone: 0,
                type_bits: STUDIO_XR,
                start: -60.0,
                end: 60.0,
                index: 0, // head aim — a user slot, not the mouth
            },
            MdlBoneController {
                bone: 0,
                type_bits: STUDIO_ZR,
                start: 0.0,
                end: 20.0,
                index: 4,
            },
        ];
        let mouth = mouth_joint(&mdl).expect("ZR at slot 4");
        assert_eq!(mouth.joint, 0);
        assert_eq!(mouth.channel, 2);
        assert_eq!((mouth.start, mouth.end), (0.0, 20.0));
        assert_eq!(mouth.base, [0.1, 0.2, 0.3]);

        // gman's mouth is XR (channel 0), a YR mouth would be channel 1.
        mdl.controllers[1].type_bits = STUDIO_XR;
        assert_eq!(mouth_joint(&mdl).unwrap().channel, 0);
        mdl.controllers[1].type_bits = STUDIO_YR;
        assert_eq!(mouth_joint(&mdl).unwrap().channel, 1);

        // A position type / no rotation bit at slot 4 is no mouth driver.
        mdl.controllers[1].type_bits = 0x0001; // STUDIO_X: a translation
        assert!(mouth_joint(&mdl).is_none());
        // Moving the only rotation controller to a user slot clears it too.
        mdl.controllers[1].type_bits = STUDIO_XR;
        mdl.controllers[1].index = 0;
        assert!(mouth_joint(&mdl).is_none());
        // An out-of-range bone is skipped instead of panicking.
        mdl.controllers[1].index = 4;
        mdl.controllers[1].bone = 9;
        assert!(mouth_joint(&mdl).is_none());
    }

    /// The canonical GoldSrc talk models: scientist/barney drive the jaw with
    /// a slot-4 ZR controller (0..20° / 0..45°), gman with XR (0..30°); the
    /// head aim controller (slot 0, XR ±60°) exists in the same table and is
    /// correctly NOT the mouth. The extracted delta composes to the exact
    /// controller pose on top of the clip's own animated jaw channels.
    #[test]
    fn real_mouth_models_extract_the_jaw_controller() {
        let cases = [
            ("models/scientist.mdl", "Bone01", 2usize, 20.0f32),
            ("models/barney.mdl", "Bone05", 2, 45.0),
            ("models/gman.mdl", "Dummy25", 0, 30.0),
        ];
        let mut checked = 0;
        for (rel, bone_name, channel, end_deg) in cases {
            let Some(bytes) = read_mdl(rel) else {
                continue;
            };
            let mdl = parse_mdl_anim(&bytes, rel).expect(rel);
            checked += 1;
            let mouth = mouth_joint(&mdl).unwrap_or_else(|| panic!("{rel}: no mouth driver"));
            let bone = &mdl.bones[mouth.joint as usize];
            assert_eq!(bone.name, bone_name, "{rel}");
            assert_eq!(mouth.channel, channel, "{rel}");
            assert_eq!(mouth.start, 0.0, "{rel}");
            assert_eq!(mouth.end, end_deg, "{rel}");
            assert_eq!(
                mouth.base,
                [bone.value[3], bone.value[4], bone.value[5]],
                "{rel}"
            );

            // The head aim controller (slot 0) sits in the same table.
            let head = mdl
                .controllers
                .iter()
                .find(|c| c.index == 0)
                .unwrap_or_else(|| panic!("{rel}: no head controller"));
            assert_eq!(head.type_bits, STUDIO_XR, "{rel}");
            assert_ne!(head.bone, mouth.joint, "{rel}");

            let jaw = mouth.joint as usize;
            for seq in &mdl.sequences {
                for frame in 0..seq.numframes {
                    let mut angles = mouth.base;
                    for (ch, angle) in angles.iter_mut().enumerate() {
                        if let Some(raw) =
                            sample_channel(&bytes, seq.animindex, jaw, ch + 3, frame).unwrap()
                        {
                            *angle += raw * bone.scale[ch + 3];
                        }
                    }
                    let q = angle_quaternion(angles);
                    let delta = mouth_delta(&mouth, 1.0, angles);
                    angles[channel] += end_deg.to_radians();
                    assert!(
                        quat_close(
                            quat_mul(delta.to_array(), q),
                            angle_quaternion(angles),
                            1e-5
                        ),
                        "{rel} seq '{}' frame {frame}: jaw animation lost",
                        seq.label
                    );
                }
            }
        }
        if checked == 0 {
            eprintln!("skipping: GOLD_GAMEDIR unset");
        }
        // A prop without controllers has no mouth driver.
        if let Some((fan, _)) = fan_mdl() {
            assert!(mouth_joint(&fan).is_none());
        }
    }

    /// player_frame measures the legacy player-model frame (lift) and enables
    /// canonicalization of the clip root keys, WITHOUT touching the model:
    /// rest (rest_local/rest_quat/world), inverse-bind and vertices stay
    /// exactly as in the file. The seq 0 clip keys are canonicalized:
    /// Rz(+90°) ∘ rotation, translation [-y, x, z], z lifted by `lift`. The
    /// values are taken from the file independently (python structs).
    #[test]
    fn player_rig_player_frame_normalizes_both_conventions() {
        let Some((mut mdl, bytes)) = nikita_mdl() else {
            return;
        };
        assert_eq!(mdl.bones.len(), 40);
        assert!(
            (mdl.bones[0].value[2] - 39.5261).abs() < 0.01,
            "bind root z"
        );
        assert!(
            (mdl.bones[0].value[5] - (-std::f32::consts::FRAC_PI_2)).abs() < 0.01,
            "bind root yaw"
        );
        normalize_player_rig(&mut mdl, &bytes);
        assert!(mdl.root_canon, "normalization flag");
        // The model is NOT touched: the file rest is in place (animation-delta anchor).
        assert!((mdl.bones[0].value[0] - 0.2338).abs() < 0.01);
        assert!((mdl.bones[0].value[1] - 0.3682).abs() < 0.01);
        // The rest local is canonicalized: yaw 0 (quaternion ≈ identity),
        // translation rotated ([-y, x, z]), z the same.
        let q = mdl.bones[0].rest_quat;
        assert!((q[3] - 1.0).abs() < 1e-3, "rest qw {:?}", q[3]);
        assert!((mdl.bones[0].rest_local[0][3] - (-0.3682)).abs() < 0.01);
        assert!((mdl.bones[0].rest_local[1][3] - 0.2338).abs() < 0.01);
        assert!((mdl.bones[0].rest_local[2][3] - 39.5261).abs() < 0.01);
        // The PREVIOUS BUG was here: rest_local was rewritten with an xy
        // transpose inside each row (= Rz180 at the root) while rest_quat =
        // Rz90∘q — the skeleton rest pose and the inverse-bind palette
        // diverged. Pin: both representations of the rest LOCAL (rotation)
        // match for EVERY bone.
        for (i, bone) in mdl.bones.iter().enumerate() {
            let from_quat = quaternion_matrix(bone.rest_quat);
            let diff = (0..3)
                .flat_map(|r| (0..3).map(move |c| (from_quat[r][c] - bone.rest_local[r][c]).abs()))
                .fold(0.0_f32, f32::max);
            assert!(diff < 1e-4, "bone {i}: rest_quat vs rest_local {diff}");
        }
        // lift = bind z − seq0 z ≈ +36.64.
        assert!(
            (mdl.root_z_lift - 36.6417).abs() < 0.01,
            "lift {:?}",
            mdl.root_z_lift
        );
        // Clip keys of seq 0 (push: [track, time, t3, q4, scale3]): the root
        // of frame 0 is z at the bind height (lift applied), rotation
        // Rz(+90°) (qw ≈ cos 45°), translation rotated: t = [-y, x, z] from
        // the file (−0.3677, 0.2353, 2.884).
        let (duration, _, keys) =
            build_clip_keys(&mdl, &bytes, 0, &sole_vertices(&mdl)).expect("seq0 keys");
        assert!(duration > 0.0);
        assert_eq!(keys[0], f32::from_bits(0), "first key — bone 0");
        assert!(
            (keys[2] - (-0.2353)).abs() < 0.01,
            "clip root tx {}",
            keys[2]
        );
        assert!(
            (keys[3] - (-0.3677)).abs() < 0.01,
            "clip root ty {}",
            keys[3]
        );
        // Sole calibration: root z = root local (2.884) + measured lift
        // (−min z of the frame sole, 36.051) ⇒ the mesh bottom sits exactly
        // on the origin.
        assert!((keys[4] - 38.9355).abs() < 0.02, "clip root z {}", keys[4]);
        assert!(
            (keys[8] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-2,
            "clip root qw (Rz90)"
        );
        // Include additional cycles authored on top of the original rig.
        for i in 0..mdl.sequences.len() {
            assert!(
                build_clip_keys(&mdl, &bytes, i, &sole_vertices(&mdl)).is_some(),
                "seq {i} ('{}') keys",
                mdl.sequences[i].label
            );
        }
    }

    /// Look-driver bones on the real nikita.mdl: "Bip01 Head" = 33, parent
    /// "Bip01 Neck" = 6 (bone order = skeleton joints).
    #[test]
    fn player_look_bones_are_head_and_neck() {
        let Some((mdl, _)) = nikita_mdl() else {
            return;
        };
        assert_eq!(head_neck_bones(&mdl.bones), Some((33, 6)));
    }

    /// Torso twist chain on the real player models: the pelvis (roots both
    /// legs) up to the last spine bone below the neck, root→head order, plus
    /// the head/neck pair. All three share the shape (nikita's order differs).
    /// The axes are the model up in each parent frame: the pelvis (parent =
    /// root) takes `+Z`; the spine's parent is the pelvis, whose local `+X` is
    /// the model up — this is the axis `from_rotation_z` got wrong.
    #[test]
    fn player_torso_yaw_chain_is_pelvis_to_spine3() {
        let bones_of = |yb: &YawBones| yb.chain.iter().map(|j| j.bone).collect::<Vec<_>>();
        let Some((mut mdl, bytes)) = nikita_mdl() else {
            return;
        };
        normalize_player_rig(&mut mdl, &bytes);
        let yb = torso_yaw_bones(&mdl.bones).expect("nikita chain");
        assert_eq!(bones_of(&yb), vec![1, 2, 3, 4, 5]);
        assert_eq!((yb.head.bone, yb.neck.bone), (33, 6));
        assert!(
            (yb.chain[0].axis[2] - 1.0).abs() < 1e-3,
            "pelvis up axis {:?}",
            yb.chain[0].axis
        );
        assert!(
            (yb.chain[1].axis[0] - 1.0).abs() < 1e-3,
            "spine up axis {:?}",
            yb.chain[1].axis
        );

        let Some((mut mdl, bytes)) = player_mdl() else {
            return;
        };
        normalize_player_rig(&mut mdl, &bytes);
        let yb = torso_yaw_bones(&mdl.bones).expect("player chain");
        assert_eq!(bones_of(&yb), vec![1, 8, 9, 10, 11]);
        assert_eq!((yb.head.bone, yb.neck.bone), (13, 12));

        let Some(bytes) = read_mdl("models/player/women.mdl") else {
            return;
        };
        let mut mdl = parse_mdl_anim(&bytes, "women.mdl").expect("parse women.mdl");
        normalize_player_rig(&mut mdl, &bytes);
        let yb = torso_yaw_bones(&mdl.bones).expect("women chain");
        assert_eq!(bones_of(&yb), vec![1, 8, 9, 10, 11]);
        assert_eq!((yb.head.bone, yb.neck.bone), (13, 12));
    }

    /// Proof on the real nikita rig: twisting the pelvis→spine chain by 90°
    /// about each joint's model-up axis, with the head/neck compensation, is a
    /// pure rotation about the model up axis — every joint keeps its height,
    /// the legs swing to the side by 90°, and the head keeps its facing. The
    /// OLD `from_rotation_z(-angle)` on the spine (its parent frame's Z is NOT
    /// the model up) drags the head down by ~23 units and turns it sideways.
    #[test]
    fn twist_rotates_about_model_up_not_bone_z() {
        let Some((mut mdl, bytes)) = nikita_mdl() else {
            return;
        };
        normalize_player_rig(&mut mdl, &bytes);
        let yb = torso_yaw_bones(&mdl.bones).expect("chain");
        let pelvis = yb.chain[0].bone as usize;

        let total = std::f32::consts::FRAC_PI_2;
        let mut angles = [0.0f32; crate::yaw::YAW_CHAIN_MAX];
        let chest = crate::yaw::distribute_yaw(total, &mut angles[..yb.chain.len()], 0.0);
        let (comp_head, comp_neck) = crate::yaw::yaw_compensation(chest);

        // Delta per bone, the way the game layer builds it.
        let delta = |i: usize| -> Option<glam::Quat> {
            if let Some(k) = yb.chain.iter().position(|j| j.bone as usize == i) {
                return Some(crate::yaw::twist(yb.chain[k].axis, angles[k]));
            }
            if i == yb.head.bone as usize {
                return Some(crate::yaw::look_delta(&yb.head, comp_head, 0.0));
            }
            if i == yb.neck.bone as usize {
                return Some(crate::yaw::look_delta(&yb.neck, comp_neck, 0.0));
            }
            None
        };

        // Rest model-space worlds and the delta-applied pose, composed the way
        // the engine does (locals parent-by-parent, `world = parent ∘ local`).
        let rest: Vec<Matrix3x4> = mdl.bones.iter().map(|b| b.world).collect();
        let mut posed: Vec<Matrix3x4> = Vec::with_capacity(rest.len());
        for (i, bone) in mdl.bones.iter().enumerate() {
            let local = match delta(i) {
                Some(q) => concat_transforms(&quaternion_matrix(q.to_array()), &bone.rest_local),
                None => bone.rest_local,
            };
            let world = if bone.parent < 0 {
                local
            } else {
                concat_transforms(&posed[bone.parent as usize], &local)
            };
            posed.push(world);
        }

        // (c) No bone's up coordinate moves: the chain rotates about the model
        // up axis, so every joint keeps its height exactly.
        for (i, (r, p)) in rest.iter().zip(&posed).enumerate() {
            assert!(
                (r[2][3] - p[2][3]).abs() < 1e-3,
                "bone {i} '{}' z {} -> {}",
                mdl.bones[i].name,
                r[2][3],
                p[2][3]
            );
        }

        // (a) The legs swing to the side by ~90° about the pelvis vertical,
        // their height unchanged.
        let wrap = |a: f32| {
            (a + std::f32::consts::PI).rem_euclid(2.0 * std::f32::consts::PI) - std::f32::consts::PI
        };
        let (px, py) = (rest[pelvis][0][3], rest[pelvis][1][3]);
        let mut swung = 0;
        for (i, bone) in mdl.bones.iter().enumerate() {
            if bone.parent != pelvis as i16 || yb.chain.iter().any(|j| j.bone as usize == i) {
                continue;
            }
            let ang = |w: &Matrix3x4| (w[1][3] - py).atan2(w[0][3] - px);
            let d = wrap(ang(&posed[i]) - ang(&rest[i]));
            assert!(
                (d + total).abs() < 1e-3,
                "leg {i} '{}' swung {}",
                bone.name,
                d.to_degrees()
            );
            assert!((posed[i][2][3] - rest[i][2][3]).abs() < 1e-3);
            swung += 1;
        }
        assert!(swung >= 2, "both legs checked ({swung})");

        // (b) The head keeps its model-space facing (chain + compensation sum
        // to zero above the chest).
        let head = yb.head.bone as usize;
        let fwd = |w: &Matrix3x4| [w[0][1], w[1][1], w[2][1]];
        let (f0, f1) = (fwd(&rest[head]), fwd(&posed[head]));
        let d: f32 = (0..3).map(|k| (f0[k] - f1[k]).powi(2)).sum::<f32>().sqrt();
        assert!(d < 1e-3, "head forward moved {d}: {f0:?} -> {f1:?}");
    }

    /// linearmovement.x of the locomotion sequences = path per cycle (taken
    /// from the file independently); idle stands in place. Base of the
    /// distance drive.
    #[test]
    fn gait_strides_come_from_linearmovement() {
        let Some((mdl, _)) = nikita_mdl() else {
            return;
        };
        let find = |label: &str| {
            mdl.sequences
                .iter()
                .find(|s| s.label.eq_ignore_ascii_case(label))
                .unwrap_or_else(|| panic!("no '{label}'"))
        };
        assert!((find("run").stride - 189.86).abs() < 0.05, "run stride");
        assert!((find("walk").stride - 56.50).abs() < 0.05, "walk stride");
        assert!((find("crawl").stride - 100.02).abs() < 0.05, "crawl stride");
        assert_eq!(find("idle").stride, 0.0, "idle: cycle in place");
    }

    /// Lower body = the leg subtrees only: the root/pelvis ancestors stay on
    /// the base clip (a masked joint moves its whole subtree — masking the
    /// pelvis would drag the torso after the gait), the spine chain is the
    /// upper body's.
    #[test]
    fn lower_body_mask_drives_legs_not_pelvis_or_torso() {
        let Some((mdl, _)) = nikita_mdl() else {
            return;
        };
        let upper = upper_body_mask(&mdl.bones).expect("nikita is a biped");
        let lower = lower_body_mask(&mdl.bones, Some(upper)).expect("legs");
        let has = |mask: [u64; 4], i: usize| (mask[i / 64] >> (i % 64)) & 1 == 1;
        assert!(!has(lower, 0), "root stays on the base clip");
        assert!(!has(lower, 1), "pelvis stays on the base clip");
        assert!(!has(lower, 2), "Bip01 Spine is upper body");
        assert!(has(lower, 12), "Bip01 L Leg");
        assert!(has(lower, 17), "Bip01 R Foot");
        // The masks never overlap (the base-clip ancestors sit in neither).
        for i in 0..mdl.bones.len().min(256) {
            assert!(
                !has(upper, i) || !has(lower, i),
                "joint {i} is in both masks"
            );
        }
    }

    #[test]
    fn gait_respects_numbered_bipeds_and_pelvis_attachments() {
        let bones = [
            ("Bip02", -1),
            ("Bip02 Pelvis", 0),
            ("Bip02 L Leg", 1),
            ("Bip02 L Foot", 2),
            ("Bip02 R Leg", 1),
            ("Bip02 R Foot", 4),
            ("Bip02 Spine", 1),
            ("Bip02 Spine1", 6),
            ("Holster", 1),
        ]
        .map(|(name, parent)| test_bone(name, parent));
        let upper = upper_body_mask(&bones);
        assert_eq!(upper, Some([0b1100_0000, 0, 0, 0]));
        assert_eq!(lower_body_mask(&bones, upper), Some([0b0011_1100, 0, 0, 0]));
    }

    /// No biped rig (the fan prop) — no upper mask, hence no gait layer.
    #[test]
    fn lower_body_mask_needs_a_biped() {
        let Some((mdl, _)) = fan_mdl() else {
            return;
        };
        assert_eq!(upper_body_mask(&mdl.bones), None);
        assert_eq!(lower_body_mask(&mdl.bones, None), None);
    }

    /// Gait layer pick: `0` = absent, unbuilt/out-of-range → off; loop mode
    /// from the clip's looping flag; the stride clock divides plane speed by
    /// the sequence's linearmovement stride (teleports clamped); a
    /// stride-less gait plays at the authored fps.
    #[test]
    fn gait_layer_picks_clip_loop_and_stride_rate() {
        let seq = |stride: f32, looping: bool| MdlSeq {
            label: "g".into(),
            fps: 10.0,
            looping,
            numframes: 10,
            stride,
            animindex: 0,
        };
        let clips = [(7, true), (0, false), (9, false), (11, true)];
        let seqs = [
            seq(56.5, true),
            seq(1.0, true),
            seq(0.0, false),
            seq(56.5, true),
        ];
        assert_eq!(gait_layer(0, 113.0, &clips, &seqs), None, "0 = absent");
        assert_eq!(
            gait_layer(1, 113.0, &clips, &seqs),
            None,
            "unbuilt clip (handle 0) stays off"
        );
        assert_eq!(gait_layer(9, 113.0, &clips, &seqs), None, "out of range");
        let (clip, mode, rate) = gait_layer(3, 113.0, &clips, &seqs).unwrap();
        assert_eq!(clip, 3);
        assert_eq!(mode, AnimLoopMode::Loop as u8);
        assert!((rate - 1.8).abs() < 0.005, "two 0.9 s cycles per second");
        let (clip, mode, rate) = gait_layer(2, 60.0, &clips, &seqs).unwrap();
        assert_eq!(clip, 2);
        assert_eq!(mode, AnimLoopMode::Once as u8, "non-looping gait");
        assert_eq!(rate, 1.0, "no authored stride length: authored fps");
        let (_, _, rate) = gait_layer(3, 5000.0, &clips, &seqs).unwrap();
        assert!(
            (rate - GAIT_SPEED_MAX * 0.9 / 56.5).abs() < 0.01,
            "teleports do not whirl the clock"
        );
    }

    /// The stride-clock window: plane motion only; the first pass, hitches
    /// and scene gaps return `None` (hold rate, freeze ramp).
    #[test]
    fn gait_speed_measures_plane_motion_and_drops_bad_windows() {
        assert_eq!(
            gait_speed([0.0; 3], [28.0, 0.0, 100.0], 0.25),
            Some(112.0),
            "Z motion does not stride"
        );
        assert_eq!(
            gait_speed([0.0; 3], [1.0, 0.0, 0.0], 0.0),
            None,
            "zero-length window"
        );
        assert_eq!(
            gait_speed([0.0; 3], [1.0, 0.0, 0.0], -0.1),
            None,
            "backwards time"
        );
        assert_eq!(
            gait_speed([0.0; 3], [1.0, 0.0, 0.0], 0.6),
            None,
            "hitch / scene gap"
        );
    }

    /// The ramp maps onto the engine's normalized per-joint blend
    /// (`weight/(1+weight)`) linearly in the perceived blend, saturating at
    /// near-full replacement.
    #[test]
    fn gait_weight_ramps_in_perceived_blend() {
        assert_eq!(gait_layer_weight(0.0), 0.0);
        assert_eq!(gait_layer_weight(1.0), GAIT_LAYER_WEIGHT);
        assert!(gait_layer_weight(-0.5) >= 0.0 && gait_layer_weight(1.5) <= GAIT_LAYER_WEIGHT);
        // Halfway through the ramp is half the perceived leg blend.
        let full = GAIT_LAYER_WEIGHT / (1.0 + GAIT_LAYER_WEIGHT);
        let w = gait_layer_weight(0.5);
        assert!((w / (1.0 + w) - full * 0.5).abs() < 1e-4);
    }

    /// "Upper body" mask: the subtree of "Bip01 Spine" (spine chain, arms,
    /// neck, head) without the pelvis and legs — locomotion stays with the
    /// base clip.
    #[test]
    fn upper_body_mask_covers_spine_to_head_not_legs() {
        let Some((mdl, _)) = nikita_mdl() else {
            return;
        };
        let mask = upper_body_mask(&mdl.bones).expect("spine mask");
        let has = |i: usize| (mask[i / 64] >> (i % 64)) & 1 == 1;
        assert!(has(2), "Bip01 Spine");
        assert!(has(5), "Bip01 Spine3");
        assert!(has(6), "Bip01 Neck");
        assert!(has(33), "Bip01 Head");
        assert!(has(20), "Bip01 L Hand (weapon in hand — an arm bone)");
        assert!(has(11), "Bip01 R Hand");
        assert!(!has(1), "Bip01 Pelvis — not upper body");
        assert!(!has(12), "Bip01 L Leg");
        assert!(!has(17), "Bip01 R Foot");
        assert!(has(3) && has(4), "spine1/spine2");
    }

    /// First-person mask (legacy `FP_HIDE_HANDS_HEAD`): nikita.mdl carries
    /// the body/legs/hands/head bodyparts — FP disables `hands`/`head`,
    /// `body` and `legs` stay visible.
    #[test]
    fn player_fp_mask_hides_hands_and_head_bodyparts() {
        let Some((mdl, _)) = nikita_mdl() else {
            return;
        };
        // Multiple clothing groups may share the same visibility role.
        for role in ["body", "legs", "hands", "head"] {
            assert!(mdl.bodyparts.iter().any(|part| part.name == role));
        }
        for part in &mdl.bodyparts {
            assert_eq!(
                is_fp_hidden_part(&part.name),
                matches!(part.name.as_str(), "hands" | "head")
            );
        }
        assert!(is_fp_hidden_part("HEAD"), "case-insensitive");
        assert!(!is_fp_hidden_part("body") && !is_fp_hidden_part("legs"));
    }

    /// Real fan map prop: 8 bones, 7 sequences (pxstudiomdl, stride 176). The
    /// test validates the raw .mdl parse and the animvalue span decode against
    /// values taken from the file independently (python structs) — a binary
    /// format where off-by-one errors are invisible on review.
    #[test]
    fn bones_and_sequences_decode() {
        let Some((mdl, _)) = fan_mdl() else {
            return;
        };
        assert_eq!(mdl.bones.len(), 8);
        let parents: Vec<i16> = mdl.bones.iter().map(|b| b.parent).collect();
        assert_eq!(parents, [-1, 0, 1, 1, 1, 0, 0, 0]);
        // Root 'fan' stands at z = 29.8125 (rest translation).
        assert!((mdl.bones[0].value[2] - 29.8125).abs() < 1e-4);
        // The blades — bone 2, rest offset along y.
        assert!((mdl.bones[2].value[1] - (-10.9494)).abs() < 1e-3);

        assert_eq!(mdl.sequences.len(), 7);
        let labels: Vec<&str> = mdl.sequences.iter().map(|s| s.label.as_str()).collect();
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
        // idle — Once, the rest looping (flag bit 0).
        let looping: Vec<bool> = mdl.sequences.iter().map(|s| s.looping).collect();
        assert_eq!(looping, [false, true, true, true, true, true, true]);
        let fps: Vec<f32> = mdl.sequences.iter().map(|s| s.fps).collect();
        assert_eq!(fps, [30.0, 20.0, 20.0, 22.0, 20.0, 20.0, 22.0]);
        let frames: Vec<u32> = mdl.sequences.iter().map(|s| s.numframes).collect();
        assert_eq!(frames, [1, 107, 107, 107, 101, 107, 107]);
    }

    #[test]
    fn player_clips_preserve_sequence_order_and_socket_keys() {
        let Some((mut mdl, bytes)) = nikita_mdl() else {
            return;
        };
        normalize_player_rig(&mut mdl, &bytes);
        mdl.sequences.truncate(9);
        let raw = sole_vertices(&mdl);
        let mut next = 0;
        prepare_clips(&mdl, &bytes, |index, result| {
            assert_eq!(index, next);
            let expected = build_clip_keys(&mdl, &bytes, index, &raw).unwrap();
            let actual = result.unwrap();
            assert_eq!((actual.0, actual.1), (expected.0, expected.1));
            assert!(actual.2 == expected.2, "sequence {index} changed keys");
            next += 1;
        });
        assert_eq!(next, mdl.sequences.len());
    }

    #[test]
    fn clip_keys_match_ground_truth() {
        let Some((mdl, bytes)) = fan_mdl() else {
            return;
        };
        // Root yaw in all sequences: raw 32767 × scale[5] ≈ +90°.
        for (i, seq) in mdl.sequences.iter().enumerate() {
            let raw = sample_channel(&bytes, seq.animindex, 0, 5, 0)
                .expect("root yaw channel")
                .expect("animated");
            let yaw = mdl.bones[0].value[5] + raw * mdl.bones[0].scale[5];
            assert!(
                (yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-3,
                "seq {i}: root yaw {yaw} != +90°"
            );
        }
        // idle: duration = 1 frame / 30 fps.
        let (duration, track_count, keys) =
            build_clip_keys(&mdl, &bytes, 0, &sole_vertices(&mdl)).unwrap();
        assert!((duration - 1.0 / 30.0).abs() < 1e-5);
        assert_eq!(track_count, 8);
        assert_eq!(keys.len(), 8 * 12, "1 frame: one key per bone");

        // 'low': the b_low button (bone 5) goes down along y — the span value
        // 65447 as a SIGNED i16 (-89) × scale ≈ -0.348 from rest 1.1006.
        let raw = sample_channel(&bytes, mdl.sequences[1].animindex, 5, 1, 0)
            .expect("button channel")
            .expect("animated");
        assert_eq!(raw as i32, -89);
        let y = mdl.bones[5].value[1] + raw * mdl.bones[5].scale[1];
        assert!((y - 0.7528).abs() < 1e-3, "b_low y {y}");

        // Looping 'low' (GoldSrc): the authored frame 107 duplicates frame 0,
        // the cycle runs over 106 frames; the last key of bone 0 is the wrap
        // at t = duration with the frame-0 pose (106 frames + 1 wrap).
        let (duration, _, keys) = build_clip_keys(&mdl, &bytes, 1, &sole_vertices(&mdl)).unwrap();
        assert!((duration - 106.0 / 20.0).abs() < 1e-4);
        let keys_per_bone = 107 * 12; // bone 0 is animated (yaw): 107 keys
        let root_keys = &keys[..12];
        let wrap = &keys[keys_per_bone - 12..keys_per_bone];
        assert!(
            (wrap[1] - duration).abs() < 1e-5,
            "wrap key at t = duration"
        );
        // The wrap pose = frame-0 pose (t/q/scale, except time).
        assert_eq!(&wrap[2..12], &root_keys[2..12], "wrap pose == frame0 pose");
        // The second-to-last key — frame 105 (the second-to-last authored).
        let pre_wrap = &keys[keys_per_bone - 24..keys_per_bone - 12];
        assert!((pre_wrap[1] - 105.0 / 20.0).abs() < 1e-5);
    }

    // --- ground truth: a port of the legacy Xash client-studio math ---------

    /// HL rest-world matrices from the file values — 1:1 with parse_mdl_anim
    /// BEFORE normalization (values are not mutated, valid after too).
    fn hl_rest_worlds(mdl: &MdlAnim) -> Vec<Matrix3x4> {
        let mut out = Vec::with_capacity(mdl.bones.len());
        for bone in &mdl.bones {
            let local = bone_local_matrix(&bone.value);
            out.push(if bone.parent < 0 {
                local
            } else {
                concat_transforms(&out[bone.parent as usize], &local)
            });
        }
        out
    }

    /// Maximum element-wise absolute matrix difference.
    fn matrix_diff(a: &Matrix3x4, b: &Matrix3x4) -> f32 {
        a.iter()
            .zip(b.iter())
            .flat_map(|(ra, rb)| ra.iter().zip(rb.iter()))
            .fold(0.0_f32, |m, (x, y)| m.max((x - y).abs()))
    }

    /// A verbatim port of HLSDK `AngleQuaternion` (ValveSoftware/halflife,
    /// utils/common/mathlib.c) — an INDEPENDENT reference for
    /// `angle_quaternion`: a sign regression in the working conversion breaks
    /// this test.
    fn hlsdk_angle_quaternion(angles: [f32; 3]) -> [f32; 4] {
        let angle = |a: f32| a * 0.5;
        let sy = angle(angles[2]).sin();
        let cy = angle(angles[2]).cos();
        let sp = angle(angles[1]).sin();
        let cp = angle(angles[1]).cos();
        let sr = angle(angles[0]).sin();
        let cr = angle(angles[0]).cos();
        [
            sr * cp * cy - cr * sp * sy, // X
            cr * sp * cy + sr * cp * sy, // Y
            cr * cp * sy - sr * sp * cy, // Z
            cr * cp * cy + sr * sp * sy, // W
        ]
    }

    /// A port of legacy `Studio_CalcBoneQuaternion`/`StudioCalcBonePosition` +
    /// the `R_StudioSetUpBones` composition (s = 0, whole frame): HL locals.
    /// Quaternions via [`hlsdk_angle_quaternion`] (the exact GoldSrc
    /// conversion). The motion types of these models are STUDIO_LX only, and
    /// legacy deliberately mutes its addition (`s = 0.0 * …`), so there are no
    /// motionbone corrections here — 1:1 with the legacy render.
    fn xash_bone_locals(mdl: &MdlAnim, bytes: &[u8], seq: usize, frame: u32) -> Vec<Matrix3x4> {
        mdl.bones
            .iter()
            .enumerate()
            .map(|(i, bone)| {
                let mut v = bone.value;
                for ch in 0..6 {
                    if let Ok(Some(raw)) =
                        sample_channel(bytes, mdl.sequences[seq].animindex, i, ch, frame)
                    {
                        v[ch] = bone.value[ch] + raw * bone.scale[ch];
                    }
                }
                let mut local = quaternion_matrix(hlsdk_angle_quaternion([v[3], v[4], v[5]]));
                local[0][3] = v[0];
                local[1][3] = v[1];
                local[2][3] = v[2];
                local
            })
            .collect()
    }

    /// The canonical pose (render space): Rz(+90°) ∘ HL world, root z lift.
    /// Exactly what the skinned pipeline must produce on the raw file
    /// vertices (root canonicalization = row0 ← −row1, row1 ← row0).
    fn canon_truth(mdl: &MdlAnim, locals: &[Matrix3x4], lift: f32) -> Vec<Matrix3x4> {
        let mut truth = Vec::with_capacity(locals.len());
        for (i, local) in locals.iter().enumerate() {
            let posed = if mdl.bones[i].parent < 0 {
                let [x, y, z] = [local[0][3], local[1][3], local[2][3]];
                [
                    [-local[1][0], -local[1][1], -local[1][2], -y],
                    [local[0][0], local[0][1], local[0][2], x],
                    [local[2][0], local[2][1], local[2][2], z + lift],
                ]
            } else {
                concat_transforms(&truth[mdl.bones[i].parent as usize], local)
            };
            truth.push(posed);
        }
        truth
    }

    /// Cross-check with the legacy math on real player models: the pipeline
    /// palette (clip pose with the frame F at the root ∘ inverse-bind, on the
    /// baked mesh vertices) must match the canonicalized
    /// R_StudioSetUpBones for EVERY bone and EVERY vertex on several
    /// idle/walk/run frames. Acceptance of the "shifted bones" fix: one rigid
    /// frame F = Rz(+90°)+lift carried consistently through rest, clips and bake.
    #[test]
    fn player_rig_matches_xash_setup_bones() {
        // (sequence by name, frames): standing look_idle / idle / run2 /
        // walk2handed / run + crouch family crouch_idle / crawl /
        // crouch_aim_onehanded — the tables are the same for both models.
        // Looping clips play frames 0..numframes−2 (the authored last frame is
        // a duplicate of frame 0, the engine does not render it; the clip wrap
        // is pose 0), so the 31-frame crouch cases are checked at 0/15/29.
        let cases: [(&str, [u32; 3]); 8] = [
            ("look_idle", [0, 15, 30]),
            ("idle", [0, 20, 40]),
            ("run2", [0, 11, 22]),
            ("walk2handed", [0, 12, 23]),
            ("run", [0, 11, 22]),
            ("crouch_idle", [0, 15, 29]),
            ("crawl", [0, 15, 29]),
            ("crouch_aim_onehanded", [0, 15, 29]),
        ];
        let models = [nikita_mdl(), player_mdl()];
        let labels = ["nikita.mdl", "player.mdl"];
        for (label, mdl_bytes) in labels.iter().zip(models) {
            let Some((mut mdl, bytes)) = mdl_bytes else {
                continue;
            };
            let rest_hl = hl_rest_worlds(&mdl);
            normalize_player_rig(&mut mdl, &bytes);
            let lift = mdl.root_z_lift;
            assert!(lift > 30.0, "{label}: lift {lift}");
            // Weighted submodels (PrimeXT re-authors): the file vertex is
            // already model space and the reference blends through the file
            // poseToBone (the ground truth the Xash GPU path reads — the
            // composition math below stays independent). Rigid: parse lifts
            // the file (bone) coordinates into the bind world, the bake
            // rotates [-y, x, z] — that is the palette input; the
            // canonicalized Xash needs the file coordinates (inverse HL-rest).
            enum RefVert {
                Rigid(usize, [f32; 3], [f32; 3]),
                Weighted([f32; 3], [u8; 4], [f32; 4]),
            }
            let mut verts: Vec<RefVert> = Vec::new();
            for bp in &mdl.bodyparts {
                for model in &bp.models {
                    match &model.blend {
                        Some((vinfl, _)) => {
                            for (v, inf) in model.verts.iter().zip(vinfl) {
                                verts.push(RefVert::Weighted(*v, inf.joints, inf.weights));
                            }
                        }
                        None => {
                            for (v, &bone) in model.verts.iter().zip(&model.vertinfo) {
                                let b = bone as usize;
                                let raw = transform_point(&invert_rigid(&rest_hl[b]), *v);
                                verts.push(RefVert::Rigid(b, [-v[1], v[0], v[2]], raw));
                            }
                        }
                    }
                }
            }
            assert!(!verts.is_empty(), "{label}: no vertices");
            let any_weighted = mdl
                .bodyparts
                .iter()
                .any(|bp| bp.models.iter().any(|m| m.blend.is_some()));
            let ibt: Vec<Matrix3x4> = if !any_weighted {
                Vec::new()
            } else {
                (0..mdl.bones.len())
                    .map(|i| {
                        weights::inverse_bind(&bytes, i)
                            .expect("boneinfo")
                            .expect("poseToBone")
                    })
                    .collect()
            };
            let mut worst_palette = (0.0_f32, String::new());
            let mut worst_vertex = (0.0_f32, String::new());
            let mut worst_sole = 0.0_f32;
            for &(seq_label, frames) in &cases {
                let seq = mdl
                    .sequences
                    .iter()
                    .position(|s| s.label.eq_ignore_ascii_case(seq_label))
                    .unwrap_or_else(|| panic!("{label}: no sequence '{seq_label}'"));
                // The root z is animated in all sequences of these models —
                // the lift is valid on every frame.
                let base = mdl.sequences[seq].animindex;
                let z_off = u16::from_le_bytes(bytes[base + 4..base + 6].try_into().unwrap());
                assert_ne!(z_off, 0, "{label} '{seq_label}': root z not animated");
                let (_, _, keys) =
                    build_clip_keys(&mdl, &bytes, seq, &sole_vertices(&mdl)).expect("clip keys");
                // Keys come in per-track blocks (bone-major):
                // [track(i32), time, t3, q4, scale3].
                let mut tracks: Vec<Vec<usize>> = vec![Vec::new(); mdl.bones.len()];
                for (k, chunk) in keys.chunks_exact(12).enumerate() {
                    tracks[f32::to_bits(chunk[0]) as usize].push(k * 12);
                }
                for &frame in &frames {
                    let locals = xash_bone_locals(&mdl, &bytes, seq, frame);
                    // The frame lift is measured INDEPENDENTLY on the HLSDK
                    // port side: min z of the vertices in the authored world
                    // without a lift — the sole must stand on the entity
                    // origin (floor).
                    let truth0 = canon_truth(&mdl, &locals, 0.0);
                    let sole = verts
                        .iter()
                        .map(|v| match v {
                            RefVert::Rigid(b, _, raw) => transform_point(&truth0[*b], *raw)[2],
                            RefVert::Weighted(p, joints, ws) => joints
                                .iter()
                                .zip(ws)
                                .map(|(&j, w)| {
                                    let j = j as usize;
                                    w * transform_point(&truth0[j], transform_point(&ibt[j], *p))[2]
                                })
                                .sum(),
                        })
                        .fold(f32::INFINITY, f32::min);
                    // truth: F∘W_anim per bone (bone worlds of the canonical
                    // frame) and the same palette with the file inverse-bind.
                    let truth = canon_truth(&mdl, &locals, -sole);
                    // Pipeline pose from the clip keys (what the engine plays).
                    let mut pose: Vec<Matrix3x4> = Vec::with_capacity(mdl.bones.len());
                    for (i, bone) in mdl.bones.iter().enumerate() {
                        let off = if tracks[i].len() == 1 {
                            0
                        } else {
                            frame as usize
                        };
                        let k = tracks[i][off];
                        let mut local =
                            quaternion_matrix([keys[k + 5], keys[k + 6], keys[k + 7], keys[k + 8]]);
                        local[0][3] = keys[k + 2];
                        local[1][3] = keys[k + 3];
                        local[2][3] = keys[k + 4];
                        pose.push(if bone.parent < 0 {
                            local
                        } else {
                            concat_transforms(&pose[bone.parent as usize], &local)
                        });
                    }
                    // The frame sole in the pipeline render: min z of all
                    // vertices must lie on the origin (floor, ±1u) — pin of the
                    // newly measured origin compensation.
                    let mut sole_pipeline = f32::INFINITY;
                    // Weighted vertices: the pipeline palette is pose ∘ file
                    // poseToBone (what the GPU skin_matrix blends); the
                    // reference is the same blend on the canonicalized Xash
                    // pose. Compared vertex-by-vertex, not per bone.
                    if any_weighted {
                        for r in verts.iter() {
                            let RefVert::Weighted(v, joints, ws) = r else {
                                continue;
                            };
                            let mut via_pipeline = [0.0f32; 3];
                            let mut via_xash = [0.0f32; 3];
                            for (&j, &w) in joints.iter().zip(ws).filter(|&(_, &w)| w > 0.0) {
                                let j = j as usize;
                                let m = concat_transforms(&pose[j], &ibt[j]);
                                let t = concat_transforms(&truth[j], &ibt[j]);
                                let (pp, xx) = (transform_point(&m, *v), transform_point(&t, *v));
                                for a in 0..3 {
                                    via_pipeline[a] += w * pp[a];
                                    via_xash[a] += w * xx[a];
                                }
                            }
                            sole_pipeline = sole_pipeline.min(via_pipeline[2]);
                            for a in 0..3 {
                                let dv = (via_pipeline[a] - via_xash[a]).abs();
                                if dv > worst_vertex.0 {
                                    worst_vertex =
                                        (dv, format!("'{seq_label}' f{frame} weighted vertex"));
                                }
                            }
                        }
                    }
                    for (i, bone) in mdl.bones.iter().enumerate() {
                        let rest_inv = invert_rigid(&rest_hl[i]);
                        // The pipeline palette acts on the BAKED vertices (the
                        // bake = C to the right of its input): the reference
                        // palette is the same as the skinner's, with C^-1 on
                        // the input. Weighted: the palette IS pose ∘ poseToBone
                        // (no bake inverse, no C — the bake F and the pose F
                        // cancel), so the check reduces to pose == truth.
                        const C_INV: Matrix3x4 = [
                            [0.0, 1.0, 0.0, 0.0],
                            [-1.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                        ];
                        let cur = if any_weighted {
                            concat_transforms(&pose[i], &ibt[i])
                        } else {
                            concat_transforms(&pose[i], &invert_rigid(&bone.world))
                        };
                        let truth_palette = if any_weighted {
                            concat_transforms(&truth[i], &ibt[i])
                        } else {
                            concat_transforms(&concat_transforms(&truth[i], &rest_inv), &C_INV)
                        };
                        let d = matrix_diff(&cur, &truth_palette);
                        if d > worst_palette.0 {
                            worst_palette = (d, format!("'{seq_label}' f{frame} bone {i}"));
                        }
                        for r in verts.iter() {
                            let RefVert::Rigid(b, bind, raw) = r else {
                                continue;
                            };
                            if *b != i {
                                continue;
                            }
                            let via_pipeline = transform_point(&cur, *bind);
                            sole_pipeline = sole_pipeline.min(via_pipeline[2]);
                            let via_xash = transform_point(&truth[i], *raw);
                            for a in 0..3 {
                                let dv = (via_pipeline[a] - via_xash[a]).abs();
                                if dv > worst_vertex.0 {
                                    worst_vertex = (dv, format!("'{seq_label}' f{frame} bone {i}"));
                                }
                            }
                        }
                    }
                    worst_sole = worst_sole.max(sole_pipeline.abs());
                }
            }
            assert!(
                worst_palette.0 < 2e-3,
                "{label}: palette diverged from Xash by {} at {}",
                worst_palette.0,
                worst_palette.1
            );
            assert!(
                worst_vertex.0 < 2e-3,
                "{label}: vertex diverged from Xash by {} at {}",
                worst_vertex.0,
                worst_vertex.1
            );
            assert!(
                worst_sole < 1.0,
                "{label}: sole off entity floor by {worst_sole}"
            );
        }
    }

    /// Model-space worlds of the chain root..=head at `seq`/`frame`, composed
    /// the way the engine does (`world = parent ∘ local`), with an optional
    /// additive look delta on the head/neck (the production path).
    fn look_chain_worlds(
        mdl: &MdlAnim,
        data: &[u8],
        seq: usize,
        frame: u32,
        head: usize,
        neck: usize,
        delta: Option<(glam::Quat, glam::Quat)>,
    ) -> Vec<Matrix3x4> {
        let s = &mdl.sequences[seq];
        let mut w: Vec<Matrix3x4> = Vec::with_capacity(head + 1);
        for i in 0..=head {
            let bone = &mdl.bones[i];
            let v = sample_bone_value(data, s, bone, i, frame);
            let mut q = angle_quaternion([v[3], v[4], v[5]]);
            let (mut tx, ty, tz) = (v[0], v[1], v[2]);
            if i == 0 && mdl.root_canon {
                q = quat_mul(RZ90_QUAT, q);
                tx = -v[1];
            }
            let mut local = quaternion_matrix(q);
            local[0][3] = tx;
            local[1][3] = ty;
            local[2][3] = tz;
            if let Some((dh, dn)) = delta {
                let d = if i == head {
                    Some(dh)
                } else if i == neck {
                    Some(dn)
                } else {
                    None
                };
                if let Some(d) = d {
                    local = concat_transforms(&quaternion_matrix(d.to_array()), &local);
                }
            }
            let world = if bone.parent < 0 {
                local
            } else {
                concat_transforms(&w[bone.parent as usize], &local)
            };
            w.push(world);
        }
        w
    }

    fn rot3(m: &Matrix3x4) -> [[f32; 3]; 3] {
        [
            [m[0][0], m[0][1], m[0][2]],
            [m[1][0], m[1][1], m[1][2]],
            [m[2][0], m[2][1], m[2][2]],
        ]
    }
    fn mul3(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
        let mut o = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
            }
        }
        o
    }
    fn t3(m: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
        let mut o = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                o[i][j] = m[j][i];
            }
        }
        o
    }
    fn app3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    /// Proof on the real nikita rig: a +30° look pitch through the production
    /// path (`delta × sampled`, delta in the parent's CURRENT-clip frame) is a
    /// clean pitch about the model right axis — the head's forward gains a
    /// vertical component (points up), its right stays horizontal, its up does
    /// not tilt sideways. The OLD rest-frame axes (`YawBones`) roll the head
    /// about model forward, because the idle clip poses the neck's parent frame
    /// ~81° in yaw (the player bind root is 90° off the animation root).
    #[test]
    fn look_pitch_uses_the_parents_posed_frame_not_rest() {
        let Some((mut mdl, bytes)) = nikita_mdl() else {
            return;
        };
        normalize_player_rig(&mut mdl, &bytes);
        let (head, neck) = head_neck_bones(&mdl.bones).expect("head/neck");
        let (head, neck) = (head as usize, neck as usize);
        let seq = mdl
            .sequences
            .iter()
            .position(|s| s.label.eq_ignore_ascii_case("idle"))
            .expect("idle sequence");
        let pitch = 30f32.to_radians();

        let base = look_chain_worlds(&mdl, &bytes, seq, 0, head, neck, None);
        let rest = rot3(&base[head]);

        // Net rotation the look applied to the head, in model space.
        let net = |jh: &crate::yaw::LookJoint, jn: &crate::yaw::LookJoint, yaw: f32, pitch: f32| {
            let dh = crate::yaw::look_delta(jh, yaw * 0.6, pitch * 0.6);
            let dn = crate::yaw::look_delta(jn, yaw * 0.4, pitch * 0.4);
            let w = look_chain_worlds(&mdl, &bytes, seq, 0, head, neck, Some((dh, dn)));
            mul3(&rot3(&w[head]), &t3(&rest))
        };

        // Production: the parent's posed frame.
        let (ph, pn) = posed_look_joints_at(&mdl, &bytes, seq, 0).expect("posed joints");
        let q = net(&ph, &pn, 0.0, pitch);
        let fwd = app3(&q, [0.0, 1.0, 0.0]);
        let right = app3(&q, [1.0, 0.0, 0.0]);
        let up = app3(&q, [0.0, 0.0, 1.0]);
        // Forward points up (+Z) by sin 30°; right stays model-right; up stays
        // in the model Y-Z plane (no sideways tilt).
        assert!((fwd[2] - pitch.sin()).abs() < 1e-3, "forward up {fwd:?}");
        assert!(right[2].abs() < 1e-3, "right horizontal {right:?}");
        assert!(up[0].abs() < 1e-3, "up no sideways tilt {up:?}");
        assert!((right[0] - 1.0).abs() < 1e-3, "right stays +X {right:?}");

        // The old rest-frame axes roll the head about model forward: the same
        // look keeps the forward put and spins the head's right/up sideways.
        let yb = torso_yaw_bones(&mdl.bones).expect("chain");
        let qr = net(&yb.head, &yb.neck, 0.0, pitch);
        let right_r = app3(&qr, [1.0, 0.0, 0.0]);
        let fwd_r = app3(&qr, [0.0, 1.0, 0.0]);
        assert!(
            fwd_r[2].abs() < 0.2 && right_r[2].abs() > 0.3,
            "rest axes should roll (forward flat, right swung down): {fwd_r:?} {right_r:?}"
        );

        // Yaw through the posed frame: the head's forward turns horizontally
        // (stays flat), the up vector stays vertical.
        let yaw = 30f32.to_radians();
        let qy = net(&ph, &pn, yaw, 0.0);
        let fwd_y = app3(&qy, [0.0, 1.0, 0.0]);
        let up_y = app3(&qy, [0.0, 0.0, 1.0]);
        assert!(fwd_y[2].abs() < 1e-3, "yaw forward horizontal {fwd_y:?}");
        assert!(
            up_y[0].abs() < 1e-3 && up_y[1].abs() < 1e-3,
            "yaw up vertical {up_y:?}"
        );
        assert!(
            (fwd_y[0].abs() - yaw.sin()).abs() < 1e-3,
            "yaw turns forward {fwd_y:?}"
        );
    }

    #[test]
    fn skinning_attributes_are_uint4_then_float4() {
        let packed = skinning_bytes(&Influence {
            joints: [7, 19, 30, 4],
            weights: [0.5, 0.25, 0.125, 0.125],
        });
        let words: [u32; 8] = std::array::from_fn(|k| {
            u32::from_le_bytes(packed[4 * k..4 * k + 4].try_into().unwrap())
        });
        assert_eq!(&words[..4], &[7, 19, 30, 4]);
        assert_eq!(
            words[4..]
                .iter()
                .map(|&w| f32::from_bits(w))
                .collect::<Vec<_>>(),
            [0.5, 0.25, 0.125, 0.125]
        );
    }
}
