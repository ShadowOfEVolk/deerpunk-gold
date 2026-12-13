//! GoldSrc studio model (`.mdl`) client conversion: turns parsed MDL data
//! into engine data formats (meshes, materials, animation resources) and
//! drives the per-entity visual state. Draws nothing itself — frame
//! scheduling, loading screens and gameplay policy stay in the game.

pub mod studio_anim;
pub mod studio_light;
pub mod visual;
pub mod yaw;

pub use studio_anim::{ensure_entity, sync_sequences, AnimState, MdlSeq, PosedBone};
pub use studio_light::{
    lit_level, pack_baked_rgb, style_values, StudioLight, LIT_EMISSION, LIT_LEVELS,
};
pub use visual::{load_studio_model, resolve_studio_model_path, StudioMeta, StudioVisual};
pub use yaw::{
    distribute_yaw, look_delta, twist, yaw_compensation, LookJoint, TwistJoint, YawBones,
    YAW_CHAIN_MAX,
};
