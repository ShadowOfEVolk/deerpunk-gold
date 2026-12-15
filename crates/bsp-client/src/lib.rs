//! GoldSrc BSP → client engine data: brush materials, the worldspawn /
//! brush-submodel visual build, soft PVS culling and the static map collider.
//!
//! Nothing here draws anything or schedules frames: every item takes an
//! [`deerpunk_engine_sdk::EngineApi`] plus explicit inputs and returns plain
//! structs or results the game stores where it wants (its world state / ECS
//! components). All state lives in what the caller owns — the brace:
//! [`BrushMaterialCache`], [`BspBuild`], [`WorldPvs`], the `brush_children`
//! map — no statics, no thread-locals.

pub mod brush;
pub mod collider;
pub mod pvs;
pub mod sidecars;
pub mod world;

pub use brush::{brush_props_json, ensure_brush_material, BrushMaterialCache, BrushShaderKind};
pub use collider::{ensure_map_colliders, release_map_colliders, MapColliderState};
pub use pvs::WorldPvs;
pub use sidecars::{SidecarIndex, SidecarSet};
pub use world::{spawn_brush_children, upload_world, BrushGroup, BspBuild};
