//! GoldSrc BSP30 → worldspawn render mesh + the `bsp://` resource loader.
//!
//! Scope: model-0 (worldspawn) geometry grouped per WAD texture ([`wad`]) —
//! one mesh per distinct miptex, native world-aligned UVs (the repeat sampler
//! tiles them), plus the lightmap atlas with per-face lightstyles ([`lightmap`])
//! and the lightstyle animation texture — everything the brush shader needs via
//! [`world_visual`]. Brush submodels (`#mesh:N`, N>0) stay plain 32-byte meshes.
//!
//! URI scheme: `bsp://<path-relative-to-gamedir>[#fragment]`. Fragments:
//! - `mesh:<model_index>` (or none / bare `N`) → render [`Mesh`];
//! - `tex:<miptex name>` → single texture [`RgbaImage`] (case-insensitive;
//!   unknown names serve a 1×1 white texture);
//! - `lightmap:world` → lightmap atlas [`RgbaImage`] (error if the map has no
//!   lighting lump);
//! - `lightstyles` → lightstyle animation [`RgbaImage`].
//!
//! Payloads are packed as dynamic loads (`type_tag "dynamic"`, inner tags
//! `mesh` / `texture-image`). Map builds use [`BspResource`] and publish
//! images under these same URIs before resolving materials.

pub mod bspx;
pub mod components;
pub mod materials;
pub mod pvs;

pub mod loaders;

mod atlas;
mod bsp_entities;
mod entities;
mod lightmap;
mod mesh;
mod miptex;
mod records;
mod resource;
pub use resource::BspResource;
mod surfaces;
mod visual;
pub mod wad;

mod brush_convex;
mod clip;
mod shapes;
mod world_light;

pub use brush_convex::{map_brush_convexes, BrushConvex};
pub use bsp_entities::{parse_entity_blocks, parse_vec3_str, EntityKv};
pub use clip::{HullHit, PlayerHulls};
pub use entities::{
    brush_styles, entities_from_bytes, map_brush_styles, map_entities, map_model_bounds,
    model_bounds_from_bytes, BrushStyle,
};
pub use lightmap::{default_style_curves, style_curve, values_texture, STYLE_COUNT};
pub use loaders::bsp::register_bsp_loader;
pub use materials::{
    surface_name, SurfaceMaterials, SURFACE_CARPET, SURFACE_CONCRETE, SURFACE_DIRT, SURFACE_METAL,
    SURFACE_WOOD,
};
pub use mesh::{model_mesh, world_mesh};
pub use shapes::{attach_brush_collider, generate_shapes_from_resource, BrushBody, BrushShapes};
pub use surfaces::Surfaces;
pub use visual::{
    world_visual, world_visual_with_textures, TexGroup, WorldVisual, LIGHTMAP_MAX_MIPS,
};
pub use wad::{WadFile, WadTexture};
pub use world_light::{LightProbe, WorldLight};

#[cfg(test)]
mod tests;
