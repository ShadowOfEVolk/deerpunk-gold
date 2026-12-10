//! GoldSrc sprite (`.spr`) reader and the `sprite://` resource loader.

pub mod components;
pub mod spr;

pub mod loaders;

pub use loaders::spr::register_sprite_loader;
