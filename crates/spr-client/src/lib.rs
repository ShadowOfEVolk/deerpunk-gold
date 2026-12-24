//! Client path `GoldSprite` → engine `Sprite3D`: a thin orchestrator, with
//! the lifecycle hygiene of the studio path — model/frame change rewrites
//! the URI exactly on the frame of the change, entity stream-out/destroy
//! cleans the bookkeeping, a scene flush (map change/reconnect) resets the
//! cache by epoch. The engine's sprite sync handles the actual rendering.
//!
//! All state lives in the caller-owned [`GoldSpriteState`]; this crate holds
//! no globals.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use deerpunk_engine_sdk::engine::components::{Mesh3D, Sprite3D, TransformComponent};
use deerpunk_engine_sdk::engine::material::{DrawMaterial, MaterialHandle};
use deerpunk_engine_sdk::engine::resource::mesh::Mesh;
use deerpunk_engine_sdk::engine::resource::mesh_handle::MeshHandle;
use deerpunk_engine_sdk::{Component, EngineApi, EntityId};
use gold_spr_common::components::GoldSprite;
use gold_spr_common::spr::{read_spr_metadata, spr_frame_geometry, SprGeometry, SprMetadata};

/// Caller-owned sprite resources and native-sized visual children.
#[derive(Default)]
pub struct GoldSpriteState {
    epoch: u64,
    metadata: HashMap<String, Option<SprMetadata>>,
    geometry: HashMap<String, Vec<SprGeometry>>,
    meshes: HashMap<SprGeometry, (MeshHandle, f32)>,
    materials: HashMap<String, HashMap<u32, MaterialHandle>>,
    children: HashMap<EntityId, EntityId>,
}

impl GoldSpriteState {
    /// Drawable entity for a native-sized sprite, if its frame has been materialized.
    pub fn native_draw_entity(&self, entity: EntityId) -> Option<EntityId> {
        self.children.get(&entity).copied()
    }

    /// Number of frames, or zero if the model is empty, unreadable or invalid.
    pub fn frame_count(&mut self, model: &str) -> u32 {
        self.metadata(model).map_or(0, |header| header.frame_count)
    }

    fn metadata(&mut self, model: &str) -> Option<SprMetadata> {
        let name = sprite_name(model)?;
        if let Some(&header) = self.metadata.get(name) {
            return header;
        }

        let header = File::open(Path::new("sprites").join(name))
            .ok()
            .and_then(|file| read_spr_metadata(file).ok());
        self.metadata.insert(name.to_owned(), header);
        header
    }
}

fn sprite_name(model: &str) -> Option<&str> {
    let name = model.strip_prefix("sprites/").unwrap_or(model);
    (!name.is_empty()).then_some(name)
}

/// Texture URI for model+frame: the `sprite://` loader resolves the name
/// relative to `sprites/`, while the component holds a gamedir-relative path
/// (`sprites/star.spr`) — strip the prefix. Frame 0 has no fragment, `#fN`
/// is a frame of the sprite sheet. Empty model → `None` (no sprite).
pub fn sprite_uri(model: &str, frame: u32) -> Option<String> {
    let name = sprite_name(model)?;
    Some(if frame == 0 {
        format!("sprite://{name}")
    } else {
        format!("sprite://{name}#f{frame}")
    })
}

/// Drain the caller's GoldSprite observer notifications; no world query.
pub fn ensure(api: &EngineApi, st: &mut GoldSpriteState, dirty: &[EntityId]) {
    let epoch = api.scene.epoch();
    if st.epoch != epoch {
        *st = GoldSpriteState { epoch, ..GoldSpriteState::default() };
    }
    let w = &api.client_world;
    if !dirty.is_empty() {
        st.children.retain(|_, child| w.is_alive(*child));
    }
    for &entity in dirty {
        if w.is_alive(entity) {
            if let Some(gold) = w.get::<GoldSprite>(entity, GoldSprite::index()) {
                st.set_frame(api, entity, gold, gold.frame);
            }
        }
    }
}

impl GoldSpriteState {
    /// Materialize a cold or locally animated frame without rewriting GoldSprite.
    pub fn set_frame(&mut self, api: &EngineApi, entity: EntityId, gold: GoldSprite, frame: u32) {
        let world = &api.client_world;
        let sprite_id = Sprite3D::index();
        if gold.native_size {
            if let Some(name) = sprite_name(gold.name()) {
                self.set_native_frame(api, entity, name, frame);
                return;
            }
        }
        if let Some(child) = self.children.remove(&entity) {
            world.destroy(child);
        }
        if let Some(uri) = sprite_uri(gold.name(), frame) {
            let mut sprite = Sprite3D::with_uri(&uri);
            sprite.additive = u16::from(self.metadata(gold.name()).is_some_and(|header| header.additive));
            world.set(entity, sprite_id, sprite);
        } else {
            world.remove(entity, sprite_id);
        }
    }

    fn set_native_frame(&mut self, api: &EngineApi, entity: EntityId, name: &str, frame: u32) {
        if !self.geometry.contains_key(name) {
            let geometry = std::fs::read(Path::new("sprites").join(name))
                .map_err(|error| error.to_string())
                .and_then(|data| spr_frame_geometry(&data))
                .unwrap_or_else(|error| {
                    log::warn!("[gold-spr] '{name}' frame geometry: {error}");
                    Vec::new()
                });
            self.geometry.insert(name.to_owned(), geometry);
        }
        let world = &api.client_world;
        if world.get::<Sprite3D>(entity, Sprite3D::index()).is_some() {
            world.remove(entity, Sprite3D::index());
        }
        let Some(&geometry) = self.geometry[name].get(frame as usize) else {
            if let Some(child) = self.children.remove(&entity) {
                world.destroy(child);
            }
            return;
        };
        let (mesh, radius) = *self.meshes.entry(geometry).or_insert_with(|| {
            let (quad, radius) = native_quad(geometry);
            let mesh = api.mesh.create_from_mesh(&quad);
            if mesh != MeshHandle::INVALID {
                api.mesh.pin(mesh);
            }
            (mesh, radius)
        });
        let material = if let Some(&handle) = self.materials.get(name).and_then(|frames| frames.get(&frame)) {
            handle
        } else {
            let shader = match self.metadata(name) {
                Some(header) if header.additive => "internal://shaders/sprite3d_additive.wgsl",
                Some(header) if header.index_alpha => "internal://shaders/sprite3d_linear.wgsl",
                _ => "internal://shaders/sprite3d.wgsl",
            };
            let uri = sprite_uri(name, frame).unwrap();
            let props = serde_json::json!([["_BaseMap", uri]]).to_string();
            let handle = MaterialHandle(api.materials.create(shader, "", props.as_bytes()));
            if let Some(frames) = self.materials.get_mut(name) {
                frames.insert(frame, handle);
            } else {
                self.materials.insert(name.to_owned(), HashMap::from([(frame, handle)]));
            }
            handle
        };
        if mesh == MeshHandle::INVALID || material.0 == 0 {
            if let Some(child) = self.children.remove(&entity) {
                world.destroy(child);
            }
            return;
        }
        let child = *self.children.entry(entity).or_insert_with(|| {
            // Geometry is in pixels; ChildOf supplies the authored scale exactly once.
            let child = world.spawn();
            world.set(child, TransformComponent::index(), TransformComponent::default());
            world.set_parent(child, Some(entity));
            child
        });
        let mesh_id = Mesh3D::index();
        if !world.get::<Mesh3D>(child, mesh_id).is_some_and(|draw| draw.mesh == mesh) {
            world.set(child, mesh_id, Mesh3D::with_handle(mesh).set_local_bounds([-radius; 3], [radius; 3]));
        }
        world.set(child, DrawMaterial::index(), DrawMaterial::with_handle(material));
    }
}

fn native_quad(geometry: SprGeometry) -> (Mesh, f32) {
    let mut quad = Mesh::quad();
    let [left, top] = geometry.origin.map(|value| value as f32);
    let right = left + geometry.width as f32;
    let bottom = top - geometry.height as f32;
    // Culling must enclose the quad in every camera-facing orientation.
    let radius = left.abs().max(right.abs()).hypot(top.abs().max(bottom.abs()));
    for ((position, vertex), xy) in quad.positions.iter_mut().zip(quad.vertex_bytes.chunks_exact_mut(32))
        .zip([[left, top], [right, top], [right, bottom], [left, bottom]])
    {
        position[..2].copy_from_slice(&xy);
        vertex[..4].copy_from_slice(&xy[0].to_le_bytes());
        vertex[4..8].copy_from_slice(&xy[1].to_le_bytes());
    }
    quad.bounds_min = [-radius; 3];
    quad.bounds_max = [radius; 3];
    (quad, radius)
}

#[cfg(test)]
mod tests {
    use super::{native_quad, sprite_uri, SprGeometry};

    #[test]
    fn native_quad_preserves_rectangular_frame_and_pivot() {
        let (quad, _) = native_quad(SprGeometry { origin: [-8, 30], width: 24, height: 40 });
        let mut packed = quad.vertex_bytes.chunks_exact(32).map(|v| [
            f32::from_le_bytes(v[0..4].try_into().unwrap()) * 0.5,
            f32::from_le_bytes(v[4..8].try_into().unwrap()) * 0.5,
        ]);
        assert_eq!(packed.next(), Some([-4.0, 15.0]));
        assert_eq!(packed.nth(1), Some([8.0, -5.0]));
    }

    #[test]
    fn uri_resolution() {
        // A gamedir path strips the sprites/ prefix.
        assert_eq!(
            sprite_uri("sprites/star.spr", 0).as_deref(),
            Some("sprite://star.spr")
        );
        // Frame > 0 gets the #fN fragment.
        assert_eq!(
            sprite_uri("sprites/star.spr", 3).as_deref(),
            Some("sprite://star.spr#f3")
        );
        // A name without the prefix also works (short form).
        assert_eq!(
            sprite_uri("star.spr", 0).as_deref(),
            Some("sprite://star.spr")
        );
        // Empty model — no sprite.
        assert_eq!(sprite_uri("", 0), None);
        assert_eq!(sprite_uri("sprites/", 5), None);
    }
}
