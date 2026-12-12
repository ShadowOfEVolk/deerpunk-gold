//! Client path `GoldSprite` → engine `Sprite3D`: a thin orchestrator, with
//! the lifecycle hygiene of the studio path — model/frame change rewrites
//! the URI exactly on the frame of the change, entity stream-out/destroy
//! cleans the bookkeeping, a scene flush (map change/reconnect) resets the
//! cache by epoch. The engine's sprite sync handles the actual rendering.
//!
//! All state lives in the caller-owned [`GoldSpriteState`]; this crate holds
//! no globals.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;

use deerpunk_engine_sdk::engine::components::Sprite3D;
use deerpunk_engine_sdk::{Component, EngineApi, EntityId};
use gold_spr_common::components::GoldSprite;
use gold_spr_common::spr::{read_spr_metadata, SprMetadata};

/// Caller-owned bookkeeping for [`ensure`]: the last `Sprite3D` URI pushed
/// per entity (change detection) and the scene epoch of the last pass
/// (flush → cache reset). The caller stores it wherever it wants.
#[derive(Default)]
pub struct GoldSpriteState {
    /// Last `Sprite3D` URI on each `GoldSprite` entity (rewriting the
    /// component triggers the engine's materialization).
    pub pushed: HashMap<EntityId, String>,
    /// Scene epoch at the last pass: a flush resets the cache.
    pub epoch: u64,
    metadata: HashMap<String, Option<SprMetadata>>,
}

impl GoldSpriteState {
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

/// Per-frame ensure: keeps a `Sprite3D` on every entity with `GoldSprite`.
/// Call it next to the studio drain in `client_pre_render`.
pub fn ensure(api: &EngineApi, st: &mut GoldSpriteState) {
    let gold_id = GoldSprite::index();
    let w = &api.client_world;

    // A scene flush (disconnect/reconnect) drops every entity and the epoch:
    // the pushed URIs are dead — reset. The textures themselves survive the
    // flush in the engine's resource pool (reused by URI).
    let epoch = api.scene.epoch();
    if epoch != st.epoch {
        st.epoch = epoch;
        st.pushed.clear();
        st.metadata.clear();
    }

    let sprite_id = Sprite3D::index();

    let indexed: Vec<(EntityId, String, u32)> = w
        .query(&[gold_id], &[])
        .into_iter()
        .filter_map(|e| {
            w.get::<GoldSprite>(e, gold_id).map(|c| {
                let bytes: Vec<u8> = c.model.iter().copied().take_while(|&b| b != 0).collect();
                (e, String::from_utf8_lossy(&bytes).into_owned(), c.frame)
            })
        })
        .collect();

    // Stream-out/destroy: the engine drops the component with the entity —
    // clean only the bookkeeping.
    let alive: HashSet<EntityId> = indexed.iter().map(|&(e, ..)| e).collect();
    st.pushed.retain(|e, _| alive.contains(e));

    for (e, model, frame) in indexed {
        match sprite_uri(&model, frame) {
            // Change detection: URI unchanged since the last frame → do
            // nothing (writing `Sprite3D` triggers the engine materialization).
            Some(uri) if st.pushed.get(&e).is_some_and(|u| *u == uri) => {}
            Some(uri) => {
                let mut sprite = Sprite3D::with_uri(&uri);
                sprite.additive = u16::from(st.metadata(&model).is_some_and(|header| header.additive));
                w.set(e, sprite_id, sprite);
                st.pushed.insert(e, uri);
            }
            // Empty model: there must be no sprite — drop a stale component
            // (an entity may have arrived with a URI and been zeroed by cold
            // later).
            None => {
                if st.pushed.remove(&e).is_some() {
                    w.remove(e, sprite_id);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::sprite_uri;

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
