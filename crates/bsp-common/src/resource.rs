//! One immutable map snapshot. The host owns the allocation, so two DLLs
//! on a listen server can borrow the same file without sharing Rust types.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use deerpunk_engine_sdk::engine::resource::mesh::Mesh;
use deerpunk_engine_sdk::EngineApi;

use crate::{BrushConvex, EntityKv};

type SharedBytes = Arc<dyn AsRef<[u8]> + Send + Sync>;

#[derive(Clone)]
pub struct BspResource {
    path: Arc<PathBuf>,
    data: SharedBytes,
}

impl BspResource {
    pub fn acquire(api: &EngineApi, path: &Path) -> Result<Self, String> {
        Ok(Self::from_snapshot(
            path.to_owned(),
            api.resources.acquire_file(path)?,
        ))
    }

    /// Wrap an existing file image without reopening its path or copying the payload.
    pub fn from_snapshot(path: PathBuf, image: impl AsRef<[u8]> + Send + Sync + 'static) -> Self {
        Self {
            path: Arc::new(path),
            data: Arc::new(image),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn bytes(&self) -> &[u8] {
        self.data.as_ref().as_ref()
    }

    /// Retain the allocation for a decoder that does not know the BSP format.
    pub fn shared_bytes(&self) -> SharedBytes {
        self.data.clone()
    }

    pub fn entities(&self) -> Result<Vec<EntityKv>, String> {
        crate::entities_from_bytes(self.bytes())
    }

    pub fn model_mesh(&self, index: u32) -> Result<Mesh, String> {
        crate::mesh::model_mesh_from_bytes(self.bytes(), index)
    }

    pub fn convexes(&self) -> Result<HashMap<u32, Vec<BrushConvex>>, String> {
        crate::brush_convex::convexes_by_model(self.bytes())
    }

    pub fn trimesh(&self) -> Result<(Vec<[f32; 3]>, Vec<u32>), String> {
        crate::mesh::trimesh_from_bytes(self.bytes())
    }
}
