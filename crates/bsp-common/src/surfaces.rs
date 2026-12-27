//! Minimal BSP surface query for footsteps: "what texture is under this
//! point?" — a downward ray against every face in the file, resolved to the
//! miptex name. The port has no BSP trace (the map collider is a capsule
//! world), so this is the smallest replacement: linear scan over faces with
//! an early plane-distance reject, point-in-convex-polygon through
//! pre-baked edge planes. All faces live in one lump regardless of model —
//! worldspawn floors and brush-submodel geometry (func_wall shelves) are
//! both queried, exactly what a downward GoldSrc trace would hit.
//!
//! Per-query cost is allocation-free: the polygon half-planes are baked at
//! load; [`Surfaces::floor_texture`] only walks them.

use std::path::Path;

use crate::miptex::{parse_miptex_names, skip_tool_texture};
use crate::records::{
    bsp_header, dot, f32_at, face_firstedge, face_numedges, face_planenum, face_side, face_texinfo,
    i32_at, lump_table, newell_normal, plane_dist, plane_normal, tex_lump_bytes, texinfo_miptex,
    u16_at, Lump, FACE_SIZE, LUMP_EDGES, LUMP_FACES, LUMP_PLANES, LUMP_SURFEDGES, LUMP_TEXINFO,
    LUMP_TEXTURES, LUMP_VERTEXES, MAX_FACE_EDGES, PLANE_SIZE, TEXINFO_SIZE,
};

/// One queryable face: plane + CCW polygon + inward edge-plane normals +
/// texture name.
struct QueryFace {
    /// Face plane (normal, dist): `n·p = d`; `side` already folded in.
    n: [f32; 3],
    d: f32,
    /// Polygon vertices, CCW around `n`.
    verts: Vec<[f32; 3]>,
    /// Per-edge inward normal `normalize(n × e)` (the interior side).
    /// Same length as `verts`: edge `i` runs `verts[i] → verts[i+1]`.
    edge_n: Vec<[f32; 3]>,
    texture: Box<str>,
}

impl QueryFace {
    /// Point-in-convex-polygon: strictly on the inner side of every edge
    /// plane (a small skin forgives shared-seam float error).
    fn contains(&self, q: [f32; 3]) -> bool {
        const SKIN: f32 = 0.05;
        self.verts
            .iter()
            .zip(&self.edge_n)
            .all(|(v0, en)| dot(*en, [q[0] - v0[0], q[1] - v0[1], q[2] - v0[2]]) >= -SKIN)
    }
}

/// Downward floor query over all BSP faces of one map.
pub struct Surfaces {
    faces: Vec<QueryFace>,
}

impl Surfaces {
    /// Parse the face/plane/vertex lumps of `bsp_path` into a queryable set.
    /// Malformed faces are skipped (same guards as the visual walk); a file
    /// without usable faces is an error.
    pub fn load(bsp_path: &Path) -> Result<Self, String> {
        let data = std::fs::read(bsp_path).map_err(|e| format!("{}: {e}", bsp_path.display()))?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let lumps: [Lump; 15] = bsp_header(data)?;
        let planes = lump_table(data, lumps[LUMP_PLANES], PLANE_SIZE)?;
        let vertices = lump_table(data, lumps[LUMP_VERTEXES], 12)?;
        let texinfos = lump_table(data, lumps[LUMP_TEXINFO], TEXINFO_SIZE)?;
        let faces = lump_table(data, lumps[LUMP_FACES], FACE_SIZE)?;
        let edges = lump_table(data, lumps[LUMP_EDGES], 4)?;
        let surfedges = lump_table(data, lumps[LUMP_SURFEDGES], 4)?;
        let miptex_names = parse_miptex_names(tex_lump_bytes(data, lumps[LUMP_TEXTURES]));

        let mut out = Vec::with_capacity(faces.len());
        for face_i in 0..faces.len() {
            // Struct-of-lumps guards mirrored from the visual walk: a face
            // that cannot resolve to a convex textured polygon is not a
            // footstep candidate.
            let face = faces.get(face_i).expect("index < Table::len");
            let numedges = face_numedges(face) as usize;
            if !(3..=MAX_FACE_EDGES).contains(&numedges)
                || !(0..=1).contains(&face_side(face))
                || face_planenum(face) < 0
                || face_planenum(face) as usize >= planes.len()
                || face_texinfo(face) < 0
                || face_texinfo(face) as usize >= texinfos.len()
            {
                continue;
            }
            let plane = planes.get(face_planenum(face) as usize).unwrap();
            // `side` = face on the plane's back side → flip the plane
            // equation `n·p = d` to `-n·p = -d` (same geometric plane).
            let (n, d) = if face_side(face) != 0 {
                let p = plane_normal(plane);
                ([-p[0], -p[1], -p[2]], -plane_dist(plane))
            } else {
                (plane_normal(plane), plane_dist(plane))
            };

            let ti = texinfos.get(face_texinfo(face) as usize).unwrap();
            let miptex = texinfo_miptex(ti);
            let texture = (miptex >= 0)
                .then(|| miptex_names.get(miptex as usize).and_then(|m| m.as_deref()))
                .flatten();
            // Tool textures (clip/sky/trigger) are invisible; unresolvable
            // names stay queryable with an empty name — same policy as the
            // visual walk (this map carries no tool textures at all).
            if texture.is_some_and(skip_tool_texture) {
                continue;
            }

            // Surfedges walk (BSP edge-orientation trick): `se >= 0` → edge
            // start vertex, else the reverse edge's end vertex.
            let first_edge = face_firstedge(face) as usize;
            let Some(edge_end) = first_edge
                .checked_add(numedges)
                .filter(|&e| e <= surfedges.len())
            else {
                continue;
            };
            let mut verts = Vec::with_capacity(numedges);
            let mut ok = true;
            for se_i in first_edge..edge_end {
                let se = i32_at(surfedges.get(se_i).unwrap(), 0);
                let Some(edge) = edges.get(se.unsigned_abs() as usize) else {
                    ok = false;
                    break;
                };
                let v = (if se >= 0 {
                    u16_at(edge, 0)
                } else {
                    u16_at(edge, 2)
                }) as usize;
                match vertices.get(v) {
                    Some(p) => verts.push([f32_at(p, 0), f32_at(p, 4), f32_at(p, 8)]),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }

            // Fix the winding CCW around the plane normal, then bake the
            // inward edge-plane normals `n × e` (interior half-planes).
            if dot(newell_normal(&verts), n) < 0.0 {
                verts.reverse();
            }
            let edge_n = (0..verts.len())
                .map(|i| {
                    let v0 = verts[i];
                    let v1 = verts[(i + 1) % verts.len()];
                    let e = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
                    let mut en = [
                        n[1] * e[2] - n[2] * e[1],
                        n[2] * e[0] - n[0] * e[2],
                        n[0] * e[1] - n[1] * e[0],
                    ];
                    let len = (en[0] * en[0] + en[1] * en[1] + en[2] * en[2]).sqrt();
                    if len > 1e-6 {
                        en = [en[0] / len, en[1] / len, en[2] / len];
                    }
                    en
                })
                .collect();

            out.push(QueryFace {
                n,
                d,
                verts,
                edge_n,
                texture: Box::from(texture.unwrap_or_default()),
            });
        }
        if out.is_empty() {
            return Err("no queryable faces".into());
        }
        Ok(Self { faces: out })
    }

    /// Number of queryable faces (the map-load log line).
    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    /// Nearest face hit by the ray `origin + t·direction` (`direction`
    /// normalized) within `max_distance` units → `(texture name, distance)`.
    /// Signed plane intersection: a face is caught from either side —
    /// the floor query's original behavior (no frontface filter) — with the
    /// nearest hit winning. A few calls per second: no allocation, early
    /// reject on plane distance and on a better hit.
    pub fn ray_texture(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        max_distance: f32,
    ) -> Option<(&str, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, face) in self.faces.iter().enumerate() {
            // Plane n·p = d with p(t) = origin + t·direction
            // → t = (d - n·origin) / (n·direction). Rays parallel to the
            // plane never catch it.
            let nd = dot(face.n, direction);
            if nd.abs() < 1e-5 {
                continue;
            }
            let t = (face.d - dot(face.n, origin)) / nd;
            if !(t > 1e-3 && t <= max_distance) {
                continue;
            }
            if best.is_some_and(|(_, bt)| t >= bt) {
                continue;
            }
            let hit = [
                origin[0] + direction[0] * t,
                origin[1] + direction[1] * t,
                origin[2] + direction[2] * t,
            ];
            if face.contains(hit) {
                best = Some((i, t));
            }
        }
        best.map(|(i, t)| (self.faces[i].texture.as_ref(), t))
    }

    /// Nearest face hit by a downward ray from `origin` within `max_down`
    /// units → `(texture name, hit z)`.
    pub fn floor_texture(&self, origin: [f32; 3], max_down: f32) -> Option<(&str, f32)> {
        self.ray_texture(origin, [0.0, 0.0, -1.0], max_down)
            .map(|(texture, t)| (texture, origin[2] - t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::map_entities;

    /// Fixture map under `$GOLD_GAMEDIR`; `None` when the env var is unset.
    fn test_bsp() -> Option<std::path::PathBuf> {
        Some(
            std::path::Path::new(&std::env::var("GOLD_GAMEDIR").ok()?).join("maps/oldlifehome.bsp"),
        )
    }

    /// Spawn feet origin from the map entities (`info_spawn`), as the game
    /// seeds the pawn pose from it.
    fn spawn_origin(path: &Path) -> [f32; 3] {
        let ents = map_entities(path).expect("entities lump");
        let spawn = ents
            .iter()
            .find(|kv| kv.get("classname").map(String::as_str) == Some("info_spawn"))
            .expect("info_spawn in the map");
        let origin = spawn.get("origin").expect("info_spawn origin");
        let nums: Vec<f32> = origin
            .split_whitespace()
            .map(|s| s.parse().expect("origin floats"))
            .collect();
        [nums[0], nums[1], nums[2]]
    }

    #[test]
    fn floor_under_spawn_and_void_above() {
        let Some(path) = test_bsp() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        if !path.is_file() {
            eprintln!("skipping: {} absent", path.display());
            return;
        }
        let surfaces = Surfaces::load(&path).expect("parse");
        let origin = spawn_origin(&path);

        // Under the spawn: a floor within 64 units, strictly below the feet.
        let (name, z) = surfaces
            .floor_texture(origin, 64.0)
            .expect("floor under info_spawn");
        assert!(z < origin[2], "hit z {z} below feet {}", origin[2]);
        assert!(origin[2] - z <= 64.0);
        assert!(!name.is_empty(), "floor has a texture name");
        eprintln!("surface under spawn: '{name}' at z={z}");

        // High above the map: nothing within 64 units.
        let sky = [origin[0], origin[1], 1.0e6];
        assert!(surfaces.floor_texture(sky, 64.0).is_none());
    }

    #[test]
    fn every_model_faces_are_queryable() {
        // Brush-submodel faces (func_ shelves) share the face lump with the
        // worldspawn — the query must see more than model 0 alone.
        let Some(path) = test_bsp() else {
            eprintln!("skipping: GOLD_GAMEDIR unset");
            return;
        };
        if !path.is_file() {
            eprintln!("skipping: {} absent", path.display());
            return;
        }
        let surfaces = Surfaces::load(&path).expect("parse");
        assert!(surfaces.face_count() > 100, "a whole map has many faces");
        for face in &surfaces.faces {
            assert!(
                (dot(face.n, face.verts[0]) - face.d).abs() < 0.125,
                "BSP face '{}' must intersect at its actual vertices",
                face.texture
            );
        }
    }

    // --- Synthetic faces: a 128×128 quad baked exactly like `load`
    // (CCW winding fix + inward edge planes). ---

    fn quad(n: [f32; 3], d: f32, texture: &str) -> Surfaces {
        let h = 64.0;
        // Horizontal plane only: polygon in x/y at the height n·p = d gives.
        let z = if n[2] > 0.0 { d } else { -d };
        let mut verts = vec![[h, h, z], [h, -h, z], [-h, -h, z], [-h, h, z]];
        if dot(newell_normal(&verts), n) < 0.0 {
            verts.reverse();
        }
        let edge_n = (0..verts.len())
            .map(|i| {
                let v0 = verts[i];
                let v1 = verts[(i + 1) % verts.len()];
                let e = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
                let mut en = [
                    n[1] * e[2] - n[2] * e[1],
                    n[2] * e[0] - n[0] * e[2],
                    n[0] * e[1] - n[1] * e[0],
                ];
                let len = (en[0] * en[0] + en[1] * en[1] + en[2] * en[2]).sqrt();
                if len > 1e-6 {
                    en = [en[0] / len, en[1] / len, en[2] / len];
                }
                en
            })
            .collect();
        Surfaces {
            faces: vec![QueryFace {
                n,
                d,
                verts,
                edge_n,
                texture: Box::from(texture),
            }],
        }
    }

    #[test]
    fn ray_hits_floor_with_distance() {
        let s = quad([0.0, 0.0, 1.0], 0.0, "FLOOR");
        let (tex, t) = s
            .ray_texture([8.0, -8.0, 100.0], [0.0, 0.0, -1.0], 1000.0)
            .expect("floor hit");
        assert_eq!(tex, "FLOOR");
        assert!((t - 100.0).abs() < 1e-3, "distance {t} == 100");
        // floor_texture is the same ray, reporting hit z.
        let (_, z) = s
            .floor_texture([8.0, -8.0, 100.0], 1000.0)
            .expect("floor hit");
        assert!(z.abs() < 1e-3, "hit z {z} == 0");
    }

    #[test]
    fn ray_misses_beyond_max_distance() {
        let s = quad([0.0, 0.0, 1.0], 0.0, "FLOOR");
        assert!(s
            .ray_texture([0.0, 0.0, 100.0], [0.0, 0.0, -1.0], 99.9)
            .is_none());
        // Away from the plane entirely.
        assert!(s
            .ray_texture([0.0, 0.0, 100.0], [0.0, 0.0, 1.0], 1000.0)
            .is_none());
        // Parallel to the plane: never caught.
        let dir = [1.0f32.sqrt() / 2.0, 1.0f32.sqrt() / 2.0, 0.0];
        assert!(s.ray_texture([0.0, 0.0, 100.0], dir, 1000.0).is_none());
    }

    #[test]
    fn ray_catches_backface_signed() {
        // Ceiling face (normal down): a downward ray from above hits its
        // back side — still a hit (no frontface filter).
        let s = quad([0.0, 0.0, -1.0], 0.0, "CEIL");
        let (tex, t) = s
            .ray_texture([0.0, 0.0, 50.0], [0.0, 0.0, -1.0], 1000.0)
            .expect("backface hit");
        assert_eq!(tex, "CEIL");
        assert!((t - 50.0).abs() < 1e-3);
    }

    #[test]
    fn side1_face_queries_real_plane_after_d_flip() {
        // A `side`-flipped floor: load folds the plane to n=[0,0,-1],
        // d=-100 (the same geometric plane z=100). The query must hit it
        // there — flipping n without d would mirror it to z=-100.
        let s = quad([0.0, 0.0, -1.0], -100.0, "RUG");
        let face = &s.faces[0];
        assert_eq!(face.n, [0.0, 0.0, -1.0]);
        assert_eq!(face.d, -100.0);
        let (_, t) = s
            .ray_texture([4.0, 4.0, 164.0], [0.0, 0.0, -1.0], 64.0)
            .expect("flipped floor hit at z=100");
        assert!((t - 64.0).abs() < 1e-3, "t {t} == 64");
        // The old bug (d left at +100) rejects this ray: hit would land at
        // the mirrored z=-100, far beyond max_distance 64.
    }

    #[test]
    fn nearest_face_wins() {
        let mut lower = quad([0.0, 0.0, 1.0], 0.0, "CONCRETE");
        let upper = quad([0.0, 0.0, 1.0], 50.0, "WOOD");
        lower.faces.extend(upper.faces);
        let (tex, t) = lower
            .ray_texture([0.0, 0.0, 100.0], [0.0, 0.0, -1.0], 1000.0)
            .expect("hit");
        assert_eq!(tex, "WOOD");
        assert!((t - 50.0).abs() < 1e-3);
    }
}
