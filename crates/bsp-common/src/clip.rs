//! GoldSrc hull 1 already expands solids by the standing player's extents.
//! Trace the hull centre in model space, not the camera or the rendered mesh.
use crate::records::*;

const LUMP_CLIPNODES: usize = 9;
const SOLID: i32 = -2;

struct ClipNode {
    normal: [f32; 3],
    dist: f32,
    children: [i32; 2],
}

pub struct PlayerHulls {
    nodes: Vec<ClipNode>,
    roots: Vec<[i32; 3]>, // point, standing, crouch
}

/// First solid interval along a segment. A zero normal indicates a solid start.
#[derive(Clone, Copy, Debug)]
pub struct HullHit {
    pub fraction: f32,
    pub normal: [f32; 3],
}

impl PlayerHulls {
    /// Native hulls for the no-BSP sandbox world: one flat floor at z=0,
    /// open space everywhere above. Planes live in hull-centre space, so
    /// the standing hull (half height 36) is solid below centre z=36 and
    /// the crouch hull below z=18; the unexpanded point hull meets the
    /// floor surface itself so rays and pickups land on it.
    pub fn flat_floor() -> Self {
        let floor = |dist: f32| ClipNode {
            normal: [0., 0., 1.],
            dist,
            children: [-1, SOLID],
        };
        Self {
            nodes: vec![floor(36.), floor(18.), floor(0.)],
            roots: vec![[2, 0, 1]],
        }
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let lumps = bsp_header(data)?;
        let planes = lump_table(data, lumps[LUMP_PLANES], PLANE_SIZE)?;
        let clips = lump_table(data, lumps[LUMP_CLIPNODES], 8)?;
        let models = lump_table(data, lumps[LUMP_MODELS], MODEL_SIZE)?;
        let points = lump_table(data, lumps[LUMP_NODES], NODE_SIZE)?;
        let leaves = lump_table(data, lumps[LUMP_LEAFS], LEAF_SIZE)?;
        let mut nodes = Vec::with_capacity(clips.len() + points.len());
        for i in 0..clips.len() {
            let clip = clips.get(i).unwrap();
            let plane = planes
                .get(u32_at(clip, 0) as usize)
                .ok_or("bad clipnode plane")?;
            // Extended BSP30 compilers use the unsigned range below the reserved contents codes.
            let child = |offset| {
                let index = u16_at(clip, offset) as usize;
                if index < clips.len() {
                    index as i32
                } else {
                    i16_at(clip, offset) as i32
                }
            };
            nodes.push(ClipNode {
                normal: plane_normal(plane),
                dist: plane_dist(plane),
                children: [child(4), child(6)],
            });
        }
        // Hull 0 uses render nodes and leaf indices. Convert them once to
        // the same child/contents convention as the expanded player hull.
        let point_child = |index: i32| {
            if index < 0 {
                leaves.get((!index) as usize).map_or(-1, leaf_contents)
            } else {
                clips.len() as i32 + index
            }
        };
        for i in 0..points.len() {
            let node = points.get(i).unwrap();
            let plane = planes
                .get(node_planenum(node) as usize)
                .ok_or("bad point hull plane")?;
            nodes.push(ClipNode {
                normal: plane_normal(plane),
                dist: plane_dist(plane),
                children: [
                    point_child(node_child(node, 0)),
                    point_child(node_child(node, 1)),
                ],
            });
        }
        let roots = (0..models.len())
            .map(|i| {
                let m = models.get(i).unwrap();
                [point_child(model_headnode(m)), i32_at(m, 40), i32_at(m, 48)]
            })
            .collect();
        Ok(Self { nodes, roots })
    }

    /// Raw BSP contents at a point, in the model's local coordinates.
    pub fn point_contents(&self, model: u32, point: [f32; 3]) -> Option<i32> {
        let mut index = self.roots.get(model as usize)?[0];
        for _ in 0..128 {
            if index < 0 {
                return Some(index);
            }
            let node = self.nodes.get(index as usize)?;
            index = node.children[usize::from(dot(node.normal, point) < node.dist)];
        }
        None
    }

    /// Sweep `start + fraction * delta` through the model's standing hull.
    pub fn trace(&self, model: u32, start: [f32; 3], delta: [f32; 3]) -> Option<HullHit> {
        self.sweep(self.roots.get(model as usize)?[1], start, delta)
    }

    /// Unexpanded hull for sight lines and interactions in tight spaces.
    pub fn trace_point(&self, model: u32, start: [f32; 3], delta: [f32; 3]) -> Option<HullHit> {
        self.sweep(self.roots.get(model as usize)?[0], start, delta)
    }

    /// Crouch hull (half extents 16,16,18). A model without a compiled third
    /// hull falls back to the standing hull, so a ducked player never slips
    /// through geometry the standing hull would stop at.
    pub fn trace_duck(&self, model: u32, start: [f32; 3], delta: [f32; 3]) -> Option<HullHit> {
        let [_, standing, duck] = *self.roots.get(model as usize)?;
        self.sweep(if duck < 0 { standing } else { duck }, start, delta)
    }

    fn sweep(&self, root: i32, start: [f32; 3], delta: [f32; 3]) -> Option<HullHit> {
        let ray = Ray { start, delta };
        self.first_solid(
            root,
            &ray,
            HullHit {
                fraction: 0.,
                normal: [0.; 3],
            },
            1.,
            128,
        )
    }

    fn first_solid(
        &self,
        index: i32,
        ray: &Ray,
        enter: HullHit,
        end: f32,
        depth: u8,
    ) -> Option<HullHit> {
        if index < 0 {
            return (index == SOLID).then_some(enter);
        }
        let depth = depth.checked_sub(1)?;
        let node = self.nodes.get(index as usize)?;
        let offset = dot(node.normal, ray.start) - node.dist;
        let slope = dot(node.normal, ray.delta);
        let side = usize::from(offset + slope * enter.fraction < 0.);
        let near = node.children[side];
        if side == usize::from(offset + slope * end < 0.) {
            return self.first_solid(near, ray, enter, end, depth);
        }
        // Visit the near half first; only a solid far half makes this plane a wall.
        let split = (-offset / slope).clamp(enter.fraction, end);
        self.first_solid(near, ray, enter, split, depth)
            .or_else(|| {
                let normal = if side == 0 {
                    node.normal
                } else {
                    node.normal.map(|x| -x)
                };
                self.first_solid(
                    node.children[1 - side],
                    ray,
                    HullHit {
                        fraction: split,
                        normal,
                    },
                    end,
                    depth,
                )
            })
    }
}

struct Ray {
    start: [f32; 3],
    delta: [f32; 3],
}
#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: i32 = -1;

    fn hulls(nodes: impl Into<Vec<ClipNode>>, roots: [i32; 3]) -> PlayerHulls {
        PlayerHulls {
            nodes: nodes.into(),
            roots: vec![roots],
        }
    }

    #[test]
    fn water_is_not_a_solid_and_uses_the_unexpanded_surface() {
        let h = hulls(
            [ClipNode {
                normal: [0., 0., 1.],
                dist: 8.,
                children: [OPEN, -3],
            }],
            [0, OPEN, OPEN],
        );
        assert_eq!(h.point_contents(0, [0., 0., 7.]), Some(-3));
        assert_eq!(h.point_contents(0, [0., 0., 8.]), Some(OPEN));
        assert!(h.trace_point(0, [0., 0., 9.], [0., 0., -4.]).is_none());
    }

    // Clipnodes are written in hull-centre space: a real floor at z=0 blocks
    // the standing hull at centre height 36, the crouch hull at 18.
    #[test]
    fn standing_hull_blocks_at_walls_and_reports_solid_starts() {
        let nodes = [
            ClipNode {
                normal: [0., 0., 1.],
                dist: 36.,
                children: [1, SOLID],
            },
            ClipNode {
                normal: [-1., 0., 0.],
                dist: -116.,
                children: [OPEN, SOLID],
            },
        ];
        let h = hulls(nodes, [0, 0, 0]);
        let hit = h.trace(0, [0., 0., 40.], [0., 0., -10.]).unwrap();
        assert!((hit.fraction - 0.4).abs() < 1e-5, "{}", hit.fraction);
        assert_eq!(hit.normal, [0., 0., 1.]);
        let hit = h.trace(0, [0., 0., 40.], [200., 0., 0.]).unwrap();
        assert!((hit.fraction - 0.58).abs() < 1e-5, "{}", hit.fraction);
        assert_eq!(hit.normal, [-1., 0., 0.]);
        // Already inside the floor: solid start, zero normal.
        let hit = h.trace(0, [0., 0., 30.], [0., 0., -10.]).unwrap();
        assert_eq!(hit.normal, [0.; 3]);
        assert_eq!(hit.fraction, 0.);
    }

    #[test]
    fn duck_hull_fits_where_the_standing_hull_cannot() {
        // Tunnel: floor z=0, ceiling z=40. Hull planes shrink by the hull's
        // half height, so only the crouch hull (18) passes between them.
        let nodes = [
            ClipNode {
                normal: [0., 0., -1.],
                dist: -4.,
                children: [1, SOLID],
            },
            ClipNode {
                normal: [0., 0., 1.],
                dist: 36.,
                children: [OPEN, SOLID],
            },
            ClipNode {
                normal: [0., 0., -1.],
                dist: -22.,
                children: [3, SOLID],
            },
            ClipNode {
                normal: [0., 0., 1.],
                dist: 18.,
                children: [OPEN, SOLID],
            },
        ];
        let h = hulls(nodes, [0, 0, 2]);
        assert!(
            h.trace(0, [0., 0., 20.], [0., 0., 0.001]).is_some(),
            "standing hull cannot fit the tunnel"
        );
        assert!(
            h.trace_duck(0, [0., 0., 20.], [0., 0., 0.001]).is_none(),
            "crouch hull fits the tunnel"
        );
    }

    #[test]
    fn missing_crouch_hull_falls_back_to_standing() {
        let nodes = [ClipNode {
            normal: [0., 0., 1.],
            dist: 36.,
            children: [OPEN, SOLID],
        }];
        let h = hulls(nodes, [0, 0, -1]);
        let duck = h.trace_duck(0, [0., 0., 40.], [0., 0., -10.]).unwrap();
        let stand = h.trace(0, [0., 0., 40.], [0., 0., -10.]).unwrap();
        assert_eq!(duck.fraction, stand.fraction);
        assert_eq!(duck.normal, stand.normal);
    }

    // The native sandbox floor grounds every hull at feet height z=0.
    #[test]
    fn flat_floor_stops_each_hull_at_its_own_surface() {
        let h = PlayerHulls::flat_floor();
        let drop = [0., 0., 72.];
        let stand = h.trace(0, drop, [0., 0., -80.]).unwrap();
        assert!(
            (stand.fraction * 80. - 36.).abs() < 1e-4,
            "{}",
            stand.fraction
        );
        assert_eq!(stand.normal, [0., 0., 1.]);
        let duck = h.trace_duck(0, drop, [0., 0., -80.]).unwrap();
        assert!(
            (duck.fraction * 80. - 54.).abs() < 1e-4,
            "{}",
            duck.fraction
        );
        // The point hull reads the floor surface, not an expanded hull.
        assert_eq!(h.point_contents(0, [500., -500., 1.]), Some(-1));
        assert_eq!(h.point_contents(0, [0., 0., -1.]), Some(SOLID));
        let ray = h
            .trace_point(0, [10., 10., 4.], [0., 0., -8.])
            .expect("point hull meets the floor");
        assert!((ray.fraction - 0.5).abs() < 1e-5, "{}", ray.fraction);
        assert_eq!(ray.normal, [0., 0., 1.]);
    }
}
