//! Block shapes beyond the plain cube: slabs (bottom, top, double, vertical) and stairs,
//! plus the `data` byte encoding, placement rules and break rules that turn a raycast hit
//! into the `(BlockId, data)` pair the world stores and the protocol carries.

use glam::{IVec3, Vec3};

use crate::prototype::{BlockRegistry, BlockShape};
use crate::world::block::BlockId;
use crate::world::raycast::RaycastHit;
use crate::world::CubicWorld;

/// Axis-aligned box in cell-local units `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    pub const FULL: Self = Self {
        min: [0.0, 0.0, 0.0],
        max: [1.0, 1.0, 1.0],
    };

    pub const fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }

    /// World-space copy shifted by the cell origin.
    pub fn at(self, origin: IVec3) -> Self {
        Self {
            min: [
                self.min[0] + origin.x as f32,
                self.min[1] + origin.y as f32,
                self.min[2] + origin.z as f32,
            ],
            max: [
                self.max[0] + origin.x as f32,
                self.max[1] + origin.y as f32,
                self.max[2] + origin.z as f32,
            ],
        }
    }
}

/// Facing codes shared by slabs, stairs and placement: 0 = -Z, 1 = +X, 2 = +Z, 3 = -X.
pub const fn facing_delta(facing: u8) -> IVec3 {
    match facing & 0b11 {
        0 => IVec3::new(0, 0, -1),
        1 => IVec3::new(1, 0, 0),
        2 => IVec3::new(0, 0, 1),
        _ => IVec3::new(-1, 0, 0),
    }
}

/// Quantise a horizontal direction to the nearest facing code.
pub fn facing_from_dir(dir: Vec3) -> u8 {
    if dir.x.abs() > dir.z.abs() {
        if dir.x > 0.0 {
            1
        } else {
            3
        }
    } else if dir.z > 0.0 {
        2
    } else {
        0
    }
}

/// Edges of the convex hull of a shape's boxes: one connected wireframe for any
/// geometry. A slab's hull is the slab itself; a stair's hull is a single wedge
/// instead of two stacked box outlines.
pub fn convex_hull_edges(boxes: impl IntoIterator<Item = Aabb>) -> Vec<([f32; 3], [f32; 3])> {
    let mut verts: Vec<[f32; 3]> = Vec::new();
    for b in boxes {
        for corner in [
            [b.min[0], b.min[1], b.min[2]],
            [b.max[0], b.min[1], b.min[2]],
            [b.min[0], b.max[1], b.min[2]],
            [b.max[0], b.max[1], b.min[2]],
            [b.min[0], b.min[1], b.max[2]],
            [b.max[0], b.min[1], b.max[2]],
            [b.min[0], b.max[1], b.max[2]],
            [b.max[0], b.max[1], b.max[2]],
        ] {
            if !verts.contains(&corner) {
                verts.push(corner);
            }
        }
    }
    if verts.len() < 4 {
        return Vec::new();
    }
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    const EPS: f32 = 1e-5;
    // Supporting planes: vertex triples whose plane leaves every point on one side.
    // Each plane's coplanar points are reduced to their 2D convex hull so interior
    // corners never join the outline.
    let mut faces: Vec<Vec<usize>> = Vec::new();
    let mut seen: Vec<Vec<usize>> = Vec::new();
    let n = verts.len();
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                let normal = cross(sub(verts[j], verts[i]), sub(verts[k], verts[i]));
                if dot(normal, normal) < 1e-12 {
                    continue;
                }
                let mut all_pos = true;
                let mut all_neg = true;
                let mut on_plane = Vec::new();
                for (l, v) in verts.iter().enumerate() {
                    let d = dot(normal, sub(*v, verts[i]));
                    all_pos &= d >= -EPS;
                    all_neg &= d <= EPS;
                    if d.abs() <= EPS {
                        on_plane.push(l);
                    }
                }
                if !(all_pos || all_neg) || on_plane.len() < 3 {
                    continue;
                }
                let mut key = on_plane.clone();
                key.sort_unstable();
                if seen.contains(&key) {
                    continue;
                }
                seen.push(key);
                // Orthonormal in-plane basis for the 2D hull below.
                let mut centre = [0.0f32; 3];
                for &l in &on_plane {
                    for axis in 0..3 {
                        centre[axis] += verts[l][axis] / on_plane.len() as f32;
                    }
                }
                let u_raw = sub(verts[on_plane[0]], centre);
                let u_len = dot(u_raw, u_raw).sqrt();
                if u_len <= EPS {
                    continue;
                }
                let u = [u_raw[0] / u_len, u_raw[1] / u_len, u_raw[2] / u_len];
                let w = {
                    let nlen = dot(normal, normal).sqrt();
                    let n = [normal[0] / nlen, normal[1] / nlen, normal[2] / nlen];
                    cross(n, u)
                };
                // Monotone chain over the projected points (drops interior corners
                // and collinear midpoints).
                let mut pts: Vec<(f32, f32, usize)> = on_plane
                    .iter()
                    .map(|&l| {
                        let v = sub(verts[l], centre);
                        (dot(v, u), dot(v, w), l)
                    })
                    .collect();
                pts.sort_by(|a, b| {
                    a.0.partial_cmp(&b.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                });
                let orient = |a: usize, b: usize, c: usize| {
                    (pts[b].0 - pts[a].0) * (pts[c].1 - pts[a].1)
                        - (pts[b].1 - pts[a].1) * (pts[c].0 - pts[a].0)
                };
                // Andrew's monotone chain over `pts` positions; collinear and
                // interior points fall out of the ring.
                let mut ring: Vec<usize> = Vec::new();
                for p in 0..pts.len() {
                    while ring.len() >= 2 {
                        let (a, b) = (ring[ring.len() - 2], ring[ring.len() - 1]);
                        if orient(a, b, p) > 0.0 {
                            break;
                        }
                        ring.pop();
                    }
                    ring.push(p);
                }
                let lower_len = ring.len() + 1;
                for p in (0..pts.len()).rev() {
                    while ring.len() >= lower_len {
                        let (a, b) = (ring[ring.len() - 2], ring[ring.len() - 1]);
                        if orient(a, b, p) > 0.0 {
                            break;
                        }
                        ring.pop();
                    }
                    ring.push(p);
                }
                ring.pop(); // closing point repeats the start
                let ring: Vec<usize> = ring.iter().map(|&p| pts[p].2).collect();
                if ring.len() >= 3 {
                    faces.push(ring);
                }
            }
        }
    }
    let mut edges: std::collections::BTreeSet<(usize, usize)> = std::collections::BTreeSet::new();
    for face in &faces {
        for t in 0..face.len() {
            let a = face[t];
            let b = face[(t + 1) % face.len()];
            edges.insert((a.min(b), a.max(b)));
        }
    }
    edges
        .into_iter()
        .map(|(a, b)| (verts[a], verts[b]))
        .collect()
}

/// The `data` byte an icon or first-person viewmodel shows for `shape`: the resting
/// bottom slab, a normal stair, `0` for cubes. Placement still picks the real value.
pub fn representative_data(shape: BlockShape) -> u8 {
    match shape {
        BlockShape::Slab => SLAB_BOTTOM,
        BlockShape::Stairs => 0,
        BlockShape::Cube => 0,
    }
}

pub const SLAB_BOTTOM: u8 = 0b001;
pub const SLAB_TOP: u8 = 0b010;
pub const SLAB_VERTICAL: u8 = 0b1000;
pub const STAIR_UPSIDE_DOWN: u8 = 0b100;

/// The boxes filling one cell for `shape` + `data`. `None` in the second slot means only
/// one box is present. A double slab is a single full box so its faces mesh like a cube.
pub fn shape_boxes(shape: BlockShape, data: u8) -> [Option<Aabb>; 2] {
    match shape {
        BlockShape::Cube => [Some(Aabb::FULL), None],
        BlockShape::Slab => {
            if data & SLAB_VERTICAL != 0 {
                // Wall panel: thin half of the cell, material on the side opposite the
                // facing so the flat face points out (facing = the hit normal it was
                // placed against).
                let delta = facing_delta(data & 0b11);
                let axis = if delta.x != 0 { 0 } else { 2 };
                let positive = if axis == 0 { delta.x > 0 } else { delta.z > 0 };
                let (lo, hi) = if positive { (0.0, 0.5) } else { (0.5, 1.0) };
                let mut min = [0.0, 0.0, 0.0];
                let mut max = [1.0, 1.0, 1.0];
                min[axis] = lo;
                max[axis] = hi;
                [Some(Aabb::new(min, max)), None]
            } else {
                let bottom = data & SLAB_BOTTOM != 0;
                let top = data & SLAB_TOP != 0;
                match (bottom, top) {
                    (true, true) => [Some(Aabb::FULL), None],
                    (true, false) => [Some(Aabb::new([0.0, 0.0, 0.0], [1.0, 0.5, 1.0])), None],
                    (false, true) => [Some(Aabb::new([0.0, 0.5, 0.0], [1.0, 1.0, 1.0])), None],
                    // An empty slab cell behaves like a full cube for safety.
                    (false, false) => [Some(Aabb::FULL), None],
                }
            }
        }
        BlockShape::Stairs => {
            let facing = data & 0b11;
            let upside = data & STAIR_UPSIDE_DOWN != 0;
            let full = if upside {
                Aabb::new([0.0, 0.5, 0.0], [1.0, 1.0, 1.0])
            } else {
                Aabb::new([0.0, 0.0, 0.0], [1.0, 0.5, 1.0])
            };
            let delta = facing_delta(facing);
            // The step half sits on the side the stair ascends towards.
            let mut step_min = [0.0, if upside { 0.0 } else { 0.5 }, 0.0];
            let mut step_max = [1.0, if upside { 0.5 } else { 1.0 }, 1.0];
            let (axis, lo, hi) = if delta.z < 0 {
                (2, 0.0, 0.5)
            } else if delta.z > 0 {
                (2, 0.5, 1.0)
            } else if delta.x > 0 {
                (0, 0.5, 1.0)
            } else {
                (0, 0.0, 0.5)
            };
            step_min[axis] = lo;
            step_max[axis] = hi;
            [Some(full), Some(Aabb::new(step_min, step_max))]
        }
    }
}

/// Texture layer for one face of `proto` in cell `data`: horizontal logs swap the end
/// grain onto the faces perpendicular to their axis.
pub fn face_layer_for(proto: &crate::prototype::BlockPrototype, data: u8, face: usize) -> u32 {
    if proto.oriented && data != 0 {
        let axis = if data == 1 { 1 } else { 2 }; // 1 = along X, 2 = along Z
        let face_axis = match face {
            0 | 1 => 0,
            2 | 3 => 1,
            _ => 2,
        };
        if face_axis == axis {
            proto.layers[0] // end grain
        } else {
            proto.layers[2] // bark
        }
    } else {
        proto.face_layer(face)
    }
}

/// Does a neighbour's box fully cover our face `fi` of `our`? Faces lie on the cell
/// boundary; coverage means touching that plane and spanning our extent on both tangents.
pub fn neighbor_covers(neighbor: Aabb, fi: usize, our: Aabb) -> bool {
    let axis = match fi {
        2 | 3 => 0,
        0 | 1 => 1,
        _ => 2,
    };
    let plane_hi = fi == 0 || fi == 2 || fi == 4;
    let plane = if plane_hi {
        our.max[axis]
    } else {
        our.min[axis]
    };
    let touches = if plane_hi {
        (neighbor.min[axis] - plane).abs() < 1e-4
    } else {
        (neighbor.max[axis] - plane).abs() < 1e-4
    };
    if !touches {
        return false;
    }
    for tangent in 0..3 {
        if tangent == axis {
            continue;
        }
        if neighbor.min[tangent] > our.min[tangent] + 1e-4
            || neighbor.max[tangent] < our.max[tangent] - 1e-4
        {
            return false;
        }
    }
    true
}

/// Where a placement lands: the cell to write and the `data` byte. `None` = no placement
/// (blocked, or nothing selected).
pub fn placement_for(
    world: &CubicWorld,
    hit: &RaycastHit,
    player_pos: Vec3,
    selected: BlockId,
) -> Option<(IVec3, u8)> {
    if selected == BlockId::Air {
        return None;
    }
    let proto = world.registry.get(selected);
    let frac_y = hit.point.y - hit.block.y as f32;
    let existing = world.get_block(hit.block);
    let existing_data = world.get_data(hit.block);
    let existing_proto = world.registry.get(existing);

    match proto.shape {
        BlockShape::Slab => {
            // Stacking: clicking the internal face of a half slab fills the other half
            // of the SAME cell (a "double slab").
            if existing_proto.shape == BlockShape::Slab && existing_data & SLAB_VERTICAL == 0 {
                if hit.normal == IVec3::Y
                    && existing_data & SLAB_BOTTOM != 0
                    && existing_data & SLAB_TOP == 0
                    && (0.45..=0.55).contains(&frac_y)
                {
                    return Some((hit.block, existing_data | SLAB_TOP));
                }
                if hit.normal == -IVec3::Y
                    && existing_data & SLAB_TOP != 0
                    && existing_data & SLAB_BOTTOM == 0
                    && (0.45..=0.55).contains(&frac_y)
                {
                    return Some((hit.block, existing_data | SLAB_BOTTOM));
                }
            }
            // Vertical slab: clicking a vertical face of a full block mounts one flush
            // against that wall, its flat face pointing out along the hit normal.
            if hit.normal.y == 0
                && !(existing_proto.shape == BlockShape::Slab && existing_data & SLAB_VERTICAL == 0)
            {
                let facing = facing_from_dir(hit.normal.as_vec3());
                return Some((hit.block + hit.normal, SLAB_VERTICAL | facing));
            }
            let target = hit.block + hit.normal;
            let data = if hit.normal == -IVec3::Y {
                SLAB_TOP // hanging from the ceiling above
            } else {
                SLAB_BOTTOM // resting on the block below
            };
            Some((target, data))
        }
        BlockShape::Stairs => {
            let target = hit.block + hit.normal;
            // Ascend away from the player.
            let to_player = player_pos + Vec3::new(0.5, 0.0, 0.5) - (target.as_vec3() + 0.5);
            let facing = facing_from_dir(-to_player);
            let upside = hit.normal == -IVec3::Y || (hit.normal.y == 0 && frac_y > 0.5);
            let data = facing | if upside { STAIR_UPSIDE_DOWN } else { 0 };
            Some((target, data))
        }
        BlockShape::Cube => {
            let target = hit.block + hit.normal;
            let data = if proto.oriented {
                if hit.normal.y == 0 {
                    if hit.normal.x != 0 {
                        1
                    } else {
                        2
                    }
                } else {
                    0
                }
            } else {
                0
            };
            Some((target, data))
        }
    }
}

/// What a break leaves behind: `(id, data)` after removing the piece the hit touched.
pub fn break_result(registry: &BlockRegistry, id: BlockId, data: u8, point: Vec3) -> (BlockId, u8) {
    if id == BlockId::Air {
        return (BlockId::Air, 0);
    }
    let proto = registry.get(id);
    if proto.shape == BlockShape::Slab && data & SLAB_VERTICAL == 0 {
        let both = data & SLAB_BOTTOM != 0 && data & SLAB_TOP != 0;
        if both {
            let frac_y = point.y - point.y.floor();
            let remaining = if frac_y < 0.5 {
                data & !SLAB_BOTTOM
            } else {
                data & !SLAB_TOP
            };
            if remaining == 0 {
                return (BlockId::Air, 0);
            }
            return (id, remaining);
        }
    }
    (BlockId::Air, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prototype::BlockRegistry;
    use crate::world::block::BlockId;
    use glam::{IVec3, Vec3};
    use std::sync::Arc;

    fn world() -> CubicWorld {
        CubicWorld::new(false, Arc::new(BlockRegistry::builtin()))
    }

    fn hit(block: IVec3, normal: IVec3, point: Vec3, id: BlockId) -> RaycastHit {
        RaycastHit {
            block,
            normal,
            block_id: id,
            distance: 1.0,
            point,
        }
    }

    fn boxes(shape: BlockShape, data: u8) -> Vec<Aabb> {
        shape_boxes(shape, data).into_iter().flatten().collect()
    }

    #[test]
    fn slab_boxes_match_halves_double_and_vertical() {
        let bottom = boxes(BlockShape::Slab, SLAB_BOTTOM);
        assert_eq!(bottom.len(), 1);
        assert_eq!(bottom[0].max[1], 0.5);

        let top = boxes(BlockShape::Slab, SLAB_TOP);
        assert_eq!(top[0].min[1], 0.5);
        assert_eq!(top[0].max[1], 1.0);

        // A double slab fills the cell so it meshes like a cube.
        let double = boxes(BlockShape::Slab, SLAB_BOTTOM | SLAB_TOP);
        assert_eq!(double, vec![Aabb::FULL]);

        // Vertical panel facing +X hugs the wall side (local x in [0, 0.5]).
        let panel = boxes(BlockShape::Slab, SLAB_VERTICAL | 1);
        assert_eq!(panel.len(), 1);
        assert_eq!(panel[0].min[0], 0.0);
        assert_eq!(panel[0].max[0], 0.5);
        assert_eq!(panel[0].min[1], 0.0);
        assert_eq!(panel[0].max[1], 1.0);

        // Facing -Z hugs the far side of its cell: z in [0.5, 1].
        let panel_n = boxes(BlockShape::Slab, SLAB_VERTICAL);
        assert_eq!(panel_n[0].min[2], 0.5);
        assert_eq!(panel_n[0].max[2], 1.0);
    }

    #[test]
    fn hull_of_a_slab_is_its_own_single_box() {
        let slab = shape_boxes(BlockShape::Slab, SLAB_BOTTOM);
        let edges = convex_hull_edges(slab.into_iter().flatten());
        assert_eq!(edges.len(), 12, "a slab hull is exactly its box");
    }

    #[test]
    fn hull_of_a_stair_is_one_connected_object_not_two_boxes() {
        let stair = shape_boxes(BlockShape::Stairs, 0);
        let edges = convex_hull_edges(stair.into_iter().flatten());
        // Two separate box outlines would push 24 edges; the hull merges them
        // into a single pentagon-prism wireframe.
        assert!(
            (12..24).contains(&edges.len()),
            "hull must merge the two stair boxes, got {} edges",
            edges.len()
        );
        // Every vertex must be reachable by walking shared endpoints: one object.
        let key = |p: [f32; 3]| {
            (
                (p[0] * 1000.0).round() as i32,
                (p[1] * 1000.0).round() as i32,
                (p[2] * 1000.0).round() as i32,
            )
        };
        let mut adj: std::collections::HashMap<(i32, i32, i32), Vec<(i32, i32, i32)>> =
            std::collections::HashMap::new();
        for (a, b) in &edges {
            let (ka, kb) = (key(*a), key(*b));
            adj.entry(ka).or_default().push(kb);
            adj.entry(kb).or_default().push(ka);
        }
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![key(edges[0].0)];
        while let Some(k) = stack.pop() {
            if seen.insert(k) {
                for next in adj.get(&k).into_iter().flatten() {
                    stack.push(*next);
                }
            }
        }
        assert_eq!(
            seen.len(),
            adj.len(),
            "outline must be a single connected wireframe"
        );
    }

    #[test]
    fn stair_boxes_build_a_riser_that_flips_upside_down() {
        // Ascending towards -Z: full lower step, upper half on the -Z side.
        let stair = boxes(BlockShape::Stairs, 0);
        assert_eq!(stair.len(), 2);
        assert_eq!(stair[0], Aabb::new([0.0, 0.0, 0.0], [1.0, 0.5, 1.0]));
        assert_eq!(stair[1].min[2], 0.0);
        assert_eq!(stair[1].max[2], 0.5);
        assert_eq!(stair[1].min[1], 0.5);

        // Upside-down: upper slab plus a lower step on the facing (+X) side.
        let flipped = boxes(BlockShape::Stairs, 1 | STAIR_UPSIDE_DOWN);
        assert_eq!(flipped[0], Aabb::new([0.0, 0.5, 0.0], [1.0, 1.0, 1.0]));
        assert_eq!(flipped[1].min[0], 0.5);
        assert_eq!(flipped[1].max[1], 0.5);
    }

    #[test]
    fn slab_placement_aims_by_the_face_you_click() {
        let mut world = world();
        // Top of a block: resting bottom half in the cell above.
        let down = hit(
            IVec3::new(0, 0, 0),
            IVec3::Y,
            Vec3::new(0.5, 1.0, 0.5),
            BlockId::Grass,
        );
        assert_eq!(
            placement_for(&world, &down, Vec3::new(0.5, 1.0, 3.5), BlockId::Slab),
            Some((IVec3::new(0, 1, 0), SLAB_BOTTOM))
        );
        // A lone top slab overhead: aiming at its underside fills the cell's other half.
        world.set_block_data(IVec3::new(0, 1, 0), BlockId::Slab, SLAB_TOP, false);
        let (cell, data) = placement_for(
            &world,
            &hit(
                IVec3::new(0, 1, 0),
                -IVec3::Y,
                // Underside of the top half: local y = 0.5 -> world y = 1.5.
                Vec3::new(0.5, 1.5, 0.5),
                BlockId::Slab,
            ),
            Vec3::new(0.5, 0.0, 3.5),
            BlockId::Slab,
        )
        .expect("stacks into a double slab");
        assert_eq!(cell, IVec3::new(0, 1, 0));
        assert_eq!(data, SLAB_BOTTOM | SLAB_TOP);

        // Clicking a full block's side mounts a vertical panel facing outwards.
        world.set_block(IVec3::new(4, 0, 4), BlockId::Stone, false);
        let side = hit(
            IVec3::new(4, 0, 4),
            IVec3::X,
            Vec3::new(5.0, 0.5, 4.5),
            BlockId::Stone,
        );
        assert_eq!(
            placement_for(&world, &side, Vec3::new(8.0, 1.0, 4.5), BlockId::Slab),
            Some((IVec3::new(5, 0, 4), SLAB_VERTICAL | 1))
        );
    }

    #[test]
    fn stacking_a_bottom_slab_fills_the_top_half_of_the_same_cell() {
        let mut world = world();
        world.set_block_data(IVec3::new(2, 1, 2), BlockId::Slab, SLAB_BOTTOM, false);
        // Click the exposed mid-plane face of that slab (normal +Y, point at y=x.5).
        let mid = hit(
            IVec3::new(2, 1, 2),
            IVec3::Y,
            Vec3::new(2.5, 1.5, 2.5),
            BlockId::Slab,
        );
        assert_eq!(
            placement_for(&world, &mid, Vec3::new(2.5, 2.0, 5.0), BlockId::Slab),
            Some((IVec3::new(2, 1, 2), SLAB_BOTTOM | SLAB_TOP))
        );
    }

    #[test]
    fn stairs_face_away_from_the_player_and_flip_on_underside() {
        let world = world();
        // Player stands south (+Z) of the target: the stair ascends north (-Z).
        let on_top = hit(
            IVec3::new(0, 0, 0),
            IVec3::Y,
            Vec3::new(0.5, 1.0, 0.5),
            BlockId::Grass,
        );
        let (cell, data) =
            placement_for(&world, &on_top, Vec3::new(0.5, 1.0, 4.5), BlockId::Stairs)
                .expect("stairs place");
        assert_eq!(cell, IVec3::new(0, 1, 0));
        assert_eq!(data & 0b11, 0, "facing -Z (away from a player at +Z)");
        assert_eq!(data & STAIR_UPSIDE_DOWN, 0);

        // Placing against a ceiling flips them upside down.
        let (.., data) = placement_for(
            &world,
            &hit(
                IVec3::new(0, 1, 0),
                -IVec3::Y,
                Vec3::new(0.5, 1.0, 0.5),
                BlockId::Grass,
            ),
            Vec3::new(0.5, 0.0, 4.5),
            BlockId::Stairs,
        )
        .expect("upside-down stairs place");
        assert!(data & STAIR_UPSIDE_DOWN != 0);
    }

    #[test]
    fn logs_lay_horizontal_against_a_wall_and_stay_vertical_on_top() {
        let world = world();
        let side = hit(
            IVec3::new(0, 0, 0),
            IVec3::X,
            Vec3::new(1.0, 0.5, 0.5),
            BlockId::Grass,
        );
        assert_eq!(
            placement_for(&world, &side, Vec3::new(4.0, 1.0, 0.5), BlockId::Log),
            Some((IVec3::new(1, 0, 0), 1)),
            "against a +X wall the log runs along X"
        );
        let on_top = hit(
            IVec3::new(0, 0, 0),
            IVec3::Y,
            Vec3::new(0.5, 1.0, 0.5),
            BlockId::Grass,
        );
        assert_eq!(
            placement_for(&world, &on_top, Vec3::new(0.5, 1.0, 3.5), BlockId::Log),
            Some((IVec3::new(0, 1, 0), 0)),
            "placed on the ground a log stands vertical"
        );
    }

    #[test]
    fn breaking_a_double_slab_removes_only_the_hit_half() {
        let registry = BlockRegistry::builtin();
        let both = SLAB_BOTTOM | SLAB_TOP;
        assert_eq!(
            break_result(&registry, BlockId::Slab, both, Vec3::new(0.5, 1.2, 0.5)),
            (BlockId::Slab, SLAB_TOP),
            "aiming low (frac < 0.5) clears the bottom half"
        );
        assert_eq!(
            break_result(&registry, BlockId::Slab, both, Vec3::new(0.5, 1.7, 0.5)),
            (BlockId::Slab, SLAB_BOTTOM),
            "aiming high clears the top half"
        );
        // A lone half disappears entirely.
        assert_eq!(
            break_result(
                &registry,
                BlockId::Slab,
                SLAB_BOTTOM,
                Vec3::new(0.5, 1.2, 0.5)
            ),
            (BlockId::Air, 0)
        );
        // Stairs and full cubes break whole.
        assert_eq!(
            break_result(&registry, BlockId::Stairs, 3, Vec3::new(0.5, 1.7, 0.5)),
            (BlockId::Air, 0)
        );
        assert_eq!(
            break_result(&registry, BlockId::Stone, 0, Vec3::new(0.5, 1.7, 0.5)),
            (BlockId::Air, 0)
        );
    }

    #[test]
    fn horizontal_logs_swap_the_end_grain_onto_their_axis_faces() {
        let registry = BlockRegistry::builtin();
        let log = registry.get(BlockId::Log);
        assert!(log.oriented);
        let side = log.layers[2];
        let end = log.layers[0];
        // Vertical (data 0): top/bottom are end grain, sides bark.
        assert_eq!(face_layer_for(log, 0, 0), end);
        assert_eq!(face_layer_for(log, 0, 2), side);
        // Along X (data 1): +X/-X show rings, everything else bark.
        assert_eq!(face_layer_for(log, 1, 2), end);
        assert_eq!(face_layer_for(log, 1, 3), end);
        assert_eq!(face_layer_for(log, 1, 0), side);
        assert_eq!(face_layer_for(log, 1, 4), side);
        // Along Z (data 2): +Z/-Z show rings.
        assert_eq!(face_layer_for(log, 2, 4), end);
        assert_eq!(face_layer_for(log, 2, 5), end);
        assert_eq!(face_layer_for(log, 2, 2), side);
    }

    #[test]
    fn world_roundtrips_block_data_and_snapshots_carry_it() {
        let mut world = world();
        let touched = world.set_block_data(IVec3::new(3, 5, 3), BlockId::Slab, SLAB_BOTTOM, false);
        assert!(!touched.is_empty());
        assert_eq!(world.get_block(IVec3::new(3, 5, 3)), BlockId::Slab);
        assert_eq!(world.get_data(IVec3::new(3, 5, 3)), SLAB_BOTTOM);

        let snaps = world.modified_chunk_snapshots();
        let (_, blocks, data) = snaps
            .iter()
            .find(|(c, _, _)| *c == IVec3::new(0, 0, 0))
            .expect("edited chunk is in the snapshot set");
        let idx = crate::world::chunk::local_index(3, 5, 3);
        assert_eq!(blocks[idx], BlockId::Slab);
        assert_eq!(data[idx], SLAB_BOTTOM);

        // Replacing the block resets its data.
        world.set_block(IVec3::new(3, 5, 3), BlockId::Stone, false);
        assert_eq!(world.get_data(IVec3::new(3, 5, 3)), 0);
    }
}
