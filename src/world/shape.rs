//! Block shapes beyond the plain cube: slabs (bottom, top, double, vertical) and stairs,
//! plus the `data` byte encoding, placement rules and break rules that turn a raycast hit
//! into the `(BlockId, data)` pair the world stores and the protocol carries.

use glam::{IVec3, Vec3};

use crate::prototype::{BlockPrototype, BlockRegistry, BlockShape};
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

/// Outline of a shape's boxes: the visible edges of the union's surface.
///
/// The convex hull is wrong for non-convex shapes - a stair's hull cuts a smooth
/// diagonal across the steps, which no real stair has. Every box edge is split at
/// its neighbours' boundaries and kept only when it is neither buried inside the
/// union nor a flat seam where two faces of the same orientation continue each
/// other. What survives is a set of axis-aligned segments following the shape's
/// real zig-zag profile: a slab outlines its own box, a stair gets its steps.
pub fn outline_edges(boxes: impl IntoIterator<Item = Aabb>) -> Vec<([f32; 3], [f32; 3])> {
    let boxes: Vec<Aabb> = boxes.into_iter().collect();
    const EPS: f32 = 1e-3;
    let inside = |b: &Aabb, p: [f32; 3]| -> bool {
        (0..3).all(|i| p[i] >= b.min[i] - EPS && p[i] <= b.max[i] + EPS)
    };
    // Hidden under the union (buried), or lying flat where two boxes' faces of
    // the same orientation meet - that seam is not part of the outline.
    let covered = |p0: [f32; 3], p1: [f32; 3]| -> bool {
        let axis = (0..3).find(|&i| (p0[i] - p1[i]).abs() > EPS).unwrap_or(3);
        if axis == 3 {
            return false;
        }
        let (t0, t1) = if axis == 0 {
            (1, 2)
        } else if axis == 1 {
            (0, 2)
        } else {
            (0, 1)
        };
        // Buried when every perpendicular offset around the segment is inside.
        let mut buried = true;
        'offsets: for s0 in [1.0f32, -1.0] {
            for s1 in [1.0f32, -1.0] {
                let off = |p: [f32; 3]| {
                    let mut q = p;
                    q[t0] += s0;
                    q[t1] += s1;
                    boxes.iter().any(|b| inside(b, q))
                };
                if !(off(p0) && off(p1)) {
                    buried = false;
                    break 'offsets;
                }
            }
        }
        if buried {
            return true;
        }
        // Flat seam: both endpoints lie on faces of two different boxes that
        // share an axis and a side, and therefore the same outward normal.
        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                for k in 0..3 {
                    for edge in [boxes[i].min[k], boxes[i].max[k]] {
                        if (boxes[j].min[k] - edge).abs() > EPS
                            && (boxes[j].max[k] - edge).abs() > EPS
                        {
                            continue;
                        }
                        let on_face = |b: &Aabb, p: [f32; 3]| -> bool {
                            (0..3).all(|m| {
                                if m == k {
                                    (p[m] - edge).abs() <= EPS
                                } else {
                                    p[m] >= b.min[m] - EPS && p[m] <= b.max[m] + EPS
                                }
                            })
                        };
                        if on_face(&boxes[i], p0)
                            && on_face(&boxes[i], p1)
                            && on_face(&boxes[j], p0)
                            && on_face(&boxes[j], p1)
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    };

    let mut segments = Vec::new();
    for (i, b) in boxes.iter().enumerate() {
        for axis in 0..3 {
            let (t0, t1) = if axis == 0 {
                (1, 2)
            } else if axis == 1 {
                (0, 2)
            } else {
                (0, 1)
            };
            for fixed0 in [b.min[t0], b.max[t0]] {
                for fixed1 in [b.min[t1], b.max[t1]] {
                    // Split the edge where other boxes' boundaries cross it.
                    let mut cuts = vec![b.min[axis], b.max[axis]];
                    for (j, other) in boxes.iter().enumerate() {
                        if j == i {
                            continue;
                        }
                        for c in [other.min[axis], other.max[axis]] {
                            if c > b.min[axis] + EPS && c < b.max[axis] - EPS {
                                cuts.push(c);
                            }
                        }
                    }
                    cuts.sort_by(|x, y| x.total_cmp(y));
                    cuts.dedup_by(|x, y| (*x - *y).abs() <= EPS);
                    for pair in cuts.windows(2) {
                        let (start, end) = (pair[0], pair[1]);
                        if end - start <= EPS {
                            continue;
                        }
                        let mut p0 = [0.0f32; 3];
                        let mut p1 = [0.0f32; 3];
                        p0[axis] = start;
                        p1[axis] = end;
                        p0[t0] = fixed0;
                        p1[t0] = fixed0;
                        p0[t1] = fixed1;
                        p1[t1] = fixed1;
                        if !covered(p0, p1) {
                            segments.push((p0, p1));
                        }
                    }
                }
            }
        }
    }
    segments
}

/// The `data` byte an icon or first-person viewmodel shows for `shape`: the resting
/// bottom slab, a normal stair, `0` for cubes. Placement still picks the real value.
pub fn representative_data(shape: BlockShape) -> u8 {
    match shape {
        BlockShape::Slab => SLAB_BOTTOM,
        BlockShape::VerticalSlab => SLAB_VERTICAL,
        BlockShape::Stairs => 0,
        BlockShape::Cube => 0,
        BlockShape::Door => 0,
    }
}

/// Does this stored cell hold a vertical panel? Legacy saves carry them as
/// `Slab` + `SLAB_VERTICAL`; new placements use the dedicated shape.
fn is_vertical_slab(proto: &BlockPrototype, data: u8) -> bool {
    proto.shape == BlockShape::VerticalSlab
        || (proto.shape == BlockShape::Slab && data & SLAB_VERTICAL != 0)
}

pub const SLAB_BOTTOM: u8 = 0b001;
pub const SLAB_TOP: u8 = 0b010;
pub const SLAB_VERTICAL: u8 = 0b1000;
pub const STAIR_UPSIDE_DOWN: u8 = 0b100;
/// A vertical slab filling the whole cell: set together with `SLAB_VERTICAL` and
/// the facing bits. Kept apart from the material bits because a facing of 3 is
/// exactly `SLAB_BOTTOM | SLAB_TOP` and would otherwise read as a horizontal
/// double slab (which is how a wall panel mounted against a -X face used to
/// appear as a full "double" block on placement).
pub const SLAB_SOLID: u8 = 0b1_0000;
/// Door leaf swung open. The low two bits of a door's `data` hold the facing
/// (shared with slabs/stairs); this bit flips the leaf about its hinge.
pub const DOOR_OPEN: u8 = 0b100;
/// Door hinged on the viewer's right edge; clear means the left edge (the
/// side the player aimed at when placing, Minecraft-style).
pub const DOOR_HINGE: u8 = 0b1000;
/// Floor-placed door leaf hugs the cell edge nearest the player instead of
/// the far edge (wall placements stay flush against their wall).
pub const DOOR_NEAR: u8 = 0b1_0000;
/// Upper half of a two-tall door: the cell above a floor placement holds the
/// same leaf data plus this bit; breaking or toggling either half affects both.
pub const DOOR_UPPER: u8 = 0b10_0000;
/// Leaf thickness, Minecraft's 3/16 of a cell.
const DOOR_THICKNESS: f32 = 0.1875;

/// Boxes of a lone vertical panel: a thin half of the cell with the material
/// on the side opposite the facing, so the flat face points out along the
/// facing bits (facing = the hit normal it was placed against).
fn vertical_panel_boxes(data: u8) -> [Option<Aabb>; 2] {
    let delta = facing_delta(data & 0b11);
    let axis = if delta.x != 0 { 0 } else { 2 };
    let positive = if axis == 0 { delta.x > 0 } else { delta.z > 0 };
    let (lo, hi) = if positive { (0.0, 0.5) } else { (0.5, 1.0) };
    let mut min = [0.0, 0.0, 0.0];
    let mut max = [1.0, 1.0, 1.0];
    min[axis] = lo;
    max[axis] = hi;
    [Some(Aabb::new(min, max)), None]
}

/// The boxes filling one cell for `shape` + `data`. `None` in the second slot means only
/// one box is present. A double slab is a single full box so its faces mesh like a cube.
pub fn shape_boxes(shape: BlockShape, data: u8) -> [Option<Aabb>; 2] {
    match shape {
        BlockShape::Cube => [Some(Aabb::FULL), None],
        BlockShape::Door => {
            let delta = facing_delta(data & 0b11);
            let facing_axis = if delta.x != 0 { 0 } else { 2 };
            let facing_sign = if delta.x != 0 {
                delta.x as f32
            } else {
                delta.z as f32
            };
            let lateral_axis = 2 - facing_axis;
            // Viewer-right on the lateral axis (matches placement_for).
            let right_sign = if facing_axis == 2 {
                facing_sign
            } else {
                -facing_sign
            };
            let mut min = [0.0, 0.0, 0.0];
            let mut max = [1.0, 1.0, 1.0];
            if data & DOOR_OPEN != 0 {
                // Swung about the hinge: a thin leaf against the hinge edge,
                // spanning the whole cell along the facing axis, so only the
                // hinge strip still blocks the passage.
                let to_hinge = if data & DOOR_HINGE == 0 {
                    -right_sign
                } else {
                    right_sign
                };
                if to_hinge > 0.0 {
                    min[lateral_axis] = 1.0 - DOOR_THICKNESS;
                } else {
                    max[lateral_axis] = DOOR_THICKNESS;
                }
            } else if data & DOOR_NEAR != 0 {
                // Closed floor door: flush against the cell edge nearest the
                // player (toward the facing direction) — never centred.
                if facing_sign > 0.0 {
                    min[facing_axis] = 1.0 - DOOR_THICKNESS;
                } else {
                    max[facing_axis] = DOOR_THICKNESS;
                }
            } else {
                // Closed wall door: flush against the cell edge opposite the
                // facing direction (the face you clicked) — against the wall.
                if facing_sign > 0.0 {
                    max[facing_axis] = DOOR_THICKNESS;
                } else {
                    min[facing_axis] = 1.0 - DOOR_THICKNESS;
                }
            }
            [Some(Aabb::new(min, max)), None]
        }
        BlockShape::Slab => {
            // Only horizontal doubles are recognised by the material-bit pair:
            // a wall panel with facing 3 (0b11) is exactly that pair plus
            // SLAB_VERTICAL and must stay a panel. Vertical doubles carry
            // SLAB_SOLID instead.
            let horizontal_double = data & SLAB_VERTICAL == 0
                && data & (SLAB_BOTTOM | SLAB_TOP) == (SLAB_BOTTOM | SLAB_TOP);
            if data & SLAB_SOLID != 0 || horizontal_double {
                [Some(Aabb::FULL), None]
            } else if data & SLAB_VERTICAL != 0 {
                vertical_panel_boxes(data)
            } else {
                let bottom = data & SLAB_BOTTOM != 0;
                let top = data & SLAB_TOP != 0;
                match (bottom, top) {
                    (true, false) => [Some(Aabb::new([0.0, 0.0, 0.0], [1.0, 0.5, 1.0])), None],
                    (false, true) => [Some(Aabb::new([0.0, 0.5, 0.0], [1.0, 1.0, 1.0])), None],
                    // An empty slab cell behaves like a full cube for safety.
                    _ => [Some(Aabb::FULL), None],
                }
            }
        }
        BlockShape::VerticalSlab => {
            // The dedicated vertical-slab item: same geometry as a legacy
            // `Slab` + `SLAB_VERTICAL` cell, keyed by shape instead of data.
            if data & SLAB_SOLID != 0 {
                [Some(Aabb::FULL), None]
            } else {
                vertical_panel_boxes(data)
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

    let mut result = match proto.shape {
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
            // Plain slabs only ever lie flat: on the floor, hanging from the
            // ceiling, or (for a side face) in the cell beyond it. The old
            // context-sensitive wall mount moved to the VerticalSlab item.
            let target = hit.block + hit.normal;
            let data = if hit.normal == -IVec3::Y {
                SLAB_TOP // hanging from the ceiling above
            } else {
                SLAB_BOTTOM // resting on the block below
            };
            Some((target, data))
        }
        BlockShape::VerticalSlab => {
            // Clicking the open flat face of an existing lone panel takes the
            // cell's other half: two halves make one solid block. The facing
            // survives so a later break can split the double back into the
            // panel you did not aim at.
            if is_vertical_slab(existing_proto, existing_data) && existing_data & SLAB_SOLID == 0 {
                let delta = facing_delta(existing_data & 0b11);
                let axis = if delta.x != 0 { 0 } else { 2 };
                let positive = if axis == 0 { delta.x > 0 } else { delta.z > 0 };
                let pointing_open = if positive {
                    hit.normal[axis] == 1
                } else {
                    hit.normal[axis] == -1
                };
                if hit.normal[axis] != 0 && pointing_open {
                    return Some((
                        hit.block,
                        SLAB_VERTICAL | SLAB_SOLID | (existing_data & 0b11),
                    ));
                }
            }
            // Clicking a vertical face of a full block mounts one flush against
            // that wall, its flat face pointing out along the hit normal.
            if hit.normal.y == 0 {
                let facing = facing_from_dir(hit.normal.as_vec3());
                Some((hit.block + hit.normal, SLAB_VERTICAL | facing))
            } else {
                // Floor or ceiling: stand the panel up with its flat face
                // turned toward the player.
                let to_player = player_pos + Vec3::new(0.5, 0.0, 0.5)
                    - (hit.block.as_vec3() + Vec3::splat(0.5));
                let flat = Vec3::new(to_player.x, 0.0, to_player.z);
                let facing = if flat.length_squared() < 1e-6 {
                    0
                } else {
                    facing_from_dir(flat)
                };
                Some((hit.block + hit.normal, SLAB_VERTICAL | facing))
            }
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
        BlockShape::Door => {
            let target = hit.block + hit.normal;
            // Against a wall the leaf takes that wall's facing; on a floor or
            // ceiling it turns to face the player, blocking the approach.
            let facing = if hit.normal.y == 0 {
                facing_from_dir(hit.normal.as_vec3())
            } else {
                let to_player = player_pos + Vec3::new(0.5, 0.0, 0.5) - (target.as_vec3() + 0.5);
                facing_from_dir(to_player)
            };
            // The hinge lands on the half of the clicked face the player
            // aimed at: left of the face centre hinges left, right hinges
            // right (Minecraft's door placement rule).
            let delta = facing_delta(facing);
            let facing_axis = if delta.x != 0 { 0 } else { 2 };
            let facing_sign = if delta.x != 0 {
                delta.x as f32
            } else {
                delta.z as f32
            };
            let right_sign = if facing_axis == 2 {
                facing_sign
            } else {
                -facing_sign
            };
            let lateral_axis = 2 - facing_axis;
            let face_center = hit.block.as_vec3() + Vec3::splat(0.5) + hit.normal.as_vec3() * 0.5;
            let offset = hit.point - face_center;
            let aim = if lateral_axis == 0 {
                offset.x
            } else {
                offset.z
            };
            let hinge = u8::from(aim * right_sign > 0.0) * DOOR_HINGE;
            // On a floor/ceiling the leaf hugs the edge nearest the player;
            // against a wall it stays flush with that wall (no DOOR_NEAR).
            let near = if hit.normal.y != 0 { DOOR_NEAR } else { 0 };
            Some((target, facing | hinge | near))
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
    };
    // Partial geometry in a fresh cell must never be destroyed: stack when
    // the halves combine into one block, otherwise the placement is refused
    // (clicking the ground through the empty half of a hanging slab used to
    // overwrite the slab above). Full cubes are left alone — a real raycast
    // only passes through cells their geometry does not cover.
    if let Some((target, data)) = result {
        if target != hit.block && world.is_loaded(target) {
            let target_id = world.get_block(target);
            if target_id != BlockId::Air {
                let target_proto = world.registry.get(target_id);
                if target_proto.shape != BlockShape::Cube {
                    let stackable = proto.shape == BlockShape::Slab
                        && target_proto.shape == BlockShape::Slab
                        && data & SLAB_VERTICAL == 0
                        && world.get_data(target) & SLAB_VERTICAL == 0;
                    result = if stackable {
                        let target_data = world.get_data(target);
                        let merged = target_data | data;
                        (merged != target_data).then_some((target, merged))
                    } else {
                        None
                    };
                }
            }
        }
    }
    result
}

/// The upper leaf of a two-tall door placed at `lower` with `data`: the same
/// facing/hinge/near bits plus [`DOOR_UPPER`], or `None` when the cell above
/// is occupied (the placement is refused as a whole).
pub fn door_upper_pair(world: &CubicWorld, lower: IVec3, data: u8) -> Option<(IVec3, u8)> {
    if data & DOOR_UPPER != 0 {
        return None;
    }
    let upper = lower + IVec3::Y;
    if world.get_block(upper) != BlockId::Air {
        return None;
    }
    Some((upper, data | DOOR_UPPER))
}

/// What a break leaves behind: `(id, data)` after removing the piece the hit touched.
/// `normal` is the hit's face normal: horizontal doubles use it (or the entry
/// height on side faces) to decide which half the player struck; vertical
/// slabs always break whole.
pub fn break_result(
    registry: &BlockRegistry,
    id: BlockId,
    data: u8,
    point: Vec3,
    normal: IVec3,
) -> (BlockId, u8) {
    if id == BlockId::Air {
        return (BlockId::Air, 0);
    }
    let proto = registry.get(id);
    if proto.shape == BlockShape::VerticalSlab
        || (proto.shape == BlockShape::Slab && data & SLAB_VERTICAL != 0)
    {
        // Vertical slabs (lone panel or solid double, current shape or the
        // legacy data flag) break whole: no magic leftover panel ever stays
        // behind in the cell (0.15.2 checklist).
        return (BlockId::Air, 0);
    }
    if proto.shape == BlockShape::Slab && data & SLAB_VERTICAL == 0 {
        let both = data & SLAB_BOTTOM != 0 && data & SLAB_TOP != 0;
        if both {
            // The face you aimed decides: hitting the top face removes the top
            // half, the bottom face the bottom half, and a side face uses the
            // height of the entry point (never "always the bottom half").
            let remaining = if normal.y > 0 {
                data & !SLAB_TOP
            } else if normal.y < 0 {
                data & !SLAB_BOTTOM
            } else {
                let frac_y = point.y - point.y.floor();
                if frac_y < 0.5 {
                    data & !SLAB_BOTTOM
                } else {
                    data & !SLAB_TOP
                }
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
    use crate::world::gen::Terrain;
    use glam::{IVec3, Vec3};
    use std::sync::Arc;

    fn world() -> CubicWorld {
        // Placement tests aim at hand-built hits on a known flat surface.
        let mut world = CubicWorld::new(false, Arc::new(BlockRegistry::builtin()));
        world.reset_with_terrain(false, Terrain::Flat);
        world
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

        // Facing -X (3) is 0b11 - the horizontal-double material bits - but with
        // SLAB_VERTICAL set it must still read as a thin panel, not a full block
        // (mounting against a -X face used to pop out a "double slab").
        let panel_w = boxes(BlockShape::Slab, SLAB_VERTICAL | 3);
        assert_eq!(panel_w.len(), 1);
        assert_eq!(panel_w[0].min[0], 0.5);
        assert_eq!(panel_w[0].max[0], 1.0);

        // A vertical double carries SLAB_SOLID and fills the cell.
        let vsolid = boxes(BlockShape::Slab, SLAB_VERTICAL | SLAB_SOLID | 3);

        // The dedicated VerticalSlab shape reads the same bytes.
        assert_eq!(
            boxes(BlockShape::VerticalSlab, SLAB_VERTICAL | 1),
            boxes(BlockShape::Slab, SLAB_VERTICAL | 1)
        );
        assert_eq!(
            boxes(BlockShape::VerticalSlab, SLAB_VERTICAL | SLAB_SOLID | 3),
            boxes(BlockShape::Slab, SLAB_VERTICAL | SLAB_SOLID | 3)
        );
        assert_eq!(vsolid, vec![Aabb::FULL]);
    }

    #[test]
    fn outline_of_a_slab_is_its_own_single_box() {
        let slab = shape_boxes(BlockShape::Slab, SLAB_BOTTOM);
        let edges = outline_edges(slab.into_iter().flatten());
        assert_eq!(edges.len(), 12, "a slab outline is exactly its box");
        for (a, b) in &edges {
            let axes = (0..3).filter(|&i| (a[i] - b[i]).abs() > 1e-4).count();
            assert_eq!(axes, 1, "outline edge must be axis-aligned");
        }
    }

    #[test]
    fn outline_of_a_stair_is_a_connected_zigzag_not_a_smooth_ramp() {
        let stair = shape_boxes(BlockShape::Stairs, 0);
        let edges = outline_edges(stair.into_iter().flatten());
        // A convex hull would cut a smooth diagonal across the steps; the real
        // outline keeps the whole step profile and needs more segments.
        assert!(
            (16..30).contains(&edges.len()),
            "zig-zag outline must keep the step edges, got {} segments",
            edges.len()
        );
        // Every segment runs along a single axis - a diagonal edge anywhere
        // would mean the smooth ramp slipped back in.
        for (a, b) in &edges {
            let axes = (0..3).filter(|&i| (a[i] - b[i]).abs() > 1e-4).count();
            assert_eq!(axes, 1, "outline edge must be axis-aligned");
        }
        // The riser: a vertical edge on the step's front face (z = 0.5).
        assert!(
            edges.iter().any(|(a, b)| {
                (a[0] - b[0]).abs() < 1e-4
                    && (a[2] - b[2]).abs() < 1e-4
                    && (a[1] - b[1]).abs() > 1e-4
                    && (a[2] - 0.5).abs() < 1e-4
            }),
            "missing the stair's vertical riser edge"
        );
        // Every vertex must be reachable by walking shared endpoints: one object.
        let key = |p: [f32; 3]| {
            (
                (p[0] * 1000.0).round() as i32,
                (p[1] * 1000.0).round() as i32,
                (p[2] * 1000.0).round() as i32,
            )
        };
        type Key = (i32, i32, i32);
        let mut adj: std::collections::HashMap<Key, Vec<Key>> = std::collections::HashMap::new();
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

        // The plain slab never mounts on a wall any more: a side face just
        // aims at the cell beyond, flat on the floor (0.15.3 split).
        world.set_block(IVec3::new(4, 0, 4), BlockId::Stone, false);
        let side = hit(
            IVec3::new(4, 0, 4),
            IVec3::X,
            Vec3::new(5.0, 0.5, 4.5),
            BlockId::Stone,
        );
        assert_eq!(
            placement_for(&world, &side, Vec3::new(8.0, 1.0, 4.5), BlockId::Slab),
            Some((IVec3::new(5, 0, 4), SLAB_BOTTOM))
        );
        // The dedicated vertical-slab item mounts flush against the same wall.
        assert_eq!(
            placement_for(
                &world,
                &side,
                Vec3::new(8.0, 1.0, 4.5),
                BlockId::VerticalSlab
            ),
            Some((IVec3::new(5, 0, 4), SLAB_VERTICAL | 1))
        );
    }

    #[test]
    fn vertical_slab_stands_on_the_floor_facing_the_player() {
        let world = world();
        let top = hit(
            IVec3::new(0, 0, 0),
            IVec3::Y,
            Vec3::new(0.5, 1.0, 0.5),
            BlockId::Grass,
        );
        // Player to the +Z side: the flat face turns toward them (facing 2).
        let placed = placement_for(
            &world,
            &top,
            Vec3::new(0.5, 1.0, 3.5),
            BlockId::VerticalSlab,
        )
        .expect("stands on the floor");
        assert_eq!(placed, (IVec3::new(0, 1, 0), SLAB_VERTICAL | 2));
        let panel = shape_boxes(BlockShape::VerticalSlab, placed.1);
        // Facing +Z: material hugs z = 0, the flat face looks out at z = 0.5.
        let leaf = panel[0].expect("panel box");
        assert_eq!(leaf.min[2], 0.0, "material against the far side");
        assert!((leaf.max[2] - 0.5).abs() < 1e-6, "flat face at mid-cell");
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
    fn vertical_slab_clicked_on_its_open_face_fills_the_cell() {
        let mut world = world();
        // Panel hugging x = 0 (facing +X): its open flat face is at x = 0.5.
        let panel = SLAB_VERTICAL | 1;
        world.set_block_data(IVec3::new(0, 1, 0), BlockId::Slab, panel, false);
        let through = hit(
            IVec3::new(0, 1, 0),
            IVec3::X,
            Vec3::new(0.5, 1.5, 0.5),
            BlockId::Slab,
        );
        let eye = Vec3::new(3.0, 1.5, 0.5);
        let placed = placement_for(&world, &through, eye, BlockId::VerticalSlab);
        let (cell, data) = placed.expect("clicking the open face fills the cell's other half");
        assert_eq!(cell, IVec3::new(0, 1, 0));
        assert_eq!(data, SLAB_VERTICAL | SLAB_SOLID | 1);
        // Two halves - vertical or horizontal - are one solid block.
        assert_eq!(
            shape_boxes(BlockShape::Slab, data),
            [Some(Aabb::FULL), None]
        );
    }

    #[test]
    fn ground_under_a_hanging_top_slab_stacks_instead_of_erasing_it() {
        let mut world = world();
        world.set_block(IVec3::new(0, 0, 0), BlockId::Grass, false);
        world.set_block_data(IVec3::new(0, 1, 0), BlockId::Slab, SLAB_TOP, false);
        // The ray passes the empty lower half of the hanging slab's cell and
        // hits the grass top with a +Y normal; the target cell holds the slab.
        let through = hit(
            IVec3::new(0, 0, 0),
            IVec3::Y,
            Vec3::new(0.5, 1.0, 0.5),
            BlockId::Grass,
        );
        assert_eq!(
            placement_for(&world, &through, Vec3::new(0.5, 0.0, 3.5), BlockId::Slab),
            Some((IVec3::new(0, 1, 0), SLAB_BOTTOM | SLAB_TOP))
        );
    }

    #[test]
    fn placement_never_overwrites_a_slab_half_that_is_already_there() {
        let mut world = world();
        world.set_block(IVec3::new(0, 0, 0), BlockId::Grass, false);
        world.set_block_data(IVec3::new(0, 1, 0), BlockId::Slab, SLAB_BOTTOM, false);
        let through = hit(
            IVec3::new(0, 0, 0),
            IVec3::Y,
            Vec3::new(0.5, 1.0, 0.5),
            BlockId::Grass,
        );
        // The bottom half is already there: stacking again changes nothing and
        // must not rewrite the cell (a rewrite used to wipe the top half).
        assert_eq!(
            placement_for(&world, &through, Vec3::new(0.5, 0.0, 3.5), BlockId::Slab),
            None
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
        // The aimed face decides: the top face clears the top half...
        assert_eq!(
            break_result(
                &registry,
                BlockId::Slab,
                both,
                Vec3::new(0.5, 1.0, 0.5),
                IVec3::Y,
            ),
            (BlockId::Slab, SLAB_BOTTOM),
            "striking the top face leaves the bottom half"
        );
        // ...the bottom face clears the bottom half, even at a low entry point.
        assert_eq!(
            break_result(
                &registry,
                BlockId::Slab,
                both,
                Vec3::new(0.5, 0.0, 0.5),
                -IVec3::Y,
            ),
            (BlockId::Slab, SLAB_TOP),
            "striking the bottom face leaves the top half"
        );
        // Side faces fall back to the height of the entry point.
        assert_eq!(
            break_result(
                &registry,
                BlockId::Slab,
                both,
                Vec3::new(0.0, 0.7, 0.5),
                -IVec3::X,
            ),
            (BlockId::Slab, SLAB_BOTTOM),
            "a high side hit clears the top half"
        );
        assert_eq!(
            break_result(
                &registry,
                BlockId::Slab,
                both,
                Vec3::new(0.0, 0.3, 0.5),
                -IVec3::X,
            ),
            (BlockId::Slab, SLAB_TOP),
            "a low side hit clears the bottom half"
        );
        // A lone half disappears entirely.
        assert_eq!(
            break_result(
                &registry,
                BlockId::Slab,
                SLAB_BOTTOM,
                Vec3::new(0.5, 1.0, 0.5),
                IVec3::Y,
            ),
            (BlockId::Air, 0)
        );
        // Stairs and full cubes break whole.
        assert_eq!(
            break_result(
                &registry,
                BlockId::Stairs,
                3,
                Vec3::new(0.5, 0.7, 0.5),
                IVec3::Y,
            ),
            (BlockId::Air, 0)
        );
        assert_eq!(
            break_result(
                &registry,
                BlockId::Stone,
                0,
                Vec3::new(0.5, 0.7, 0.5),
                IVec3::Y,
            ),
            (BlockId::Air, 0)
        );
    }

    #[test]
    fn breaking_a_vertical_double_removes_it_entirely() {
        let registry = BlockRegistry::builtin();
        // Solid vertical slab facing +X (material hugs x = 0).
        let solid = SLAB_VERTICAL | SLAB_SOLID | 1;
        // Every aim removes the whole double: no stone panel is left behind.
        assert_eq!(
            break_result(
                &registry,
                BlockId::Slab,
                solid,
                Vec3::new(1.0, 0.5, 0.5),
                IVec3::X
            ),
            (BlockId::Air, 0),
            "striking the +X face clears the cell"
        );
        assert_eq!(
            break_result(
                &registry,
                BlockId::Slab,
                solid,
                Vec3::new(0.0, 0.5, 0.5),
                -IVec3::X
            ),
            (BlockId::Air, 0),
            "striking the -X face clears the cell"
        );
        assert_eq!(
            break_result(
                &registry,
                BlockId::Slab,
                solid,
                Vec3::new(0.5, 1.0, 0.5),
                IVec3::Y
            ),
            (BlockId::Air, 0),
            "striking the top face clears the cell"
        );
        // A lone panel still breaks whole.
        assert_eq!(
            break_result(
                &registry,
                BlockId::Slab,
                SLAB_VERTICAL | 1,
                Vec3::new(0.2, 0.5, 0.5),
                IVec3::X
            ),
            (BlockId::Air, 0)
        );
        // The dedicated shape breaks whole as well, solid or lone.
        assert_eq!(
            break_result(
                &registry,
                BlockId::VerticalSlab,
                SLAB_VERTICAL | SLAB_SOLID | 1,
                Vec3::new(0.5, 0.5, 1.0),
                IVec3::Z
            ),
            (BlockId::Air, 0)
        );
        assert_eq!(
            break_result(
                &registry,
                BlockId::VerticalSlab,
                SLAB_VERTICAL | 2,
                Vec3::new(0.5, 0.5, 0.0),
                -IVec3::Z
            ),
            (BlockId::Air, 0)
        );
    }

    #[test]
    fn door_leaf_sits_on_the_cell_edge_and_swings_about_its_hinge() {
        // Closed against the far edge along the facing axis (facing +Z):
        // flush with the cell boundary, never a panel floating mid-cell.
        let closed = boxes(BlockShape::Door, 2);
        assert_eq!(closed.len(), 1);
        let leaf = closed[0];
        assert!((leaf.max[2] - DOOR_THICKNESS).abs() < 1e-6, "edge flush");
        assert_eq!(leaf.min[2], 0.0, "rests on the cell edge");
        assert_eq!(leaf.min[0], 0.0, "spans the cell in X");
        assert_eq!(leaf.max[1], 1.0, "full height");
        // Open, hinge left: the leaf swings to the viewer-left edge (low X
        // for facing +Z) and spans the full passage depth.
        let open_left = boxes(BlockShape::Door, 2 | DOOR_OPEN)[0];
        assert!(
            (open_left.max[0] - DOOR_THICKNESS).abs() < 1e-6,
            "hinge left"
        );
        assert_eq!(open_left.min[0], 0.0, "against the left edge");
        assert_eq!(open_left.min[2], 0.0, "still spans Z");
        assert_eq!(open_left.max[2], 1.0, "still spans Z");
        // A right hinge mirrors the leaf to the opposite edge.
        let open_right = boxes(BlockShape::Door, 2 | DOOR_OPEN | DOOR_HINGE)[0];
        assert!(
            (open_right.min[0] - (1.0 - DOOR_THICKNESS)).abs() < 1e-6,
            "hinge right"
        );
        assert_eq!(open_right.max[0], 1.0, "against the right edge");
        assert_eq!(open_right.min[2], 0.0, "still spans Z");
    }

    #[test]
    fn door_hinge_follows_the_aimed_half_of_the_clicked_face() {
        let w = world();
        // Clicking the +Z face of a block: facing +Z, viewer-right is +X.
        let right = hit(
            IVec3::new(0, 0, 0),
            IVec3::new(0, 0, 1),
            Vec3::new(0.8, 0.3, 1.0),
            BlockId::Stone,
        );
        let (target, data) =
            placement_for(&w, &right, Vec3::new(0.5, 1.0, 3.0), BlockId::Door).expect("places");
        assert_eq!(target, IVec3::new(0, 0, 1));
        assert_eq!(data & 0b11, 2, "wall facing");
        assert_ne!(data & DOOR_HINGE, 0, "aimed at the right half");
        assert_eq!(data & DOOR_OPEN, 0, "starts closed");
        assert_eq!(data & DOOR_NEAR, 0, "wall doors stay flush with the wall");
        // The same face aimed on its left half hinges left.
        let left = hit(
            IVec3::new(0, 0, 0),
            IVec3::new(0, 0, 1),
            Vec3::new(0.2, 0.3, 1.0),
            BlockId::Stone,
        );
        let (_, data_left) =
            placement_for(&w, &left, Vec3::new(0.5, 1.0, 3.0), BlockId::Door).expect("places");
        assert_eq!(data_left & DOOR_HINGE, 0, "aimed at the left half");
    }

    #[test]
    fn door_placed_on_the_floor_faces_the_player_and_breaks_whole() {
        let w = world();
        let h = hit(
            IVec3::new(0, 0, 0),
            IVec3::Y,
            Vec3::new(0.5, 1.0, 0.5),
            BlockId::Stone,
        );
        let (target, data) = placement_for(&w, &h, Vec3::new(0.5, 1.0, 2.5), BlockId::Door)
            .expect("door places on the clicked face");
        assert_eq!(target, IVec3::new(0, 1, 0));
        // The player stands toward +Z, so the leaf normal points at them.
        assert_eq!(data & 0b11, facing_from_dir(Vec3::new(0.0, 0.0, 1.0)));
        assert_eq!(data & DOOR_OPEN, 0, "starts closed");
        assert_eq!(data & DOOR_HINGE, 0, "aim dead centre hinges left");
        assert_ne!(data & DOOR_NEAR, 0, "floor doors hug the player's edge");
        // The leaf sits on the near edge of the cell: z in [1 - T, 1].
        let leaf = boxes(BlockShape::Door, data);
        assert!(
            (leaf[0].min[2] - (1.0 - DOOR_THICKNESS)).abs() < 1e-6,
            "leaf hugs the near edge, min z = {}",
            leaf[0].min[2]
        );
        // A floor door also claims the cell above: the upper leaf shares the
        // facing and carries DOOR_UPPER.
        let (upper, upper_data) = door_upper_pair(&w, target, data).expect("air above");
        assert_eq!(upper, IVec3::new(0, 2, 0));
        assert_eq!(upper_data & 0b11, data & 0b11, "same facing");
        assert_eq!(upper_data & DOOR_UPPER, DOOR_UPPER);
        // ...but only when the cell above is free.
        let mut blocked = world();
        blocked.set_block(IVec3::new(0, 2, 0), BlockId::Stone, false);
        assert_eq!(door_upper_pair(&blocked, target, data), None);
        // Breaking removes the whole door; only slabs split into halves.
        let registry = BlockRegistry::builtin();
        assert_eq!(
            break_result(
                &registry,
                BlockId::Door,
                data,
                Vec3::new(0.5, 1.5, 0.4375),
                IVec3::Z
            ),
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
