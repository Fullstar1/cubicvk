//! Amanatides & Woo (1987) fast 3D DDA voxel raycaster with exact box tests for
//! partial blocks (slabs, stairs): the DDA finds the cell, a slab-method intersection
//! finds the face inside it.

use glam::{IVec3, Vec3};

use crate::prototype::{BlockRegistry, BlockShape};
use crate::world::block::BlockId;
use crate::world::shape::shape_boxes;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RaycastHit {
    pub block: IVec3,
    pub normal: IVec3,
    pub block_id: BlockId,
    pub distance: f32,
    /// Exact world-space hit point: the cell-face entry for full cubes, the box face
    /// for partial blocks. Drives slab stacking and half-slab breaking.
    pub point: Vec3,
}

/// Ray/AABB intersection (slab method). Returns `(t, entry_normal)` where the ray
/// first touches the box at `origin + dir * t`; `None` when the ray misses or starts
/// inside the box.
fn ray_box(origin: Vec3, dir: Vec3, min: Vec3, max: Vec3) -> Option<(f32, IVec3)> {
    let mut t_min = f32::NEG_INFINITY;
    let mut t_max = f32::INFINITY;
    let mut normal = IVec3::ZERO;
    for axis in 0..3usize {
        let o = origin[axis];
        let d = dir[axis];
        let lo = min[axis];
        let hi = max[axis];
        if d.abs() < 1e-9 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let inv = 1.0 / d;
        let mut t1 = (lo - o) * inv;
        let mut t2 = (hi - o) * inv;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        if t1 > t_min {
            t_min = t1;
            // Entering through the low plane while travelling +axis, else the high plane.
            normal = if d > 0.0 {
                -axis_normal(axis)
            } else {
                axis_normal(axis)
            };
        }
        t_max = t_max.min(t2);
        if t_min > t_max {
            return None;
        }
    }
    if t_min >= 0.0 && t_max >= 0.0 {
        Some((t_min, normal))
    } else {
        None
    }
}

fn axis_normal(axis: usize) -> IVec3 {
    match axis {
        0 => IVec3::X,
        1 => IVec3::Y,
        _ => IVec3::Z,
    }
}

/// Cast a ray. `sample` returns `(block id, data byte)` per cell; `registry` supplies
/// shapes so partial blocks are hit on their real geometry, not the full cell.
pub fn raycast_voxel<F>(
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
    registry: &BlockRegistry,
    sample: F,
) -> Option<RaycastHit>
where
    F: Fn(IVec3) -> (BlockId, u8),
{
    let len = direction.length();
    if len < 1e-6 {
        return None;
    }
    let dir = direction / len;

    let mut voxel = origin.floor().as_ivec3();
    let step = IVec3::new(
        if dir.x > 0.0 {
            1
        } else if dir.x < 0.0 {
            -1
        } else {
            0
        },
        if dir.y > 0.0 {
            1
        } else if dir.y < 0.0 {
            -1
        } else {
            0
        },
        if dir.z > 0.0 {
            1
        } else if dir.z < 0.0 {
            -1
        } else {
            0
        },
    );

    let t_delta = Vec3::new(
        if step.x != 0 {
            (1.0 / dir.x).abs()
        } else {
            f32::INFINITY
        },
        if step.y != 0 {
            (1.0 / dir.y).abs()
        } else {
            f32::INFINITY
        },
        if step.z != 0 {
            (1.0 / dir.z).abs()
        } else {
            f32::INFINITY
        },
    );

    let frac = origin - voxel.as_vec3();
    let mut t_max = Vec3::new(
        if step.x > 0 {
            (1.0 - frac.x) * t_delta.x
        } else if step.x < 0 {
            frac.x * t_delta.x
        } else {
            f32::INFINITY
        },
        if step.y > 0 {
            (1.0 - frac.y) * t_delta.y
        } else if step.y < 0 {
            frac.y * t_delta.y
        } else {
            f32::INFINITY
        },
        if step.z > 0 {
            (1.0 - frac.z) * t_delta.z
        } else if step.z < 0 {
            frac.z * t_delta.z
        } else {
            f32::INFINITY
        },
    );

    let mut normal = IVec3::ZERO;
    let mut dist = 0.0f32;

    for _ in 0..128 {
        if dist > 0.001 {
            let (id, data) = sample(voxel);
            // The ray targets visible blocks, not only collidable ones. Decorative
            // modded blocks with `solid: false` can still be broken and picked.
            if id != BlockId::Air {
                let proto = registry.get(id);
                if proto.shape == BlockShape::Cube {
                    return Some(RaycastHit {
                        block: voxel,
                        normal,
                        block_id: id,
                        distance: dist,
                        point: origin + dir * dist,
                    });
                }
                // Partial block: hit its boxes, or keep marching through empty space.
                let exit = t_max.x.min(t_max.y).min(t_max.z);
                let cell_origin = voxel.as_vec3();
                let mut best: Option<(f32, IVec3)> = None;
                for box_ in shape_boxes(proto.shape, data).into_iter().flatten() {
                    let min = cell_origin + Vec3::from(box_.min);
                    let max = cell_origin + Vec3::from(box_.max);
                    if let Some((t, n)) = ray_box(origin, dir, min, max) {
                        if t >= dist - 1e-3
                            && t <= exit + 1e-3
                            && t <= max_distance
                            && best.is_none_or(|(bt, _)| t < bt)
                        {
                            best = Some((t, n));
                        }
                    }
                }
                if let Some((t, n)) = best {
                    return Some(RaycastHit {
                        block: voxel,
                        normal: n,
                        block_id: id,
                        distance: t,
                        point: origin + dir * t,
                    });
                }
            }
        }

        if t_max.x < t_max.y && t_max.x < t_max.z {
            dist = t_max.x;
            if dist > max_distance {
                break;
            }
            voxel.x += step.x;
            t_max.x += t_delta.x;
            normal = IVec3::new(-step.x, 0, 0);
        } else if t_max.y < t_max.z {
            dist = t_max.y;
            if dist > max_distance {
                break;
            }
            voxel.y += step.y;
            t_max.y += t_delta.y;
            normal = IVec3::new(0, -step.y, 0);
        } else {
            dist = t_max.z;
            if dist > max_distance {
                break;
            }
            voxel.z += step.z;
            t_max.z += t_delta.z;
            normal = IVec3::new(0, 0, -step.z);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::block::BlockId;
    use crate::world::chunk::flat_terrain_block;
    use crate::world::shape::{SLAB_BOTTOM, SLAB_TOP};

    fn flat_sample(pos: IVec3) -> (BlockId, u8) {
        (flat_terrain_block(pos.y), 0)
    }

    #[test]
    fn downward_ray_hits_grass_top_with_up_normal() {
        let registry = BlockRegistry::builtin();
        let hit = raycast_voxel(
            Vec3::new(0.5, 4.5, 0.5),
            Vec3::new(0.0, -1.0, 0.0),
            8.0,
            &registry,
            flat_sample,
        )
        .expect("should hit flat grass layer");

        assert_eq!(hit.block, IVec3::new(0, 0, 0));
        assert_eq!(hit.normal, IVec3::Y);
        assert_eq!(hit.block_id, BlockId::Grass);
        assert!(
            (hit.point.y - 1.0).abs() < 1e-4,
            "point on the cell top: {}",
            hit.point
        );
    }

    #[test]
    fn ray_lands_on_the_half_slab_top_not_the_cell_top() {
        let registry = BlockRegistry::builtin();
        let hit = raycast_voxel(
            Vec3::new(5.5, 4.5, 5.5),
            Vec3::new(0.0, -1.0, 0.0),
            8.0,
            &registry,
            |pos| {
                if pos == IVec3::new(5, 3, 5) {
                    (BlockId::Slab, SLAB_BOTTOM)
                } else {
                    (BlockId::Air, 0)
                }
            },
        )
        .expect("downward ray must land on the slab");
        assert_eq!(hit.block, IVec3::new(5, 3, 5));
        assert_eq!(hit.normal, IVec3::Y);
        assert!(
            (hit.point.y - 3.5).abs() < 1e-4,
            "hit the slab top at y=3.5, got {}",
            hit.point.y
        );
        assert!(
            (hit.distance - 1.0).abs() < 1e-4,
            "distance 4.5-3.5: {}",
            hit.distance
        );
    }

    #[test]
    fn ray_passes_over_a_bottom_slab_and_hits_the_ground() {
        let registry = BlockRegistry::builtin();
        // Grazing 0.25 above the slab top: the slab half of the cell is missed, the
        // ray continues into the cell below and lands on flat terrain.
        let hit = raycast_voxel(
            Vec3::new(5.5, 3.75, 5.5),
            Vec3::new(0.0, -1.0, 0.0),
            8.0,
            &registry,
            |pos| {
                if pos == IVec3::new(5, 3, 5) {
                    (BlockId::Slab, SLAB_BOTTOM)
                } else {
                    (flat_terrain_block(pos.y), 0)
                }
            },
        )
        .expect("ray keeps going past the slab");
        assert_eq!(hit.block, IVec3::new(5, 0, 5));
        assert!((hit.point.y - 1.0).abs() < 1e-4, "grass top: {}", hit.point);
    }

    #[test]
    fn ceiling_hanging_slab_is_hit_from_below() {
        let registry = BlockRegistry::builtin();
        let hit = raycast_voxel(
            Vec3::new(2.5, 1.5, 2.5),
            Vec3::new(0.0, 1.0, 0.0),
            8.0,
            &registry,
            |pos| {
                if pos == IVec3::new(2, 2, 2) {
                    (BlockId::Slab, SLAB_TOP)
                } else {
                    (BlockId::Air, 0)
                }
            },
        )
        .expect("upward ray must hit the hanging slab");
        assert_eq!(hit.normal, -IVec3::Y);
        assert!(
            (hit.point.y - 2.5).abs() < 1e-4,
            "bottom of the top slab: {}",
            hit.point
        );
    }
}
