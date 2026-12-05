//! Amanatides & Woo (1987) fast 3D DDA voxel raycaster.

use glam::{IVec3, Vec3};

use crate::world::block::BlockId;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RaycastHit {
    pub block: IVec3,
    pub normal: IVec3,
    pub block_id: BlockId,
    pub distance: f32,
}

pub fn raycast_voxel<F>(
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
    sample: F,
) -> Option<RaycastHit>
where
    F: Fn(IVec3) -> BlockId,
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
            let id = sample(voxel);
            // The ray targets visible blocks, not only collidable ones. Decorative
            // modded blocks with `solid: false` can still be broken and picked.
            if id != BlockId::Air {
                return Some(RaycastHit {
                    block: voxel,
                    normal,
                    block_id: id,
                    distance: dist,
                });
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
    use crate::world::chunk::flat_terrain_block;

    #[test]
    fn downward_ray_hits_grass_top_with_up_normal() {
        let hit = raycast_voxel(
            Vec3::new(0.5, 4.5, 0.5),
            Vec3::new(0.0, -1.0, 0.0),
            8.0,
            |p| flat_terrain_block(p.y),
        )
        .expect("should hit flat grass layer");

        assert_eq!(hit.block, IVec3::new(0, 0, 0));
        assert_eq!(hit.normal, IVec3::Y);
        assert_eq!(hit.block_id, BlockId::Grass);
    }
}
