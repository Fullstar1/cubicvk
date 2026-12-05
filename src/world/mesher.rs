//! Face-culled cubic chunk mesher with cross-chunk 4-neighbor baked Ambient Occlusion
//! and AO-symmetric quad diagonal flipping.

use bytemuck::{Pod, Zeroable};
use glam::IVec3;

use crate::prototype::BlockRegistry;
use crate::world::block::{connected_edge_mask, BlockId};
use crate::world::chunk::{local_index, CubicChunk, CHUNK_SIZE_I32};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VoxelVertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub layer: f32,
    pub packed_face: f32,
    pub ao: f32,
}

/// One cube face: outward normal, unit-cube corners in winding order, the uv each corner
/// carries and the two axes the texture runs along. Shared with the player model so its
/// boxes are wound and textured exactly like world cubes.
pub(crate) struct FaceDef {
    pub(crate) normal: [i32; 3],
    pub(crate) corners: [[i32; 3]; 4],
    pub(crate) uvs: [[f32; 2]; 4],
    pub(crate) t_axes: [usize; 2],
}

#[derive(Default)]
pub struct ChunkMeshData {
    pub opaque_vertices: Vec<VoxelVertex>,
    pub opaque_indices: Vec<u32>,
    pub trans_vertices: Vec<VoxelVertex>,
    pub trans_indices: Vec<u32>,
}

impl ChunkMeshData {
    pub fn is_empty(&self) -> bool {
        self.opaque_indices.is_empty() && self.trans_indices.is_empty()
    }
}

/// Faces in the order the voxel shader lights them: +Y top, -Y bottom, +X, -X, +Z, -Z.
pub(crate) const FACES: [FaceDef; 6] = [
    // 0: +Y (top)
    FaceDef {
        normal: [0, 1, 0],
        corners: [[0, 1, 1], [1, 1, 1], [1, 1, 0], [0, 1, 0]],
        uvs: [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        t_axes: [0, 2],
    },
    // 1: -Y (bottom)
    FaceDef {
        normal: [0, -1, 0],
        corners: [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
        uvs: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        t_axes: [0, 2],
    },
    // 2: +X (east)
    FaceDef {
        normal: [1, 0, 0],
        corners: [[1, 0, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1]],
        uvs: [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        t_axes: [1, 2],
    },
    // 3: -X (west)
    FaceDef {
        normal: [-1, 0, 0],
        corners: [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
        uvs: [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        t_axes: [1, 2],
    },
    // 4: +Z (south)
    FaceDef {
        normal: [0, 0, 1],
        corners: [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        uvs: [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        t_axes: [0, 1],
    },
    // 5: -Z (north)
    FaceDef {
        normal: [0, 0, -1],
        corners: [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]],
        uvs: [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        t_axes: [0, 1],
    },
];

const AO_CURVE: [f32; 4] = [0.46, 0.67, 0.84, 1.0];

pub fn mesh_cubic_chunk<F, O>(
    registry: &BlockRegistry,
    chunk: &CubicChunk,
    sample_world: F,
    neighbor_opaque: O,
) -> ChunkMeshData
where
    F: Fn(IVec3) -> BlockId,
    O: Fn(IVec3) -> bool,
{
    let mut out = ChunkMeshData::default();

    // Fast-path 1: completely empty sky cube
    if chunk.is_empty() {
        return out;
    }

    // Fast-path 2: completely solid underground cube sealed by 6 fully opaque cubes
    if chunk.is_fully_opaque()
        && neighbor_opaque(chunk.coord + IVec3::X)
        && neighbor_opaque(chunk.coord - IVec3::X)
        && neighbor_opaque(chunk.coord + IVec3::Y)
        && neighbor_opaque(chunk.coord - IVec3::Y)
        && neighbor_opaque(chunk.coord + IVec3::Z)
        && neighbor_opaque(chunk.coord - IVec3::Z)
    {
        return out;
    }

    let base = chunk.coord * CHUNK_SIZE_I32;
    let get = |lx: i32, ly: i32, lz: i32| -> BlockId {
        if (0..CHUNK_SIZE_I32).contains(&lx)
            && (0..CHUNK_SIZE_I32).contains(&ly)
            && (0..CHUNK_SIZE_I32).contains(&lz)
        {
            chunk.blocks[local_index(lx as usize, ly as usize, lz as usize)]
        } else {
            sample_world(base + IVec3::new(lx, ly, lz))
        }
    };

    for ly in 0..CHUNK_SIZE_I32 {
        for lz in 0..CHUNK_SIZE_I32 {
            for lx in 0..CHUNK_SIZE_I32 {
                let id = chunk.blocks[local_index(lx as usize, ly as usize, lz as usize)];
                if id == BlockId::Air {
                    continue;
                }

                let prototype = registry.get(id);
                let is_glass = prototype.transparent;
                let is_emissive = prototype.emissive;
                let (verts, indices) = if is_glass {
                    (&mut out.trans_vertices, &mut out.trans_indices)
                } else {
                    (&mut out.opaque_vertices, &mut out.opaque_indices)
                };

                let wx = (base.x + lx) as f32;
                let wy = (base.y + ly) as f32;
                let wz = (base.z + lz) as f32;

                for (fi, face) in FACES.iter().enumerate() {
                    let [nx, ny, nz] = face.normal;
                    let neighbor = get(lx + nx, ly + ny, lz + nz);

                    if is_glass {
                        if registry.connects(id, neighbor)
                            || neighbor == id
                            || registry.is_opaque(neighbor)
                        {
                            continue;
                        }
                    } else if registry.is_opaque(neighbor) {
                        continue;
                    }

                    // Connectable glass: pick the edge-frame variant so adjacent glass panes
                    // render as one continuous pane with a frame only on the outer perimeter.
                    let layer = prototype.connected_start.map_or_else(
                        || prototype.face_layer(fi),
                        |start| {
                            let mask = connected_edge_mask(
                                fi,
                                |x, y, z| registry.connects(id, get(x, y, z)),
                                lx,
                                ly,
                                lz,
                            );
                            start + u32::from(mask)
                        },
                    ) as f32;
                    let packed_face = (fi + if is_emissive { 8 } else { 0 }) as f32;
                    let base_v = verts.len() as u32;
                    let mut ao_levels = [3usize; 4];
                    let [a1, a2] = face.t_axes;

                    for c in 0..4 {
                        let corner = face.corners[c];
                        let ao = if !is_glass && !is_emissive {
                            let s1 = if corner[a1] == 1 { 1 } else { -1 };
                            let s2 = if corner[a2] == 1 { 1 } else { -1 };
                            let mut d1 = [0i32; 3];
                            let mut d2 = [0i32; 3];
                            d1[a1] = s1;
                            d2[a2] = s2;

                            let o1 = usize::from(registry.is_opaque(get(
                                lx + nx + d1[0],
                                ly + ny + d1[1],
                                lz + nz + d1[2],
                            )));
                            let o2 = usize::from(registry.is_opaque(get(
                                lx + nx + d2[0],
                                ly + ny + d2[1],
                                lz + nz + d2[2],
                            )));
                            let oc = if o1 == 1 && o2 == 1 {
                                1
                            } else {
                                usize::from(registry.is_opaque(get(
                                    lx + nx + d1[0] + d2[0],
                                    ly + ny + d1[1] + d2[1],
                                    lz + nz + d1[2] + d2[2],
                                )))
                            };
                            if o1 == 1 && o2 == 1 {
                                0
                            } else {
                                3 - (o1 + o2 + oc)
                            }
                        } else {
                            3
                        };
                        ao_levels[c] = ao;

                        verts.push(VoxelVertex {
                            pos: [
                                wx + corner[0] as f32,
                                wy + corner[1] as f32,
                                wz + corner[2] as f32,
                            ],
                            uv: face.uvs[c],
                            layer,
                            packed_face,
                            ao: AO_CURVE[ao],
                        });
                    }

                    // Flip diagonal to prevent AO interpolation anisotropy
                    if ao_levels[0] + ao_levels[2] < ao_levels[1] + ao_levels[3] {
                        indices.extend_from_slice(&[
                            base_v + 1,
                            base_v + 2,
                            base_v + 3,
                            base_v + 1,
                            base_v + 3,
                            base_v,
                        ]);
                    } else {
                        indices.extend_from_slice(&[
                            base_v,
                            base_v + 1,
                            base_v + 2,
                            base_v,
                            base_v + 2,
                            base_v + 3,
                        ]);
                    }
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::chunk::flat_terrain_block;

    #[test]
    fn sky_and_sealed_stone_chunks_produce_zero_triangles() {
        let registry = BlockRegistry::builtin();
        let sky = CubicChunk::new_flat(IVec3::new(0, 2, 0));
        let sky_mesh = mesh_cubic_chunk(&registry, &sky, |p| flat_terrain_block(p.y), |_| false);
        assert!(sky_mesh.is_empty());

        let deep = CubicChunk::new_flat(IVec3::new(0, -3, 0));
        let deep_mesh = mesh_cubic_chunk(&registry, &deep, |p| flat_terrain_block(p.y), |_| true);
        assert!(deep_mesh.is_empty());
    }

    #[test]
    fn stacked_glass_panes_connect_without_inner_frames() {
        let registry = BlockRegistry::builtin();
        let mut chunk = CubicChunk::new_flat(IVec3::new(0, 2, 0)); // empty sky cube
        chunk.set(8, 7, 8, BlockId::Glass, &registry);
        chunk.set(8, 8, 8, BlockId::Glass, &registry);
        let mesh = mesh_cubic_chunk(&registry, &chunk, |_| BlockId::Air, |_| false);

        // 2 panes x 4 sides + top + bottom = 10 quads; the shared glass face is culled.
        assert_eq!(mesh.trans_indices.len(), 10 * 6);

        // +X faces: lower pane framed on all edges except its top (mask 0b0111), upper pane
        // framed on all edges except its bottom (mask 0b1011): one continuous pane.
        let east_layers: Vec<f32> = mesh
            .trans_vertices
            .iter()
            .filter(|v| v.packed_face as usize == 2)
            .map(|v| v.layer)
            .collect();
        let start = registry.get(BlockId::Glass).connected_start.unwrap();
        assert!(east_layers.contains(&((start + 0b0111) as f32)));
        assert!(east_layers.contains(&((start + 0b1011) as f32)));
        assert!(!east_layers.contains(&((start + 0b1111) as f32)));
    }

    #[test]
    fn flat_surface_chunk_emits_only_top_256_quads() {
        let registry = BlockRegistry::builtin();
        let surface = CubicChunk::new_flat(IVec3::new(0, 0, 0));
        let mesh = mesh_cubic_chunk(
            &registry,
            &surface,
            |p| flat_terrain_block(p.y),
            |c| c.y < 0,
        );
        // Bottom faces culled against cy=-1 dirt; side faces culled against neighbor grass!
        assert_eq!(mesh.opaque_indices.len(), 256 * 6);
        assert_eq!(mesh.opaque_vertices.len(), 256 * 4);
    }
}
