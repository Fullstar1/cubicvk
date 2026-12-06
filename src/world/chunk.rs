//! True 16x16x16 cubic chunks indexed by 3D integer coordinates `IVec3(cx, cy, cz)`.
//! Avoids Minecraft's pillar-chunk limits (`16x384x16`):
//! - 24x smaller single-edit remesh footprint (4,096 voxels vs 98,304)
//! - Virtually unbounded vertical build/dig depth (`i32` chunk Y)
//! - Zero GPU allocation for empty sky cubes or fully enclosed stone cubes

use glam::IVec3;

use crate::prototype::BlockRegistry;
use crate::world::block::BlockId;
use crate::world::gen::{surface_top, terrain_block, Terrain};

pub const CHUNK_SIZE: usize = 16;
pub const CHUNK_SIZE_I32: i32 = 16;
pub const CHUNK_VOLUME: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE; // 4,096

#[inline]
pub const fn world_to_chunk_coord(w: i32) -> i32 {
    w.div_euclid(CHUNK_SIZE_I32)
}

#[inline]
pub const fn world_to_local_coord(w: i32) -> usize {
    w.rem_euclid(CHUNK_SIZE_I32) as usize
}

#[inline]
pub const fn world_to_chunk(pos: IVec3) -> IVec3 {
    IVec3::new(
        world_to_chunk_coord(pos.x),
        world_to_chunk_coord(pos.y),
        world_to_chunk_coord(pos.z),
    )
}

#[inline]
pub const fn local_index(lx: usize, ly: usize, lz: usize) -> usize {
    (ly << 8) | (lz << 4) | lx
}

/// Deterministic flat terrain layers:
/// - `y > 0`: Air
/// - `y == 0`: Grass
/// - `-3 <= y <= -1`: Dirt
/// - `y <= -4`: Stone (unbounded downward)
#[inline]
pub const fn flat_terrain_block(wy: i32) -> BlockId {
    if wy > 0 {
        BlockId::Air
    } else if wy == 0 {
        BlockId::Grass
    } else if wy >= -3 {
        BlockId::Dirt
    } else {
        BlockId::Stone
    }
}

pub struct CubicChunk {
    pub coord: IVec3,
    pub blocks: Box<[BlockId; CHUNK_VOLUME]>,
    /// Per-cell `data` byte: slab/stair half selection, facing, log axis. Meaning is
    /// defined by the cell prototype's shape.
    pub data: Box<[u8; CHUNK_VOLUME]>,
    /// Non-air voxels, independent of collision. Decorative non-solid blocks still mesh.
    pub occupied_count: u16,
    pub opaque_count: u16,
    pub dirty: bool,
    pub modified: bool,
    /// Visual highlight countdown (seconds) when displaying cubic chunk borders.
    pub remesh_flash: f32,
}

/// A chunk stashed while unloaded: block ids plus the per-cell `data` bytes.
#[derive(Clone)]
pub struct SavedChunk {
    pub blocks: Box<[BlockId; CHUNK_VOLUME]>,
    pub data: Box<[u8; CHUNK_VOLUME]>,
}

impl CubicChunk {
    pub fn new_flat(coord: IVec3) -> Self {
        let mut blocks = Box::new([BlockId::Air; CHUNK_VOLUME]);
        let base_y = coord.y * CHUNK_SIZE_I32;
        let mut occupied_count: u16 = 0;
        let mut opaque_count: u16 = 0;

        if base_y > 0 {
            // Pure sky cube: zero writes needed
        } else if base_y + CHUNK_SIZE_I32 - 1 <= -4 {
            // Pure deep underground stone cube
            blocks.fill(BlockId::Stone);
            occupied_count = CHUNK_VOLUME as u16;
            opaque_count = CHUNK_VOLUME as u16;
        } else {
            for ly in 0..CHUNK_SIZE {
                let id = flat_terrain_block(base_y + ly as i32);
                if id == BlockId::Air {
                    continue;
                }
                let start = ly << 8;
                blocks[start..start + 256].fill(id);
                occupied_count += 256;
                // All three built-in terrain layers are opaque.
                opaque_count += 256;
            }
        }

        Self {
            coord,
            blocks,
            data: Box::new([0u8; CHUNK_VOLUME]),
            occupied_count,
            opaque_count,
            dirty: true,
            modified: false,
            remesh_flash: 0.0,
        }
    }

    /// The pristine generated contents of `coord` for `terrain` — what a save
    /// file omits and what `insert_saved` compares against to detect edits.
    pub fn generated(coord: IVec3, terrain: Terrain) -> Self {
        if terrain == Terrain::Flat {
            return Self::new_flat(coord);
        }
        let base_x = coord.x * CHUNK_SIZE_I32;
        let base_y = coord.y * CHUNK_SIZE_I32;
        let base_z = coord.z * CHUNK_SIZE_I32;
        let mut blocks = Box::new([BlockId::Air; CHUNK_VOLUME]);
        let mut occupied_count: u16 = 0;
        let mut opaque_count: u16 = 0;

        // Sky above every column, solid stone below every column: skip the cell loop.
        let mut min_top = i32::MAX;
        let mut max_top = i32::MIN;
        for dz in 0..CHUNK_SIZE_I32 {
            for dx in 0..CHUNK_SIZE_I32 {
                let top = surface_top(terrain, base_x + dx, base_z + dz);
                min_top = min_top.min(top);
                max_top = max_top.max(top);
            }
        }
        if base_y > max_top {
            // Pure sky cube.
        } else if base_y + CHUNK_SIZE_I32 - 1 <= min_top - 4 {
            blocks.fill(BlockId::Stone);
            occupied_count = CHUNK_VOLUME as u16;
            opaque_count = CHUNK_VOLUME as u16;
        } else {
            for lz in 0..CHUNK_SIZE {
                for lx in 0..CHUNK_SIZE {
                    let wx = base_x + lx as i32;
                    let wz = base_z + lz as i32;
                    for ly in 0..CHUNK_SIZE {
                        let id = terrain_block(terrain, wx, base_y + ly as i32, wz);
                        if id == BlockId::Air {
                            continue;
                        }
                        blocks[local_index(lx, ly, lz)] = id;
                        occupied_count += 1;
                        // Generated terrain is only grass/dirt/stone: all opaque.
                        opaque_count += 1;
                    }
                }
            }
        }

        Self {
            coord,
            blocks,
            data: Box::new([0u8; CHUNK_VOLUME]),
            occupied_count,
            opaque_count,
            dirty: true,
            modified: false,
            remesh_flash: 0.0,
        }
    }

    pub fn from_saved(coord: IVec3, saved: SavedChunk, registry: &BlockRegistry) -> Self {
        let mut occupied_count = 0u16;
        let mut opaque_count = 0u16;
        for &b in saved.blocks.iter() {
            if b != BlockId::Air {
                occupied_count += 1;
            }
            if registry.is_opaque(b) {
                opaque_count += 1;
            }
        }
        Self {
            coord,
            blocks: saved.blocks,
            data: saved.data,
            occupied_count,
            opaque_count,
            dirty: true,
            modified: true,
            remesh_flash: 0.0,
        }
    }

    /// The chunk's contents as a `SavedChunk` for stashing across an unload.
    pub fn saved(&self) -> SavedChunk {
        SavedChunk {
            blocks: Box::new(*self.blocks),
            data: Box::new(*self.data),
        }
    }

    #[inline]
    pub fn get(&self, lx: usize, ly: usize, lz: usize) -> BlockId {
        self.blocks[local_index(lx, ly, lz)]
    }

    #[inline]
    pub fn get_data(&self, lx: usize, ly: usize, lz: usize) -> u8 {
        self.data[local_index(lx, ly, lz)]
    }

    /// Write a cell: block id and its `data` byte. Returns whether anything changed.
    /// Counts only track the id; a data-only rewrite still marks the chunk dirty.
    pub fn set(
        &mut self,
        lx: usize,
        ly: usize,
        lz: usize,
        id: BlockId,
        data: u8,
        registry: &BlockRegistry,
    ) -> bool {
        let idx = local_index(lx, ly, lz);
        let prev = self.blocks[idx];
        let prev_data = self.data[idx];
        if prev == id && prev_data == data {
            return false;
        }
        if prev != id {
            if prev != BlockId::Air {
                self.occupied_count -= 1;
            }
            if registry.is_opaque(prev) {
                self.opaque_count -= 1;
            }
            if id != BlockId::Air {
                self.occupied_count += 1;
            }
            if registry.is_opaque(id) {
                self.opaque_count += 1;
            }
            self.blocks[idx] = id;
        }
        self.data[idx] = data;
        self.dirty = true;
        self.modified = true;
        true
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.occupied_count == 0
    }

    #[inline]
    pub const fn is_fully_opaque(&self) -> bool {
        self.opaque_count as usize == CHUNK_VOLUME
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_world_coords_map_cleanly_to_cubic_chunks() {
        assert_eq!(world_to_chunk_coord(0), 0);
        assert_eq!(world_to_chunk_coord(15), 0);
        assert_eq!(world_to_chunk_coord(16), 1);
        assert_eq!(world_to_chunk_coord(-1), -1);
        assert_eq!(world_to_chunk_coord(-16), -1);
        assert_eq!(world_to_chunk_coord(-17), -2);

        assert_eq!(world_to_local_coord(-1), 15);
        assert_eq!(world_to_local_coord(-16), 0);
        assert_eq!(world_to_local_coord(16), 0);
    }

    #[test]
    fn flat_terrain_strata_and_uniform_counts() {
        let sky = CubicChunk::new_flat(IVec3::new(0, 1, 0));
        assert!(sky.is_empty());

        let surface = CubicChunk::new_flat(IVec3::new(0, 0, 0));
        assert_eq!(surface.occupied_count, 256); // Only y = 0 grass layer
        assert_eq!(surface.get(4, 0, 9), BlockId::Grass);
        assert_eq!(surface.get(4, 1, 9), BlockId::Air);

        let below = CubicChunk::new_flat(IVec3::new(0, -1, 0));
        assert!(below.is_fully_opaque());
        assert_eq!(below.get(0, 15, 0), BlockId::Dirt); // wy = -1
        assert_eq!(below.get(0, 13, 0), BlockId::Dirt); // wy = -3
        assert_eq!(below.get(0, 12, 0), BlockId::Stone); // wy = -4

        let deep = CubicChunk::new_flat(IVec3::new(0, -20, 0));
        assert!(deep.is_fully_opaque());
        assert_eq!(deep.get(8, 8, 8), BlockId::Stone);
    }
}
