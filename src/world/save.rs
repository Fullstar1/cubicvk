//! World persistence: the host's SAVE / LOAD buttons write every chunk (loaded
//! plus stashed edits) to `world.dat` and read it back. The format is a small
//! versioned binary — magic, chunk count, then per chunk: coordinate, block ids
//! and data bytes — so a future format change can bump the version instead of
//! guessing.

use std::fs;
use std::path::Path;

use glam::IVec3;

use crate::world::block::BlockId;
use crate::world::chunk::{SavedChunk, CHUNK_VOLUME};
use crate::world::CubicWorld;

const MAGIC: &[u8; 4] = b"CVKW";
const VERSION: u32 = 1;

/// Serialises every chunk the world holds (loaded chunks first, then stashed
/// edits for chunks that streamed out) into `bytes`.
pub fn encode_world(world: &CubicWorld) -> Vec<u8> {
    // Loaded chunks win over stashed edits for the same coordinate.
    let mut entries: Vec<(IVec3, SavedChunk)> = world
        .chunks
        .values()
        .map(|chunk| (chunk.coord, chunk.saved()))
        .collect();
    for (coord, saved) in world.stashed_edits() {
        if !entries.iter().any(|(c, _)| *c == coord) {
            entries.push((coord, saved));
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    let count = u32::try_from(entries.len()).expect("chunk count fits in u32");
    out.extend_from_slice(&count.to_le_bytes());
    for (coord, saved) in &entries {
        write_chunk(&mut out, *coord, saved);
    }
    out
}

fn write_chunk(out: &mut Vec<u8>, coord: IVec3, saved: &SavedChunk) {
    out.extend_from_slice(&coord.x.to_le_bytes());
    out.extend_from_slice(&coord.y.to_le_bytes());
    out.extend_from_slice(&coord.z.to_le_bytes());
    for block in saved.blocks.iter() {
        out.extend_from_slice(&block.0.to_le_bytes());
    }
    out.extend_from_slice(&saved.data[..]);
}

/// Decodes `bytes` produced by [`encode_world`] into a fresh chunk set on
/// `world`. Returns the coordinates the world held before the load so the
/// renderer can drop their meshes; they are also marked dirty for a re-mesh.
pub fn decode_into_world(world: &mut CubicWorld, bytes: &[u8]) -> Result<Vec<IVec3>, String> {
    if bytes.len() < 12 || &bytes[0..4] != MAGIC {
        return Err("not a cubicvk world file".to_owned());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
    if version != VERSION {
        return Err(format!("unsupported world file version {version}"));
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")) as usize;
    let mut offset = 12;
    let chunk_bytes = 12 + CHUNK_VOLUME * 2 + CHUNK_VOLUME;
    let expected = 12 + count * chunk_bytes;
    if bytes.len() < expected {
        return Err("truncated world file".to_owned());
    }
    let previous: Vec<IVec3> = world.chunks.keys().copied().collect();
    world.clear_for_load();
    for index in 0..count {
        let base = offset + index * chunk_bytes;
        let coord = IVec3::new(
            i32::from_le_bytes(bytes[base..base + 4].try_into().expect("4 bytes")),
            i32::from_le_bytes(bytes[base + 4..base + 8].try_into().expect("4 bytes")),
            i32::from_le_bytes(bytes[base + 8..base + 12].try_into().expect("4 bytes")),
        );
        let block_start = base + 12;
        let mut blocks = Box::new([BlockId::Air; CHUNK_VOLUME]);
        for (slot, block) in blocks.iter_mut().enumerate() {
            let at = block_start + slot * 2;
            *block = BlockId(u16::from_le_bytes(
                bytes[at..at + 2].try_into().expect("2 bytes"),
            ));
        }
        let data_start = block_start + CHUNK_VOLUME * 2;
        let mut data = Box::new([0u8; CHUNK_VOLUME]);
        data.copy_from_slice(&bytes[data_start..data_start + CHUNK_VOLUME]);
        world.insert_saved(coord, SavedChunk { blocks, data });
    }
    Ok(previous)
}

/// Writes the world to `path` atomically (temp file then rename).
pub fn save_world_to_file(world: &CubicWorld, path: &Path) -> Result<usize, String> {
    let bytes = encode_world(world);
    let chunks = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")) as usize;
    let tmp = path.with_extension("dat.tmp");
    fs::write(&tmp, &bytes).map_err(|err| format!("write failed: {err}"))?;
    fs::rename(&tmp, path).map_err(|err| format!("rename failed: {err}"))?;
    Ok(chunks)
}

/// Replaces the world's chunks with the contents of `path`. Returns the
/// coordinates the world held before the load so the renderer can drop them.
pub fn load_world_from_file(world: &mut CubicWorld, path: &Path) -> Result<Vec<IVec3>, String> {
    let bytes = fs::read(path).map_err(|err| format!("read failed: {err}"))?;
    decode_into_world(world, &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prototype::BlockRegistry;
    use crate::world::chunk::world_to_chunk;
    use std::sync::Arc;

    #[test]
    fn world_file_round_trips_blocks_and_data() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut world = CubicWorld::new(false, registry);
        world.set_block_data(IVec3::new(3, 1, -2), BlockId::Stone, 0b101, false);
        world.set_block_data(IVec3::new(-9, 0, 4), BlockId::Slab, 0b001, false);
        let bytes = encode_world(&world);

        let mut restored = CubicWorld::new(false, Arc::new(BlockRegistry::builtin()));
        let previous = decode_into_world(&mut restored, &bytes).expect("decodes");
        assert!(!previous.is_empty(), "the flat world had chunks to replace");
        assert_eq!(restored.get_block(IVec3::new(3, 1, -2)), BlockId::Stone);
        assert_eq!(restored.get_data(IVec3::new(3, 1, -2)), 0b101);
        assert_eq!(restored.get_block(IVec3::new(-9, 0, 4)), BlockId::Slab);
        assert_eq!(restored.get_data(IVec3::new(-9, 0, 4)), 0b001);
        // Everything the load created is dirty so the renderer rebuilds it.
        assert!(restored
            .dirty
            .contains(&world_to_chunk(IVec3::new(3, 1, -2))));
    }

    #[test]
    fn garbage_file_is_rejected() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut world = CubicWorld::new(false, registry);
        let err = decode_into_world(&mut world, b"nope").expect_err("rejects");
        assert!(err.contains("not a cubicvk world"), "{err}");
        let mut short = Vec::from(&b"CVKW"[..]);
        short.extend_from_slice(&1u32.to_le_bytes());
        short.extend_from_slice(&99u32.to_le_bytes());
        let err = decode_into_world(&mut world, &short).expect_err("rejects");
        assert!(err.contains("truncated"), "{err}");
    }
}
