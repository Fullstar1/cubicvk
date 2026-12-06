//! World persistence: seven numbered slots under `worlds/` (autosaved on
//! leaving the world) hold only the chunks that differ from freshly
//! generated terrain — pristine chunks stream back from the generator, so a
//! world saves its edits instead of gigabytes of untouched voxels. The
//! format is a small versioned binary — magic, chunk count, then per chunk:
//! coordinate, block ids and data bytes — so a future format change can bump
//! the version instead of guessing.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use glam::IVec3;

use crate::world::block::BlockId;
use crate::world::chunk::{SavedChunk, CHUNK_VOLUME};
use crate::world::gen::Terrain;
use crate::world::CubicWorld;

/// Number of save slots on the worlds screen.
pub const WORLD_SLOTS: usize = 7;

/// File backing world slot `slot` (0-based).
pub fn slot_path(slot: usize) -> PathBuf {
    PathBuf::from("worlds").join(format!("slot{}.dat", slot + 1))
}

/// Worlds-screen caption for a slot: "NEW WORLD" or "SAVED <date>".
pub fn slot_label(slot: usize) -> String {
    let modified = fs::metadata(slot_path(slot))
        .and_then(|meta| meta.modified())
        .ok();
    match modified {
        Some(time) => format!("SAVED {}", format_time(time)),
        None => "NEW WORLD".to_owned(),
    }
}

/// `YYYY-MM-DD HH:MM` from a POSIX timestamp without extra crates
/// (Howard Hinnant's civil-from-days).
fn format_time(time: SystemTime) -> String {
    let secs = time
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}",
        year,
        month,
        day,
        rem / 3_600,
        (rem % 3_600) / 60
    )
}

const MAGIC: &[u8; 4] = b"CVKW";
/// v2 adds the terrain header (`kind` byte + `seed` u64) so procedural worlds
/// regenerate with the same hills after a reload. v1 files (flat worlds) still
/// load and decode as [`Terrain::Flat`].
const VERSION: u32 = 2;
const HEADER_LEN_V1: usize = 12;
const HEADER_LEN_V2: usize = 21;

fn header_len(version: u32) -> usize {
    if version >= 2 {
        HEADER_LEN_V2
    } else {
        HEADER_LEN_V1
    }
}

/// Serialises only the chunks that differ from freshly generated terrain
/// (loaded ones first, then stashed edits for chunks that streamed out)
/// into `bytes`. Untouched chunks are omitted on purpose: the generator
/// rebuilds them, which keeps saves small even at a render distance of 64.
pub fn encode_world(world: &CubicWorld) -> Vec<u8> {
    // Loaded chunks win over stashed edits for the same coordinate.
    let mut entries: Vec<(IVec3, SavedChunk)> = world
        .chunks
        .values()
        .filter(|chunk| chunk.modified)
        .map(|chunk| (chunk.coord, chunk.saved()))
        .collect();
    for (coord, saved) in world.stashed_edits() {
        if !entries.iter().any(|(c, _)| *c == coord) {
            entries.push((coord, saved));
        }
    }
    // Coordinate order keeps the file bytes deterministic for a given world.
    entries.sort_by_key(|(coord, _)| (coord.x, coord.y, coord.z));
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.push(world.terrain.kind());
    out.extend_from_slice(&world.terrain.seed_word().to_le_bytes());
    let count = u32::try_from(entries.len()).expect("chunk count fits in u32");
    out.extend_from_slice(&count.to_le_bytes());
    for (coord, saved) in &entries {
        write_chunk(&mut out, *coord, saved);
    }
    out
}

/// Chunk count of a [`encode_world`] file, whichever header version it uses.
fn chunk_count(bytes: &[u8]) -> Result<u32, String> {
    if bytes.len() < 8 || &bytes[0..4] != MAGIC {
        return Err("not a cubicvk world file".to_owned());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
    let at = header_len(version);
    if version > VERSION {
        return Err(format!("unsupported world file version {version}"));
    }
    if bytes.len() < at {
        return Err("truncated world file".to_owned());
    }
    // The count is the last four bytes of the header; chunks follow it.
    Ok(u32::from_le_bytes(
        bytes[at - 4..at].try_into().expect("4 bytes"),
    ))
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
    if version == 0 || version > VERSION {
        return Err(format!("unsupported world file version {version}"));
    }
    // v1 files carry no terrain header: every old save is a flat world.
    let terrain = if version >= 2 {
        if bytes.len() < HEADER_LEN_V2 {
            return Err("truncated world file".to_owned());
        }
        let kind = bytes[8];
        let seed = u64::from_le_bytes(bytes[9..17].try_into().expect("8 bytes"));
        Terrain::from_parts(kind, seed)
    } else {
        Terrain::Flat
    };
    let offset = header_len(version);
    let count_at = offset - 4;
    let count = u32::from_le_bytes(bytes[count_at..offset].try_into().expect("4 bytes")) as usize;
    let chunk_bytes = 12 + CHUNK_VOLUME * 2 + CHUNK_VOLUME;
    let expected = offset + count * chunk_bytes;
    if bytes.len() < expected {
        return Err("truncated world file".to_owned());
    }
    let previous: Vec<IVec3> = world.chunks.keys().copied().collect();
    world.clear_for_load();
    // The generator must match before the first `insert_saved` pristine compare.
    world.terrain = terrain;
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
    let chunks = chunk_count(&bytes)? as usize;
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir).map_err(|err| format!("mkdir failed: {err}"))?;
        }
    }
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
    fn only_modified_chunks_are_written() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut world = CubicWorld::new(false, registry);
        // A pristine world stores nothing: regeneration rebuilds it.
        let pristine = encode_world(&world);
        let count = chunk_count(&pristine).expect("header decodes");
        assert_eq!(count, 0, "untouched chunks are not written");

        // One edit in the middle of a chunk writes exactly that chunk.
        world.set_block_data(IVec3::new(3, 1, -2), BlockId::Stone, 0b101, false);
        let bytes = encode_world(&world);
        let count = chunk_count(&bytes).expect("header decodes") as usize;
        assert_eq!(count, 1, "only the edited chunk is stored");

        // And the edit survives the round trip into a fresh world.
        let mut restored = CubicWorld::new(false, Arc::new(BlockRegistry::builtin()));
        decode_into_world(&mut restored, &bytes).expect("decodes");
        assert_eq!(restored.get_block(IVec3::new(3, 1, -2)), BlockId::Stone);
        assert_eq!(restored.get_data(IVec3::new(3, 1, -2)), 0b101);
    }

    #[test]
    fn pristine_chunks_from_old_full_dumps_stop_being_saved() {
        use crate::world::chunk::CubicChunk;

        // Old saves stored every chunk; re-loading one must not pin the
        // untouched chunks as "modified" forever.
        let registry = Arc::new(BlockRegistry::builtin());
        let mut world = CubicWorld::new(false, registry);
        let coord = IVec3::new(50, 0, 50);
        let generated = CubicChunk::generated(coord, world.terrain);
        world.insert_saved(
            coord,
            SavedChunk {
                blocks: generated.blocks.clone(),
                data: generated.data.clone(),
            },
        );
        let bytes = encode_world(&world);
        let count = chunk_count(&bytes).expect("header decodes");
        assert_eq!(count, 0, "a chunk identical to the generator is not stored");
    }

    #[test]
    fn version_one_flat_saves_still_load() {
        // Hand-build the old v1 header: magic, version, count = 0 chunks.
        let mut v1 = Vec::from(&b"CVKW"[..]);
        v1.extend_from_slice(&1u32.to_le_bytes());
        v1.extend_from_slice(&0u32.to_le_bytes());
        let registry = Arc::new(BlockRegistry::builtin());
        let mut world = CubicWorld::new(false, registry);
        decode_into_world(&mut world, &v1).expect("v1 decodes");
        assert_eq!(world.terrain, Terrain::Flat, "old saves are flat worlds");
        assert_eq!(world.get_block(IVec3::new(0, 0, 0)), BlockId::Grass);
    }

    #[test]
    fn terrain_survives_the_round_trip() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut world = CubicWorld::new(false, registry);
        world.terrain = Terrain::Hills {
            seed: 0x1234_5678_9ABC_DEF0,
        };
        // y = 40 is above every generated hill, so this cell is always air
        // and the edit always counts as a modification.
        world.set_block_data(IVec3::new(3, 40, 3), BlockId::Stone, 0, false);
        let bytes = encode_world(&world);

        let mut restored = CubicWorld::new(false, Arc::new(BlockRegistry::builtin()));
        decode_into_world(&mut restored, &bytes).expect("decodes");
        assert_eq!(restored.terrain, world.terrain, "seed and kind persist");
        assert_eq!(restored.get_block(IVec3::new(3, 40, 3)), BlockId::Stone);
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
