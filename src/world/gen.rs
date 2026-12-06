//! Procedural terrain: which block sits at any world coordinate.
//!
//! Two terrains share one column rule (grass top, three dirt, stone below):
//! [`Terrain::Flat`] is the legacy flat world every old save holds, and
//! [`Terrain::Hills`] is a seeded SplitMix64 value-noise heightmap — the seed
//! lives in the save file and in the LAN `Welcome` frame, so every peer
//! regenerates the identical hills from pristine chunks.

use std::hash::{BuildHasher, Hasher, RandomState};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::world::block::BlockId;

/// The world's terrain generator, persisted in save files and sent to LAN peers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Terrain {
    /// Deterministic flat layers (legacy saves, showcase worlds).
    Flat,
    /// Rolling hills from a SplitMix64 value-noise heightmap.
    Hills { seed: u64 },
}

impl Terrain {
    /// A fresh random seed for a brand-new world.
    pub fn random() -> Self {
        let mut hasher = RandomState::new().build_hasher();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        hasher.write_u64(nanos);
        Self::Hills {
            seed: hasher.finish(),
        }
    }

    /// Save-file / wire discriminator: `0` flat, `1` hills.
    pub fn kind(self) -> u8 {
        match self {
            Self::Flat => 0,
            Self::Hills { .. } => 1,
        }
    }

    /// Rebuild from [`Self::kind`] plus the seed slot of the wire/save header.
    pub fn from_parts(kind: u8, seed: u64) -> Self {
        match kind {
            0 => Self::Flat,
            _ => Self::Hills { seed },
        }
    }

    /// The seed slot written for this terrain (`0` for flat worlds).
    pub fn seed_word(self) -> u64 {
        match self {
            Self::Flat => 0,
            Self::Hills { seed } => seed,
        }
    }
}

/// Topmost solid cell of the generated column at `(x, z)` (grass sits here).
pub fn surface_top(terrain: Terrain, x: i32, z: i32) -> i32 {
    match terrain {
        Terrain::Flat => 0,
        Terrain::Hills { seed } => height(x, z, seed),
    }
}

/// The generated block at `(wx, wy, wz)`: air above the surface, grass on top,
/// three dirt cells under it, stone below — the same column rule as
/// [`crate::world::chunk::flat_terrain_block`] with `surface_top` as the top.
pub fn terrain_block(terrain: Terrain, wx: i32, wy: i32, wz: i32) -> BlockId {
    let top = surface_top(terrain, wx, wz);
    if wy > top {
        BlockId::Air
    } else if wy == top {
        BlockId::Grass
    } else if wy >= top - 3 {
        BlockId::Dirt
    } else {
        BlockId::Stone
    }
}

/// Rolling-hill height: two bilinear value-noise octaves (coarse hills over
/// fine bumps), mapped into `[-6, 16]`. Deterministic for `(x, z, seed)`.
fn height(x: i32, z: i32, seed: u64) -> i32 {
    let coarse = value_noise(x, z, seed, 32);
    let fine = value_noise(x, z, seed ^ 0xA076_1D64_78BD_642F, 9);
    let v = coarse + fine * 0.375;
    ((v * 16.0).round() as i32 - 6).clamp(-6, 16)
}

/// Bilinear value noise on a `cell`-sized lattice with smoothstep easing.
fn value_noise(x: i32, z: i32, seed: u64, cell: i32) -> f32 {
    let fx = x as f32 / cell as f32;
    let fz = z as f32 / cell as f32;
    let x0 = fx.floor() as i32;
    let z0 = fz.floor() as i32;
    let tx = smooth(fx - x0 as f32);
    let tz = smooth(fz - z0 as f32);
    let v00 = lattice(seed, x0, z0);
    let v10 = lattice(seed, x0 + 1, z0);
    let v01 = lattice(seed, x0, z0 + 1);
    let v11 = lattice(seed, x0 + 1, z0 + 1);
    let top = v00 + (v10 - v00) * tx;
    let bottom = v01 + (v11 - v01) * tx;
    top + (bottom - top) * tz
}

fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Deterministic lattice sample in `[0, 1)` from SplitMix64 of the coordinate pair.
fn lattice(seed: u64, cx: i32, cz: i32) -> f32 {
    let mut state = seed
        ^ (cx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (cz as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    // One SplitMix64 step (the same generator src/rng.rs documents for seeds).
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut mixed = state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^= mixed >> 31;
    (mixed >> 40) as f32 / (1u64 << 24) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_terrain_matches_the_legacy_column_rule() {
        for wy in -8..=3 {
            assert_eq!(
                terrain_block(Terrain::Flat, 7, wy, -3),
                crate::world::chunk::flat_terrain_block(wy),
                "y={wy}"
            );
        }
    }

    #[test]
    fn hills_are_deterministic_per_seed_and_vary_by_column() {
        let a = Terrain::Hills { seed: 42 };
        let b = Terrain::Hills { seed: 42 };
        let c = Terrain::Hills { seed: 43 };
        for (x, z) in [(0, 0), (17, -9), (100, 100), (-40, 5)] {
            assert_eq!(surface_top(a, x, z), surface_top(b, x, z));
        }
        // The column rule holds everywhere: grass on top, dirt, then stone.
        let (x, z) = (13, -7);
        let top = surface_top(a, x, z);
        assert_eq!(terrain_block(a, x, top, z), BlockId::Grass);
        assert_eq!(terrain_block(a, x, top - 1, z), BlockId::Dirt);
        assert_eq!(terrain_block(a, x, top - 3, z), BlockId::Dirt);
        assert_eq!(terrain_block(a, x, top - 4, z), BlockId::Stone);
        assert_eq!(terrain_block(a, x, top + 1, z), BlockId::Air);
        // A different seed reshapes the landscape somewhere nearby.
        let differs = (0..64).any(|i| surface_top(a, i, 0) != surface_top(c, i, 0));
        assert!(differs, "seed 43 should not mirror seed 42");
    }

    #[test]
    fn hills_stay_within_the_documented_height_range() {
        let t = Terrain::Hills { seed: 0xDEAD_BEEF };
        for x in -200..200 {
            let h = surface_top(t, x, 77);
            assert!((-6..=16).contains(&h), "height {h} out of range");
        }
    }
}
