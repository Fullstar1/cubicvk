//! Compact runtime block IDs. The names and behavior live in the prototype registry;
//! a chunk stores only 16-bit indices, never strings or mod-owned pointers.

#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlockId(pub u16);

#[allow(non_upper_case_globals)]
impl BlockId {
    // Reserve the original IDs for compatibility with the initial built-in terrain.
    pub const Air: Self = Self(0);
    pub const Grass: Self = Self(1);
    pub const Dirt: Self = Self(2);
    pub const Stone: Self = Self(3);
    pub const Cobble: Self = Self(4);
    pub const Log: Self = Self(5);
    pub const Planks: Self = Self(6);
    pub const Brick: Self = Self(7);
    pub const Glass: Self = Self(8);
    pub const Lamp: Self = Self(9);
    pub const Slab: Self = Self(10);
    pub const Stairs: Self = Self(11);
    pub const Door: Self = Self(12);
    pub const VerticalSlab: Self = Self(13);
}

/// The original hotbar remains the first page; registry hotbar pages include mods.
pub const BUILTIN_HOTBAR: [BlockId; 13] = [
    BlockId::Grass,
    BlockId::Dirt,
    BlockId::Stone,
    BlockId::Cobble,
    BlockId::Log,
    BlockId::Planks,
    BlockId::Brick,
    BlockId::Glass,
    BlockId::Lamp,
    BlockId::Slab,
    BlockId::VerticalSlab,
    BlockId::Stairs,
    BlockId::Door,
];

pub const GLASS_VARIANT_BASE: u32 = 19;
pub const GLASS_VARIANT_COUNT: u32 = 16;
pub const BUILTIN_TEX_LAYER_COUNT: u32 = GLASS_VARIANT_BASE + GLASS_VARIANT_COUNT;

/// Texture edge direction (left, right, bottom, top) for each face.
/// Face order: +Y, -Y, +X, -X, +Z, -Z.
pub const GLASS_EDGE_DIRS: [[(i32, i32, i32); 4]; 6] = [
    [(-1, 0, 0), (1, 0, 0), (0, 0, 1), (0, 0, -1)],
    [(-1, 0, 0), (1, 0, 0), (0, 0, 1), (0, 0, -1)],
    [(0, 0, 1), (0, 0, -1), (0, -1, 0), (0, 1, 0)],
    [(0, 0, -1), (0, 0, 1), (0, -1, 0), (0, 1, 0)],
    [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0)],
    [(1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 1, 0)],
];

/// Frame mask for one connected face. `connects` checks the four adjacent
/// in-plane voxels and works for both built-in glass and modded glass groups.
pub fn connected_edge_mask(
    face: usize,
    connects: impl Fn(i32, i32, i32) -> bool,
    lx: i32,
    ly: i32,
    lz: i32,
) -> u8 {
    let mut mask = 0;
    for (bit, &(dx, dy, dz)) in GLASS_EDGE_DIRS[face].iter().enumerate() {
        if !connects(lx + dx, ly + dy, lz + dz) {
            mask |= 1 << bit;
        }
    }
    mask
}
