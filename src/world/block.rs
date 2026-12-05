//! Basic block definitions and texture-array layer mappings.

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BlockId {
    Air = 0,
    Grass = 1,
    Dirt = 2,
    Stone = 3,
    Cobble = 4,
    Log = 5,
    Planks = 6,
    Brick = 7,
    Glass = 8,
    Lamp = 9,
}

pub const HOTBAR_BLOCKS: [BlockId; 9] = [
    BlockId::Grass,
    BlockId::Dirt,
    BlockId::Stone,
    BlockId::Cobble,
    BlockId::Log,
    BlockId::Planks,
    BlockId::Brick,
    BlockId::Glass,
    BlockId::Lamp,
];

/// First of 16 connectable-glass edge-frame variants (bit0=left, bit1=right,
/// bit2=bottom, bit3=top). Plain framed glass at layer 9 stays the icon/hotbar default.
pub const GLASS_VARIANT_BASE: u32 = 19;
pub const GLASS_VARIANT_COUNT: u32 = 16;
pub const TEX_LAYER_COUNT: u32 = 19 + GLASS_VARIANT_COUNT;

/// Returns the layer index for glass given the 4-edge frame mask (0x0 = fully
/// connected pane, 0xF = fully framed).
#[inline]
pub const fn glass_variant_layer(edge_mask: u8) -> u32 {
    GLASS_VARIANT_BASE + (edge_mask & 0x0f) as u32
}

/** Texture-edge direction table for the 16x16 glass variant tile. For each face
 * (0:+Y, 1:-Y, 2:+X, 3:-X, 4:+Z, 5:-Z), `left/right/bottom/top` are the WORLD
 * directions of that texture edge, used to sample the in-plane glass neighbor. */
pub const GLASS_EDGE_DIRS: [[(i32, i32, i32); 4]; 6] = [
    // left, right, bottom, top
    [(-1, 0, 0), (1, 0, 0), (0, 0, 1), (0, 0, -1)], // 0: +Y
    [(-1, 0, 0), (1, 0, 0), (0, 0, 1), (0, 0, -1)], // 1: -Y
    [(0, 0, 1), (0, 0, -1), (0, -1, 0), (0, 1, 0)], // 2: +X
    [(0, 0, -1), (0, 0, 1), (0, -1, 0), (0, 1, 0)], // 3: -X
    [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0)], // 4: +Z
    [(1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 1, 0)], // 5: -Z
];

/// Computes the edge-frame mask for a glass face: bit0=left frame, bit1=right
/// frame, bit2=bottom frame, bit3=top frame. An edge is framed UNLESS the
/// in-plane voxel across it is also glass (large glass walls become one pane
/// with a frame only on the outer perimeter).
pub fn glass_edge_mask(
    face: usize,
    get_block: impl Fn(i32, i32, i32) -> BlockId,
    lx: i32,
    ly: i32,
    lz: i32,
) -> u8 {
    let dirs = GLASS_EDGE_DIRS[face];
    let glass = |dx: i32, dy: i32, dz: i32| get_block(lx + dx, ly + dy, lz + dz) == BlockId::Glass;
    let mut mask = 0u8;
    if !glass(dirs[0].0, dirs[0].1, dirs[0].2) {
        mask |= 0x1;
    }
    if !glass(dirs[1].0, dirs[1].1, dirs[1].2) {
        mask |= 0x2;
    }
    if !glass(dirs[2].0, dirs[2].1, dirs[2].2) {
        mask |= 0x4;
    }
    if !glass(dirs[3].0, dirs[3].1, dirs[3].2) {
        mask |= 0x8;
    }
    mask
}

impl BlockId {
    #[inline]
    pub const fn is_solid(self) -> bool {
        !matches!(self, Self::Air)
    }

    #[inline]
    pub const fn is_opaque(self) -> bool {
        !matches!(self, Self::Air | Self::Glass)
    }

    #[inline]
    pub const fn is_transparent(self) -> bool {
        matches!(self, Self::Glass)
    }

    #[inline]
    pub const fn is_emissive(self) -> bool {
        matches!(self, Self::Lamp)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Air => "Air",
            Self::Grass => "Grass Block",
            Self::Dirt => "Dirt",
            Self::Stone => "Stone",
            Self::Cobble => "Cobblestone",
            Self::Log => "Oak Log",
            Self::Planks => "Oak Planks",
            Self::Brick => "Terracotta Brick",
            Self::Glass => "Framed Glass",
            Self::Lamp => "Amber Lamp",
        }
    }

    /// Face index order: 0:+Y, 1:-Y, 2:+X, 3:-X, 4:+Z, 5:-Z.
    #[inline]
    pub const fn face_layer(self, face: usize) -> u32 {
        match self {
            Self::Air => 0,
            Self::Grass => match face {
                0 => 0, // grass top
                1 => 2, // dirt bottom
                _ => 1, // grass side
            },
            Self::Dirt => 2,
            Self::Stone => 3,
            Self::Cobble => 4,
            Self::Log => match face {
                0 | 1 => 6, // growth rings
                _ => 5,     // bark
            },
            Self::Planks => 7,
            Self::Brick => 8,
            Self::Glass => 9,
            Self::Lamp => 10,
        }
    }
}
