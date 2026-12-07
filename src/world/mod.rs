pub mod block;
pub mod chunk;
pub mod gen;
pub mod mesher;
pub mod raycast;
pub mod save;
pub mod shape;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use glam::{IVec3, Vec3};

use crate::prototype::BlockRegistry;
use crate::world::block::BlockId;
use crate::world::chunk::{
    world_to_chunk, world_to_local_coord, CubicChunk, SavedChunk, CHUNK_SIZE, CHUNK_SIZE_I32,
    CHUNK_VOLUME,
};
use crate::world::gen::{surface_top, terrain_block, Terrain};

pub const HORIZ_RADIUS: i32 = 5;
pub const VERT_RADIUS: i32 = 3;

pub struct CubicWorld {
    pub registry: Arc<BlockRegistry>,
    pub chunks: HashMap<IVec3, CubicChunk>,
    pub dirty: HashSet<IVec3>,
    /// Horizontal chunk render distance (the graphics-settings slider, 2-64).
    /// Chunks outside this radius are neither streamed nor drawn, including
    /// chunks other players' LAN edits created far away.
    pub horiz_radius: i32,
    /// Which generator rebuilds pristine chunks: flat (legacy/showcase) or
    /// seeded hills. Persisted in the save file and synced through LAN Welcome.
    pub terrain: Terrain,
    saved_edits: HashMap<IVec3, SavedChunk>,
    last_center: Option<IVec3>,
}

impl CubicWorld {
    pub fn new(with_showcase: bool, registry: Arc<BlockRegistry>) -> Self {
        let mut world = Self {
            registry,
            chunks: HashMap::new(),
            dirty: HashSet::new(),
            horiz_radius: HORIZ_RADIUS,
            terrain: if with_showcase {
                Terrain::Flat
            } else {
                Terrain::random()
            },
            saved_edits: HashMap::new(),
            last_center: None,
        };
        world.stream_around(Vec3::new(0.0, 2.0, 0.0));
        if with_showcase && world.registry.has_base_mod() {
            world.stamp_showcase();
        }
        world
    }

    pub fn reset(&mut self, with_showcase: bool) -> Vec<IVec3> {
        self.terrain = if with_showcase {
            Terrain::Flat
        } else {
            Terrain::random()
        };
        self.reset_with_terrain(with_showcase, self.terrain)
    }

    /// Reset to an exact generator (the LAN client mirrors the host's seed from
    /// `WorldReset`; `showcase` still stamps the showcase layout on top).
    pub fn reset_with_terrain(&mut self, with_showcase: bool, terrain: Terrain) -> Vec<IVec3> {
        let removed: Vec<IVec3> = self.chunks.keys().copied().collect();
        self.chunks.clear();
        self.dirty.clear();
        self.saved_edits.clear();
        self.last_center = None;
        self.terrain = terrain;
        self.stream_around(Vec3::new(0.0, 2.0, 0.0));
        if with_showcase && self.registry.has_base_mod() {
            self.stamp_showcase();
        }
        removed
    }

    /// Adopt a generator received from the LAN host before its chunk sync
    /// arrives. Idempotent: repeated `Welcome` frames carry the same terrain.
    pub fn set_terrain(&mut self, terrain: Terrain) {
        if self.terrain != terrain {
            self.terrain = terrain;
            // Regenerate anything already streamed with the new generator.
            for chunk in self.chunks.values_mut() {
                if !chunk.modified {
                    *chunk = CubicChunk::generated(chunk.coord, terrain);
                }
            }
            let stale: Vec<IVec3> = self
                .chunks
                .iter()
                .filter(|(_, c)| !c.modified)
                .map(|(&coord, _)| coord)
                .collect();
            for coord in stale {
                self.dirty.insert(coord);
            }
        }
    }

    /// Generated top surface (`y` of the grass cell) at a world column, from
    /// this world's terrain — the spawn-height helper.
    pub fn surface_top(&self, x: i32, z: i32) -> i32 {
        surface_top(self.terrain, x, z)
    }

    pub fn get_or_create(&mut self, coord: IVec3) -> &mut CubicChunk {
        if !self.chunks.contains_key(&coord) {
            let chunk = if let Some(saved) = self.saved_edits.remove(&coord) {
                CubicChunk::from_saved(coord, saved, &self.registry)
            } else {
                CubicChunk::generated(coord, self.terrain)
            };
            self.chunks.insert(coord, chunk);
            self.dirty.insert(coord);
        }
        self.chunks.get_mut(&coord).expect("chunk inserted above")
    }

    /// Applies a chunk snapshot received from the LAN host: the chunk becomes a modified
    /// chunk holding exactly these blocks and is queued for remeshing.
    pub fn apply_chunk_snapshot(
        &mut self,
        coord: IVec3,
        blocks: Box<[BlockId; CHUNK_VOLUME]>,
        data: Box<[u8; CHUNK_VOLUME]>,
    ) {
        let chunk = CubicChunk::from_saved(coord, SavedChunk { blocks, data }, &self.registry);
        self.chunks.insert(coord, chunk);
        self.dirty.insert(coord);
    }

    /// Every chunk that differs from freshly generated terrain, loaded or saved for later:
    /// exactly what a joining client needs to match this world.
    pub fn modified_chunk_snapshots(&self) -> Vec<(IVec3, Vec<BlockId>, Vec<u8>)> {
        let mut out: Vec<(IVec3, Vec<BlockId>, Vec<u8>)> = self
            .chunks
            .values()
            .filter(|chunk| chunk.modified)
            .map(|chunk| (chunk.coord, chunk.blocks.to_vec(), chunk.data.to_vec()))
            .collect();
        out.extend(
            self.saved_edits
                .iter()
                .map(|(coord, saved)| (*coord, saved.blocks.to_vec(), saved.data.to_vec())),
        );
        out
    }

    pub fn get_block(&self, pos: IVec3) -> BlockId {
        if !self.registry.has_base_mod() {
            return BlockId::Air;
        }
        let ccoord = world_to_chunk(pos);
        match self.chunks.get(&ccoord) {
            Some(c) => c.get(
                world_to_local_coord(pos.x),
                world_to_local_coord(pos.y),
                world_to_local_coord(pos.z),
            ),
            None => terrain_block(self.terrain, pos.x, pos.y, pos.z),
        }
    }

    /// Whether the chunk holding `pos` is loaded. Unloaded cells never hold
    /// placed geometry — `get_block` falls back to flat terrain for them.
    pub fn is_loaded(&self, pos: IVec3) -> bool {
        self.chunks.contains_key(&world_to_chunk(pos))
    }

    /// The `data` byte of the cell at `pos` (0 for unloaded terrain).
    pub fn get_data(&self, pos: IVec3) -> u8 {
        let ccoord = world_to_chunk(pos);
        match self.chunks.get(&ccoord) {
            Some(c) => c.get_data(
                world_to_local_coord(pos.x),
                world_to_local_coord(pos.y),
                world_to_local_coord(pos.z),
            ),
            None => 0,
        }
    }

    pub fn is_chunk_fully_opaque(&self, ccoord: IVec3) -> bool {
        match self.chunks.get(&ccoord) {
            Some(c) => c.is_fully_opaque(),
            None => {
                // Unloaded: every cell of the cube must sit below the generated
                // stone line (top - 4) of all 256 columns it covers.
                let base_x = ccoord.x * CHUNK_SIZE_I32;
                let base_y = ccoord.y * CHUNK_SIZE_I32;
                let base_z = ccoord.z * CHUNK_SIZE_I32;
                let mut min_top = i32::MAX;
                for dz in 0..CHUNK_SIZE_I32 {
                    for dx in 0..CHUNK_SIZE_I32 {
                        min_top = min_top.min(surface_top(self.terrain, base_x + dx, base_z + dz));
                    }
                }
                base_y + (CHUNK_SIZE_I32 - 1) <= min_top - 4
            }
        }
    }

    /// Sets a block at any 3D coordinate `(x, y, z)` with unbounded vertical `cy`,
    /// resetting its `data` byte to 0.
    pub fn set_block(&mut self, pos: IVec3, id: BlockId, flash: bool) -> Vec<IVec3> {
        self.set_block_data(pos, id, 0, flash)
    }

    /// Sets a block plus its per-cell `data` byte (slab/stair state, facing, log axis).
    ///
    /// Returns the chunks whose meshes became dirty, primary chunk first (empty when the
    /// block already was `id` and `data`). Neighbouring cubes are only touched when the
    /// edit lies on a chunk border (local coordinate `0` or `15`), keeping face culling
    /// & AO seamless.
    pub fn set_block_data(&mut self, pos: IVec3, id: BlockId, data: u8, flash: bool) -> Vec<IVec3> {
        let ccoord = world_to_chunk(pos);
        let lx = world_to_local_coord(pos.x);
        let ly = world_to_local_coord(pos.y);
        let lz = world_to_local_coord(pos.z);

        let old_id = self.get_block(pos);
        let registry = Arc::clone(&self.registry);
        if !self
            .get_or_create(ccoord)
            .set(lx, ly, lz, id, data, &registry)
        {
            return Vec::new();
        }

        let mut touched = Vec::with_capacity(8);
        self.mark_dirty(ccoord, flash, &mut touched);

        // Light reaches further than faces do. The sky column of the edited
        // cell falls through every chunk above and below it, and sideways
        // bleed travels up to 15 blocks (-1 per level) - a whole chunk away.
        // Every loaded chunk in the 3x3 column neighbourhood, at any height,
        // must re-mesh or it keeps a stale baked light (a room that stayed
        // lit until you touched a block over there).
        if old_id != id {
            let columns: Vec<IVec3> = self
                .chunks
                .keys()
                .filter(|c| (c.x - ccoord.x).abs() <= 1 && (c.z - ccoord.z).abs() <= 1)
                .copied()
                .collect();
            for coord in columns {
                self.mark_dirty(coord, flash, &mut touched);
            }
        }

        let border = |local: usize| -> &'static [i32] {
            if local == 0 {
                &[-1, 0]
            } else if local == CHUNK_SIZE - 1 {
                &[0, 1]
            } else {
                &[0]
            }
        };
        for &dx in border(lx) {
            for &dy in border(ly) {
                for &dz in border(lz) {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let ncoord = ccoord + IVec3::new(dx, dy, dz);
                    if dy != 0 && dx == 0 && dz == 0 {
                        // Ensure the cube above/below exists so its newly exposed face is meshed.
                        self.get_or_create(ncoord);
                    }
                    self.mark_dirty(ncoord, flash, &mut touched);
                }
            }
        }
        touched
    }

    fn mark_dirty(&mut self, coord: IVec3, flash: bool, touched: &mut Vec<IVec3>) {
        if let Some(chunk) = self.chunks.get_mut(&coord) {
            chunk.dirty = true;
            if flash {
                chunk.remesh_flash = 0.65;
            }
            self.dirty.insert(coord);
            touched.push(coord);
        }
    }

    /// Streams 16x16x16 cubic chunks around the camera both horizontally and vertically.
    /// Returns unloaded chunk coordinates whose Vulkan buffers should be freed.
    pub fn stream_around(&mut self, pos: Vec3) -> Vec<IVec3> {
        if !self.registry.has_base_mod() {
            return Vec::new();
        }
        let center = world_to_chunk(pos.floor().as_ivec3());
        if self.last_center == Some(center) {
            return Vec::new();
        }
        self.last_center = Some(center);

        let min_cy = (-2).min(center.y - VERT_RADIUS);
        let max_cy = 1.max(center.y + VERT_RADIUS);

        let radius = self.horiz_radius;
        for cx in (center.x - radius)..=(center.x + radius) {
            for cz in (center.z - radius)..=(center.z + radius) {
                let d2 = (cx - center.x).pow(2) + (cz - center.z).pow(2);
                if d2 > radius * radius + 2 {
                    continue;
                }
                for cy in min_cy..=max_cy {
                    self.get_or_create(IVec3::new(cx, cy, cz));
                }
            }
        }

        let unload_h2 = (self.horiz_radius + 2).pow(2);
        let unload_v = VERT_RADIUS + 3;
        let to_remove: Vec<IVec3> = self
            .chunks
            .iter()
            .filter_map(|(&coord, c)| {
                let d = coord - center;
                let far_h = d.x * d.x + d.z * d.z > unload_h2;
                let far_v = d.y.abs() > unload_v && !(c.modified && d.y.abs() <= unload_v + 6);
                (far_h || far_v).then_some(coord)
            })
            .collect();

        for coord in &to_remove {
            if let Some(c) = self.chunks.remove(coord) {
                if c.modified {
                    self.saved_edits.insert(*coord, c.saved());
                }
            }
            self.dirty.remove(coord);
        }

        to_remove
    }

    /// Stashed edits for chunks that streamed out: `(coord, contents)`.
    pub fn stashed_edits(&self) -> Vec<(IVec3, SavedChunk)> {
        self.saved_edits
            .iter()
            .map(|(&coord, saved)| (coord, saved.clone()))
            .collect()
    }

    /// Drops every chunk (and stash) so a world file can refill the world.
    pub fn clear_for_load(&mut self) {
        self.chunks.clear();
        self.dirty.clear();
        self.saved_edits.clear();
        self.last_center = None;
    }

    /// Inserts a chunk straight from a world file, marked dirty for a re-mesh.
    /// A stored chunk that still equals freshly generated terrain (older
    /// full-world dumps wrote everything) drops back to pristine, so the next
    /// save writes only real edits again.
    pub fn insert_saved(&mut self, coord: IVec3, saved: SavedChunk) {
        let mut chunk = CubicChunk::from_saved(coord, saved, &self.registry);
        let generated = CubicChunk::generated(coord, self.terrain);
        if chunk.blocks == generated.blocks && chunk.data == generated.data {
            chunk.modified = false;
        }
        self.dirty.insert(coord);
        self.chunks.insert(coord, chunk);
    }

    /// Changes the horizontal render distance and forces the next
    /// `stream_around` pass to re-evaluate which chunks load and unload.
    pub fn set_horiz_radius(&mut self, radius: i32) {
        self.horiz_radius = radius.clamp(2, 64);
        self.last_center = None;
    }

    /// Whether `coord` lies inside the horizontal render distance around
    /// `center` (both chunk coordinates): the same circle `stream_around`
    /// loads, so meshes for chunks outside it are never drawn.
    pub fn in_render_range(&self, coord: IVec3, center: IVec3) -> bool {
        let d = coord - center;
        d.x * d.x + d.z * d.z <= self.horiz_radius * self.horiz_radius + 2
    }

    pub fn tick_flashes(&mut self, dt: f32) {
        for c in self.chunks.values_mut() {
            if c.remesh_flash > 0.0 {
                c.remesh_flash = (c.remesh_flash - dt).max(0.0);
            }
        }
    }

    fn stamp_showcase(&mut self) {
        // Stepped cutaway revealing Grass (y=0), Dirt (y=-1..-3), Stone (y=-4..-5)
        for x in -9..=-3 {
            for z in -9..=-4 {
                self.set_block(IVec3::new(x, 0, z), BlockId::Air, false);
                self.set_block(IVec3::new(x, -1, z), BlockId::Air, false);
                if x <= -4 && z <= -5 {
                    self.set_block(IVec3::new(x, -2, z), BlockId::Air, false);
                    self.set_block(IVec3::new(x, -3, z), BlockId::Air, false);
                }
                if x <= -5 && z <= -6 {
                    self.set_block(IVec3::new(x, -4, z), BlockId::Air, false);
                    self.set_block(IVec3::new(x, -5, z), BlockId::Air, false);
                }
            }
        }
        self.set_block(IVec3::new(-9, -4, -9), BlockId::Lamp, false);

        // Compact workshop pavilion + sky-seam tower crossing y=15 -> y=16 (cy=0 -> cy=1)
        let ox = 4;
        let oz = -11;
        for x in ox..=ox + 6 {
            for z in oz..=oz + 5 {
                self.set_block(IVec3::new(x, 0, z), BlockId::Cobble, false);
            }
        }
        for y in 1..=4 {
            for x in ox..=ox + 6 {
                for z in oz..=oz + 5 {
                    let on_x = x == ox || x == ox + 6;
                    let on_z = z == oz || z == oz + 5;
                    if !on_x && !on_z {
                        continue;
                    }
                    let id = if on_x && on_z {
                        BlockId::Log
                    } else if z == oz + 5 && (x == ox + 2 || x == ox + 3) && y <= 2 {
                        BlockId::Air
                    } else if (2..=3).contains(&y)
                        && ((z == oz + 5 && x == ox + 5)
                            || ((x == ox || x == ox + 6) && (z == oz + 2 || z == oz + 3)))
                    {
                        BlockId::Glass
                    } else if y == 1 {
                        BlockId::Brick
                    } else {
                        BlockId::Planks
                    };
                    self.set_block(IVec3::new(x, y, z), id, false);
                }
            }
        }
        for x in (ox - 1)..=(ox + 7) {
            for z in (oz - 1)..=(oz + 6) {
                let edge = x == ox - 1 || x == ox + 7 || z == oz - 1 || z == oz + 6;
                self.set_block(
                    IVec3::new(x, 5, z),
                    if edge {
                        BlockId::Brick
                    } else {
                        BlockId::Planks
                    },
                    false,
                );
            }
        }

        let tx = ox + 5;
        let tz = oz + 1;
        for y in 6..=17 {
            let id = if y == 15 || y == 16 {
                BlockId::Brick
            } else if y % 3 == 0 {
                BlockId::Cobble
            } else {
                BlockId::Stone
            };
            self.set_block(IVec3::new(tx, y, tz), id, false);
        }
        for dx in -1..=1 {
            for dz in -1..=1 {
                self.set_block(IVec3::new(tx + dx, 17, tz + dz), BlockId::Planks, false);
                if dx != 0 || dz != 0 {
                    let id = if dx.abs() == 1 && dz.abs() == 1 {
                        BlockId::Log
                    } else {
                        BlockId::Glass
                    };
                    self.set_block(IVec3::new(tx + dx, 18, tz + dz), id, false);
                }
            }
        }
        self.set_block(IVec3::new(tx, 18, tz), BlockId::Lamp, false);
        self.set_block(IVec3::new(tx, 19, tz), BlockId::Lamp, false);

        for c in self.chunks.values_mut() {
            c.remesh_flash = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world() -> CubicWorld {
        CubicWorld::new(false, Arc::new(BlockRegistry::builtin()))
    }

    #[test]
    fn render_range_follows_the_radius_setting() {
        let mut world = world();
        let center = IVec3::ZERO;
        // Default radius 5: the circle loads 5^2 + 2.
        assert!(world.in_render_range(IVec3::new(5, 0, 0), center));
        assert!(!world.in_render_range(IVec3::new(6, 0, 0), center));
        // Shrinking the slider radius shrinks the drawn set...
        world.set_horiz_radius(2);
        assert!(!world.in_render_range(IVec3::new(3, 0, 0), center));
        assert!(world.in_render_range(IVec3::new(2, 0, 0), center));
        // ...and the setting is clamped to the advertised 2-64 range.
        world.set_horiz_radius(999);
        assert_eq!(world.horiz_radius, 64);
        assert!(world.in_render_range(IVec3::new(64, 0, 0), center));
        world.set_horiz_radius(1);
        assert_eq!(world.horiz_radius, 2);
    }

    #[test]
    fn editing_interior_block_dirties_its_chunk_and_the_light_neighbourhood() {
        let mut world = world();
        world.dirty.clear();

        // Interior block (5, 5, 5) of cube (0, 0, 0): no face neighbour is
        // needed for geometry, but the sky column and sideways bleed make
        // every loaded chunk within one chunk in x/z re-mesh too.
        let touched = world.set_block(IVec3::new(5, 5, 5), BlockId::Brick, true);
        assert_eq!(touched.first(), Some(&IVec3::new(0, 0, 0)));
        assert!(world.dirty.contains(&IVec3::new(0, 0, 0)));
        for &coord in &touched {
            assert!(
                coord.x.abs() <= 1 && coord.z.abs() <= 1,
                "light reaches at most one chunk sideways: {coord:?}"
            );
        }

        // Setting the same block again changes nothing.
        assert!(world
            .set_block(IVec3::new(5, 5, 5), BlockId::Brick, true)
            .is_empty());
    }

    #[test]
    fn an_edit_marks_the_chunk_below_it_for_the_sky_column() {
        // Regression: a ceiling edit inside chunk y=1 left the floor in chunk
        // y=0 with its old baked light until you touched a block over there.
        let mut world = world();
        world.dirty.clear();
        world.set_block(IVec3::new(5, 5, 5), BlockId::Stone, false);
        world.set_block(IVec3::new(5, 20, 5), BlockId::Stone, false);
        world.dirty.clear();

        // Interior edit (local y=5, not on any chunk face) in chunk (0, 1, 0).
        // The cell starts as open air above the terrain: build the "roof"
        // first, then take it away, so the edit is a real id change.
        world.set_block(IVec3::new(5, 21, 5), BlockId::Stone, false);
        let touched = world.set_block(IVec3::new(5, 21, 5), BlockId::Air, false);
        assert!(
            touched.contains(&IVec3::new(0, 0, 0)),
            "the chunk under the edited column must re-mesh: {touched:?}"
        );
        assert!(
            touched.contains(&IVec3::new(0, 1, 0)),
            "the edited chunk itself: {touched:?}"
        );
    }

    #[test]
    fn editing_border_block_touches_face_neighbour_primary_first() {
        let mut world = world();
        world.dirty.clear();

        // x = 0 is the -X border of cube (0, 0, 0): cube (-1, 0, 0) must be remeshed too.
        let touched = world.set_block(IVec3::new(0, 5, 5), BlockId::Glass, true);
        assert_eq!(touched.first(), Some(&IVec3::new(0, 0, 0)));
        assert!(touched.contains(&IVec3::new(-1, 0, 0)));
        // The light neighbourhood may add more chunks, but never beyond
        // one chunk sideways in x/z.
        for &coord in &touched {
            assert!(coord.x.abs() <= 1 && coord.z.abs() <= 1, "{coord:?}");
        }
    }

    #[test]
    fn building_high_in_sky_allocates_vertical_cubic_chunk_dynamically() {
        let mut world = world();
        assert!(!world
            .set_block(IVec3::new(2, 512, 2), BlockId::Lamp, false)
            .is_empty());
        assert_eq!(world.get_block(IVec3::new(2, 512, 2)), BlockId::Lamp);
        assert!(world.chunks.contains_key(&IVec3::new(0, 32, 0)));
    }

    #[test]
    fn hills_world_regenerates_pristine_chunks_and_matches_fallbacks() {
        use crate::world::gen::Terrain;

        let mut world = world();
        world.reset_with_terrain(false, Terrain::Hills { seed: 7 });
        let coord = IVec3::new(3, -1, 2);
        let chunk = CubicChunk::generated(coord, world.terrain);
        // A far unloaded column falls back to exactly the generated surface rule.
        let (wx, wz) = (500, 500);
        let top = world.surface_top(wx, wz);
        assert!(
            !world.is_loaded(IVec3::new(wx, 0, wz)),
            "column stays unloaded"
        );
        assert_eq!(world.get_block(IVec3::new(wx, top, wz)), BlockId::Grass);
        assert_eq!(world.get_block(IVec3::new(wx, top + 1, wz)), BlockId::Air);
        assert_eq!(world.get_block(IVec3::new(wx, top - 4, wz)), BlockId::Stone);
        // Streaming the same coordinate yields the identical generated cells.
        let created = world.get_or_create(coord);
        assert_eq!(created.blocks, chunk.blocks);
        assert!(!created.modified, "fresh terrain is not an edit");
    }
}
