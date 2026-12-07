//! Face-culled cubic chunk mesher with cross-chunk 4-neighbor baked Ambient Occlusion
//! and AO-symmetric quad diagonal flipping.

use std::collections::VecDeque;

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};

use crate::prototype::{BlockPrototype, BlockRegistry, BlockShape};
use crate::world::block::{connected_edge_mask, BlockId};
use crate::world::chunk::{local_index, CubicChunk, CHUNK_SIZE_I32};
use crate::world::shape::{face_layer_for, neighbor_covers, shape_boxes, Aabb};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VoxelVertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub layer: u16,
    pub packed_face: u8,
    pub ao: u8,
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

// Contact shading stays readable: seams between blocks darken by at most ~40%
// instead of the old 54%, which read as an unnaturally black line.
const AO_CURVE: [f32; 4] = [0.80, 0.89, 0.95, 1.0];

/// Baked vertex light (AO curve times the cell's light) in the u8 vertex format.
fn bake_ao(ao: usize, light: f32) -> u8 {
    (AO_CURVE[ao] * light * 255.0).round() as u8
}

/// Direction of the sun (unit length): baked into every vertex as a shadow
/// test toward this vector, and drawn as the sky billboard's anchor. The
/// fragment shader normalises its own copy from the push constants.
pub const SUN_DIR: Vec3 = Vec3::new(0.56, 0.72, 0.41);

/// Light levels ride `0..=15`: open sky columns enter at `LIGHT_MAX`, every
/// lit cell floods its six neighbours one level down, and a block over a cell
/// zeroes that column until light bleeds back in sideways. Directional cast
/// shadows are gone - vertical shadows are the whole story (an optional
/// enhanced shader may add screen-space shadows later, unbound from blocks).
const LIGHT_MAX: u8 = 15;

/// Local-space light field for one chunk plus a one-cell halo (`-1..=32`, so
/// border faces can look outwards) with a sky lookahead above the domain.
struct LightMap {
    cells: Vec<u8>,
}

impl LightMap {
    /// Cells per axis: `-16..=31`. A 16-cell halo on every side is the
    /// reach of one light level (-1 per block), so sources beside the chunk
    /// - a lamp in the neighbour, an opening at the left edge - enter the
    /// flood instead of being silently ignored.
    const SPAN: i32 = 48;
    /// Above-domain rows scanned for a roof (`32..=96`).
    const SKY_LOOKAHEAD: i32 = 64;

    fn new() -> Self {
        Self {
            cells: vec![0; (Self::SPAN * Self::SPAN * Self::SPAN) as usize],
        }
    }

    fn in_domain(cell: IVec3) -> bool {
        (-16..=31).contains(&cell.x)
            && (-16..=31).contains(&cell.y)
            && (-16..=31).contains(&cell.z)
    }

    fn index(cell: IVec3) -> usize {
        ((cell.x + 16)
            + (cell.y + 16) * Self::SPAN
            + (cell.z + 16) * Self::SPAN * Self::SPAN) as usize
    }

    fn get(&self, cell: IVec3) -> u8 {
        self.cells[Self::index(cell)]
    }

    fn set(&mut self, cell: IVec3, level: u8) {
        self.cells[Self::index(cell)] = level;
    }
}

/// Flood-fills light through the chunk's neighbourhood: sky columns (straight
/// down, cut dead by the first opaque block) and emissive blocks seed the
/// field, then everything spreads `-1` per block through non-opaque cells.
/// `get` answers in chunk-local coordinates, exactly like meshing does.
fn compute_light<F>(registry: &BlockRegistry, get: &F) -> LightMap
where
    F: Fn(i32, i32, i32) -> BlockId,
{
    const NEIGHBOURS: [IVec3; 6] = [
        IVec3::X,
        IVec3::NEG_X,
        IVec3::Y,
        IVec3::NEG_Y,
        IVec3::Z,
        IVec3::NEG_Z,
    ];
    let mut map = LightMap::new();
    let sample = |cell: IVec3| get(cell.x, cell.y, cell.z);

    // Sky columns: the first roof over the column kills everything beneath it.
    // Opaque cells keep the level arriving from above (a slab's interior faces
    // sample their own cell) and only then cut the column for cells below.
    // Thin leaves - doors and vertical slabs - never cut: a door is one object
    // in two cells, and letting the upper half shadow the lower half made the
    // panel render split in two.
    let cuts_sky = |id: BlockId| -> bool {
        registry.is_opaque(id)
            && !matches!(
                registry.get(id).shape,
                BlockShape::Door | BlockShape::VerticalSlab
            )
    };
    for x in -16..=31 {
        for z in -16..=31 {
            let mut level = LIGHT_MAX;
            for y in (32..=32 + LightMap::SKY_LOOKAHEAD).rev() {
                if cuts_sky(sample(IVec3::new(x, y, z))) {
                    level = 0;
                    break;
                }
            }
            for y in (-16..=31).rev() {
                let cell = IVec3::new(x, y, z);
                map.set(cell, level);
                if cuts_sky(sample(cell)) {
                    level = 0;
                }
            }
        }
    }

    // Every fully-lit AIR cell seeds the flood so open sky bleeds sideways at
    // -1 per block. Opaque cells keep their column level for interior-face
    // lookups but never spread it - light must not leak down through the very
    // block that casts the vertical shadow.
    let mut queue: VecDeque<IVec3> = VecDeque::new();
    for x in -16..=31 {
        for y in -16..=31 {
            for z in -16..=31 {
                let cell = IVec3::new(x, y, z);
                if map.get(cell) == LIGHT_MAX && !registry.is_opaque(sample(cell)) {
                    queue.push_back(cell);
                }
            }
        }
    }

    // Emissive blocks light their non-opaque neighbours at full strength.
    for x in -16..=31 {
        for y in -16..=31 {
            for z in -16..=31 {
                let cell = IVec3::new(x, y, z);
                let id = sample(cell);
                if id == BlockId::Air || !registry.get(id).emissive {
                    continue;
                }
                for offset in NEIGHBOURS {
                    let neighbour = cell + offset;
                    if LightMap::in_domain(neighbour)
                        && !registry.is_opaque(sample(neighbour))
                        && map.get(neighbour) < LIGHT_MAX
                    {
                        map.set(neighbour, LIGHT_MAX);
                        queue.push_back(neighbour);
                    }
                }
            }
        }
    }

    // Distance attenuation: one level per block, six directions at a time.
    while let Some(cell) = queue.pop_front() {
        let level = map.get(cell);
        if level <= 1 {
            continue;
        }
        for offset in NEIGHBOURS {
            let neighbour = cell + offset;
            if !LightMap::in_domain(neighbour) {
                continue;
            }
            if registry.is_opaque(sample(neighbour)) {
                continue;
            }
            if level - 1 > map.get(neighbour) {
                map.set(neighbour, level - 1);
                queue.push_back(neighbour);
            }
        }
    }
    map
}

/// Geometry-aware ambient-occlusion occluder test: does opaque geometry contain
/// this world-space point? Full cubes fill their cell; slabs and stairs only
/// occlude where their boxes actually are, so a neighbour's unused half never
/// darkens our corners (and a partial's own faces get real shading instead of
/// flat light). `base` converts world points into `get`/`get_data`'s chunk-local
/// frame; outside this chunk the data byte is unknown, so a partial neighbour
/// conservatively counts as a full cube, matching the old cell-based behaviour
/// on chunk borders.
fn ao_occluded<F, O>(
    registry: &BlockRegistry,
    get: &F,
    get_data: &O,
    base: IVec3,
    point: [f32; 3],
) -> bool
where
    F: Fn(i32, i32, i32) -> BlockId,
    O: Fn(i32, i32, i32) -> Option<u8>,
{
    let floor = [point[0].floor(), point[1].floor(), point[2].floor()];
    let cell = [
        floor[0] as i32 - base.x,
        floor[1] as i32 - base.y,
        floor[2] as i32 - base.z,
    ];
    let id = get(cell[0], cell[1], cell[2]);
    if id == BlockId::Air || !registry.is_opaque(id) {
        return false;
    }
    let proto = registry.get(id);
    if proto.shape == BlockShape::Cube {
        return true;
    }
    let Some(data) = get_data(cell[0], cell[1], cell[2]) else {
        return true;
    };
    let local = [
        point[0] - floor[0],
        point[1] - floor[1],
        point[2] - floor[2],
    ];
    for box_ in shape_boxes(proto.shape, data).into_iter().flatten() {
        if (box_.min[0]..box_.max[0]).contains(&local[0])
            && (box_.min[1]..box_.max[1]).contains(&local[1])
            && (box_.min[2]..box_.max[2]).contains(&local[2])
        {
            return true;
        }
    }
    false
}

/// Classic three-sample corner AO, evaluated against real geometry. Sample points
/// sit just off the face plane (`D`) and are biased off cell seams (`BIAS`) so a
/// corner landing exactly on a cell boundary tests the neighbour cell the old
/// cell-based formula used — for all-cube worlds the result is identical.
fn corner_ao<F, O>(
    registry: &BlockRegistry,
    get: &F,
    get_data: &O,
    base: IVec3,
    face: &FaceDef,
    corner: [i32; 3],
    corner_pos: [f32; 3],
) -> usize
where
    F: Fn(i32, i32, i32) -> BlockId,
    O: Fn(i32, i32, i32) -> Option<u8>,
{
    const D: f32 = 0.06;
    const BIAS: f32 = 0.002;
    let [a1, a2] = face.t_axes;
    let s1 = if corner[a1] == 1 { 1.0 } else { -1.0 };
    let s2 = if corner[a2] == 1 { 1.0 } else { -1.0 };
    let mut d1 = [0.0f32; 3];
    d1[a1] = s1 * D;
    let mut d2 = [0.0f32; 3];
    d2[a2] = s2 * D;
    let n = face.normal;
    let nd = [n[0] as f32 * D, n[1] as f32 * D, n[2] as f32 * D];
    let mut q1 = [
        corner_pos[0] + nd[0] + d1[0],
        corner_pos[1] + nd[1] + d1[1],
        corner_pos[2] + nd[2] + d1[2],
    ];
    q1[a2] += if corner[a2] == 1 { -BIAS } else { BIAS };
    let mut q2 = [
        corner_pos[0] + nd[0] + d2[0],
        corner_pos[1] + nd[1] + d2[1],
        corner_pos[2] + nd[2] + d2[2],
    ];
    q2[a1] += if corner[a1] == 1 { -BIAS } else { BIAS };
    let q3 = [
        corner_pos[0] + nd[0] + d1[0] + d2[0],
        corner_pos[1] + nd[1] + d1[1] + d2[1],
        corner_pos[2] + nd[2] + d1[2] + d2[2],
    ];
    let o1 = usize::from(ao_occluded(registry, get, get_data, base, q1));
    let o2 = usize::from(ao_occluded(registry, get, get_data, base, q2));
    if o1 == 1 && o2 == 1 {
        0
    } else {
        let oc = usize::from(ao_occluded(registry, get, get_data, base, q3));
        3 - (o1 + o2 + oc)
    }
}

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
    let mut merge_faces: Vec<MergeFace> = Vec::new();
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
    // Data bytes of in-chunk neighbours; `None` outside (conservative: never cull there).
    let get_data = |lx: i32, ly: i32, lz: i32| -> Option<u8> {
        if (0..CHUNK_SIZE_I32).contains(&lx)
            && (0..CHUNK_SIZE_I32).contains(&ly)
            && (0..CHUNK_SIZE_I32).contains(&lz)
        {
            Some(chunk.data[local_index(lx as usize, ly as usize, lz as usize)])
        } else {
            None
        }
    };

    // The whole neighbourhood's light (sky columns, sideways bleed, emitters)
    // before any face asks for the level of the cell it opens into.
    let light_map = compute_light(registry, &get);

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
                let data = chunk.data[local_index(lx as usize, ly as usize, lz as usize)];

                // Slabs and stairs mesh from their boxes; every face on the cell border
                // runs the neighbour test, interior faces (a slab's mid-plane top) always
                // emit. They are opaque built-ins, so they stay in the opaque buffers.
                if prototype.shape != BlockShape::Cube {
                    emit_partial_cell(
                        registry,
                        prototype,
                        data,
                        base,
                        [wx, wy, wz],
                        (lx, ly, lz),
                        &get,
                        &get_data,
                        &light_map,
                        verts,
                        indices,
                    );
                    continue;
                }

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
                    } else if registry.is_opaque(neighbor)
                        && face_hidden_by(
                            registry,
                            neighbor,
                            fi,
                            Aabb::FULL,
                            get_data(lx + nx, ly + ny, lz + nz),
                        )
                    {
                        continue;
                    }

                    // Connectable glass: pick the edge-frame variant so adjacent glass panes
                    // render as one continuous pane with a frame only on the outer perimeter.
                    // Horizontal logs swap the end-grain layer onto the faces along their axis.
                    let layer = prototype.connected_start.map_or_else(
                        || face_layer_for(prototype, data, fi),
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
                    ) as u16;
                    let packed_face = (fi + if is_emissive { 8 } else { 0 }) as u8;
                    // The air cell this face opens into carries the light-map
                    // level for the whole quad (sky column or sideways bleed).
                    let air_local = IVec3::new(lx + nx, ly + ny, lz + nz);
                    let light = if is_emissive {
                        1.0
                    } else {
                        light_map.get(air_local) as f32 / LIGHT_MAX as f32
                    };

                    let mut ao_levels = [3usize; 4];
                    for c in 0..4 {
                        let corner = face.corners[c];
                        ao_levels[c] = if !is_glass && !is_emissive {
                            corner_ao(
                                registry,
                                &get,
                                &get_data,
                                base,
                                face,
                                corner,
                                [
                                    wx + corner[0] as f32,
                                    wy + corner[1] as f32,
                                    wz + corner[2] as f32,
                                ],
                            )
                        } else {
                            3
                        };
                    }

                    if ao_levels[0] == ao_levels[1]
                        && ao_levels[1] == ao_levels[2]
                        && ao_levels[2] == ao_levels[3]
                    {
                        // Four equal corners: defer to the greedy rectangle pass.
                        merge_faces.push(MergeFace {
                            front: base + air_local,
                            block: IVec3::new(base.x + lx, base.y + ly, base.z + lz),
                            dir: fi as u8,
                            layer,
                            packed_face,
                            ao: bake_ao(ao_levels[0], light),
                            transparent: is_glass,
                        });
                        continue;
                    }

                    let base_v = verts.len() as u32;
                    for c in 0..4 {
                        let corner = face.corners[c];
                        verts.push(VoxelVertex {
                            pos: [
                                wx + corner[0] as f32,
                                wy + corner[1] as f32,
                                wz + corner[2] as f32,
                            ],
                            uv: face.uvs[c],
                            layer,
                            packed_face,
                            ao: bake_ao(ao_levels[c], light),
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

    greedy_emit(&merge_faces, &mut out);
    out
}

/// A full-cube face whose four corners share one AO level: a greedy-meshing
/// candidate. Faces with per-corner AO stay individual (their corners cannot
/// move), everything else merges inside `greedy_emit`.
struct MergeFace {
    /// World air cell the face opens into (grid plane coordinate).
    front: IVec3,
    /// World block cell holding the face.
    block: IVec3,
    dir: u8,
    layer: u16,
    packed_face: u8,
    ao: u8,
    transparent: bool,
}

/// Which world axis UV component `k` of `face` runs along (`t_axes` is only the
/// tangent pair, not necessarily u then v - see `face_uv`).
fn uv_follow_axis(face: &FaceDef, k: usize) -> usize {
    [face.t_axes[0], face.t_axes[1]]
        .into_iter()
        .find(|&t| {
            let comp = |c: usize| face.uvs[c][k];
            let tang = |c: usize| face.corners[c][t];
            (0..4).all(|a| (0..4).all(|b| tang(a) != tang(b) || comp(a) == comp(b)))
        })
        .unwrap_or(face.t_axes[k])
}

/// Collapse same-key faces into maximal rectangles per plane (greedy meshing).
fn greedy_emit(faces: &[MergeFace], out: &mut ChunkMeshData) {
    use std::collections::BTreeMap;
    // Group: pass, direction, appearance, final light level, plane coordinate.
    type GroupKey = (bool, u8, u16, u8, u8, i32);
    let mut groups: BTreeMap<GroupKey, BTreeMap<(i32, i32), IVec3>> = BTreeMap::new();
    for face in faces {
        let def = &FACES[face.dir as usize];
        let n_axis = def.normal.iter().position(|&c| c != 0).unwrap_or(1);
        let [a0, a1] = tangent_axes(def);
        groups
            .entry((
                face.transparent,
                face.dir,
                face.layer,
                face.packed_face,
                face.ao,
                face.front[n_axis],
            ))
            .or_default()
            .insert((face.front[a0], face.front[a1]), face.block);
    }
    for ((transparent, dir, layer, packed_face, ao, _), cells) in groups {
        let def = &FACES[dir as usize];
        let [a0, a1] = tangent_axes(def);
        let (verts, indices) = if transparent {
            (&mut out.trans_vertices, &mut out.trans_indices)
        } else {
            (&mut out.opaque_vertices, &mut out.opaque_indices)
        };
        let mut remaining = cells;
        // `pop_first` hands the start cell over by value, so the map stays
        // exclusively usable inside the body (a borrow of `iter().next()`
        // would live through the whole `while let` body).
        while let Some(((u0, v0), block)) = remaining.pop_first() {
            // Grow the rectangle along u, then down complete rows along v.
            let mut w = 1;
            while remaining.contains_key(&(u0 + w, v0)) {
                w += 1;
            }
            let mut h = 1;
            'rows: while remaining.contains_key(&(u0, v0 + h)) {
                for du in 0..w {
                    if !remaining.contains_key(&(u0 + du, v0 + h)) {
                        break 'rows;
                    }
                }
                h += 1;
            }
            for du in 0..w {
                for dv in 0..h {
                    remaining.remove(&(u0 + du, v0 + dv));
                }
            }
            push_merged_quad(
                verts,
                indices,
                dir,
                block,
                [w as usize, h as usize],
                a0,
                a1,
                layer,
                packed_face,
                ao,
            );
        }
    }
}

/// The two tangent axes of `face` in ascending order (grid axes for merging).
fn tangent_axes(def: &FaceDef) -> [usize; 2] {
    let n = def.normal;
    let mut tangents = [0usize; 2];
    let mut at = 0;
    for (axis, &normal) in n.iter().enumerate() {
        if normal == 0 {
            tangents[at] = axis;
            at += 1;
        }
    }
    tangents
}

/// One merged rectangle: `size` blocks along `(a0, a1)`, UVs tiled to match.
#[allow(clippy::too_many_arguments)]
fn push_merged_quad(
    verts: &mut Vec<VoxelVertex>,
    indices: &mut Vec<u32>,
    dir: u8,
    block: IVec3,
    size: [usize; 2],
    a0: usize,
    a1: usize,
    layer: u16,
    packed_face: u8,
    ao: u8,
) {
    let def = &FACES[dir as usize];
    let mut ext = [1i32; 3];
    ext[a0] = size[0] as i32;
    ext[a1] = size[1] as i32;
    let uv_scale = [
        ext[uv_follow_axis(def, 0)] as f32,
        ext[uv_follow_axis(def, 1)] as f32,
    ];
    let base_v = verts.len() as u32;
    for (ci, corner) in def.corners.iter().enumerate() {
        let mut pos = [0.0f32; 3];
        for axis in 0..3 {
            pos[axis] = (block[axis] + corner[axis] * ext[axis]) as f32;
        }
        let uv = [def.uvs[ci][0] * uv_scale[0], def.uvs[ci][1] * uv_scale[1]];
        verts.push(VoxelVertex {
            pos,
            uv,
            layer,
            packed_face,
            ao,
        });
    }
    indices.extend_from_slice(&[
        base_v,
        base_v + 1,
        base_v + 2,
        base_v,
        base_v + 2,
        base_v + 3,
    ]);
}

/// Whether an opaque neighbour hides our whole face `fi`. Full cubes always do; a
/// partial neighbour (slab/stair) only where its boxes cover the face exactly.
/// `neighbor_data = None` (cross-chunk) means "cannot prove coverage" -> draw.
fn face_hidden_by(
    registry: &BlockRegistry,
    neighbor: BlockId,
    fi: usize,
    our: Aabb,
    neighbor_data: Option<u8>,
) -> bool {
    if !registry.is_opaque(neighbor) {
        return false;
    }
    let nproto = registry.get(neighbor);
    if nproto.shape == BlockShape::Cube {
        return true;
    }
    neighbor_data.is_some_and(|nd| {
        shape_boxes(nproto.shape, nd)
            .into_iter()
            .flatten()
            .any(|box_| neighbor_covers(box_, fi, our))
    })
}

/// Texture coordinate of a partial box's face corner.
///
/// The face's unit UV is remapped onto the box's actual coordinates, so a
/// smaller face keeps the texture's native resolution and shows only the slice
/// it covers: a half-height slab face crops the texture to its half instead of
/// stretching the whole image onto it.
pub(crate) fn face_uv(
    face: &FaceDef,
    index: usize,
    corner: [i32; 3],
    coords: [f32; 3],
) -> [f32; 2] {
    let mut uv = [0.0f32; 2];
    for k in 0..2 {
        // Which tangent this UV component follows: `t_axes` is only the pair of
        // face tangents, not necessarily u then v, so pick the axis the corner
        // values are actually consistent with.
        let t = [face.t_axes[0], face.t_axes[1]]
            .into_iter()
            .find(|&t| {
                let comp = |c: usize| face.uvs[c][k];
                let tang = |c: usize| face.corners[c][t];
                (0..4).all(|a| (0..4).all(|b| tang(a) != tang(b) || comp(a) == comp(b)))
            })
            .unwrap_or(face.t_axes[k]);
        uv[k] = if face.uvs[index][k] == corner[t] as f32 {
            coords[t]
        } else {
            1.0 - coords[t]
        };
    }
    uv
}

/// Mesh one slab/stair cell from its boxes: border faces run the neighbour test,
/// interior faces always emit. Corners get the same geometry-aware AO as full
/// cubes, so partial blocks shade like everything around them.
#[allow(clippy::too_many_arguments)]
fn emit_partial_cell<F, O>(
    registry: &BlockRegistry,
    prototype: &BlockPrototype,
    data: u8,
    base: IVec3,
    origin: [f32; 3],
    local: (i32, i32, i32),
    get: &F,
    get_data: &O,
    light_map: &LightMap,
    verts: &mut Vec<VoxelVertex>,
    indices: &mut Vec<u32>,
) where
    F: Fn(i32, i32, i32) -> BlockId,
    O: Fn(i32, i32, i32) -> Option<u8>,
{
    let (lx, ly, lz) = local;
    let eps = 1e-4;
    for box_ in shape_boxes(prototype.shape, data).into_iter().flatten() {
        for (fi, face) in FACES.iter().enumerate() {
            let [nx, ny, nz] = face.normal;
            let axis = match fi {
                2 | 3 => 0,
                0 | 1 => 1,
                _ => 2,
            };
            let on_high = fi == 0 || fi == 2 || fi == 4;
            let on_boundary = if on_high {
                box_.max[axis] >= 1.0 - eps
            } else {
                box_.min[axis] <= eps
            };
            if on_boundary {
                let neighbor = get(lx + nx, ly + ny, lz + nz);
                if face_hidden_by(
                    registry,
                    neighbor,
                    fi,
                    box_,
                    get_data(lx + nx, ly + ny, lz + nz),
                ) {
                    continue;
                }
            }
            let packed_face = (fi + if prototype.emissive { 8 } else { 0 }) as u8;
            let layer = prototype.face_layer(fi) as u16;
            let base_v = verts.len() as u32;
            let mut ao_levels = [3usize; 4];
            // Light samples the cell the face opens into (or this cell for
            // interior faces), exactly like full-cube faces.
            let air_local = if on_boundary {
                IVec3::new(lx + nx, ly + ny, lz + nz)
            } else {
                IVec3::new(lx, ly, lz)
            };
            let light = if prototype.emissive {
                1.0
            } else {
                light_map.get(air_local) as f32 / LIGHT_MAX as f32
            };
            for c in 0..4 {
                let corner = face.corners[c];
                let px = if corner[0] == 1 {
                    box_.max[0]
                } else {
                    box_.min[0]
                };
                let py = if corner[1] == 1 {
                    box_.max[1]
                } else {
                    box_.min[1]
                };
                let pz = if corner[2] == 1 {
                    box_.max[2]
                } else {
                    box_.min[2]
                };
                let ao = if !prototype.transparent && !prototype.emissive {
                    corner_ao(
                        registry,
                        get,
                        get_data,
                        base,
                        face,
                        corner,
                        [origin[0] + px, origin[1] + py, origin[2] + pz],
                    )
                } else {
                    3
                };
                ao_levels[c] = ao;
                verts.push(VoxelVertex {
                    pos: [origin[0] + px, origin[1] + py, origin[2] + pz],
                    uv: face_uv(face, c, corner, [px, py, pz]),
                    layer,
                    packed_face,
                    ao: bake_ao(ao, light),
                });
            }
            // Flip the diagonal to prevent AO interpolation anisotropy (uniform AO
            // keeps the original winding).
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::chunk::flat_terrain_block;

    #[test]
    fn sky_columns_fall_straight_and_a_roof_cuts_them_to_zero() {
        let registry = BlockRegistry::builtin();
        // Open sky everywhere except a 3x3 stone roof at y = 2 over the middle.
        let get = |x: i32, y: i32, z: i32| -> BlockId {
            let over_roof = (-1..=1).contains(&x) && (-1..=1).contains(&z) && y == 2;
            if over_roof {
                BlockId::Stone
            } else {
                BlockId::Air
            }
        };
        let map = compute_light(&registry, &get);
        // Open column: full sky; above the roof too (the cut only goes down).
        assert_eq!(map.get(IVec3::new(10, 0, 10)), LIGHT_MAX, "open sky");
        assert_eq!(map.get(IVec3::new(0, 3, 0)), LIGHT_MAX, "above the roof");
        // Under the roof the vertical column is dead, but open neighbours bleed
        // light in at -1 per block: perimeter 14, centre 13.
        assert_eq!(map.get(IVec3::new(1, 1, 0)), LIGHT_MAX - 1, "bleeds in");
        assert_eq!(map.get(IVec3::new(0, 1, 0)), LIGHT_MAX - 2, "two blocks in");
    }

    #[test]
    fn a_sealed_cell_with_a_lid_stays_at_zero() {
        let registry = BlockRegistry::builtin();
        // One air cell inside solid stone: no sky above, no lateral sources.
        let get = |x: i32, y: i32, z: i32| -> BlockId {
            if x == 0 && y == 0 && z == 0 {
                BlockId::Air
            } else {
                BlockId::Stone
            }
        };
        let map = compute_light(&registry, &get);
        assert_eq!(
            map.get(IVec3::ZERO),
            0,
            "a block overhead with no light-carrying neighbours means zero"
        );
    }

    #[test]
    fn a_door_leaves_the_column_open_below_it() {
        // A closed door is one object in two cells: the upper half must not
        // cut the sky column the lower half lives in, or the panel renders
        // split with a dark bottom half.
        let registry = BlockRegistry::builtin();
        let get = |x: i32, y: i32, z: i32| -> BlockId {
            if x == 0 && z == 0 && (y == 5 || y == 6) {
                BlockId::Door
            } else {
                BlockId::Air
            }
        };
        let map = compute_light(&registry, &get);
        assert_eq!(map.get(IVec3::new(0, 6, 0)), LIGHT_MAX);
        assert_eq!(map.get(IVec3::new(0, 5, 0)), LIGHT_MAX);
        // The column keeps falling past the door into the cell below it.
        assert_eq!(map.get(IVec3::new(0, 4, 0)), LIGHT_MAX);
    }

    #[test]
    fn light_reaches_in_from_sixteen_blocks_beside_the_chunk() {
        // The flood domain must extend a full bleed distance on every side.
        // A lamp one chunk over used to be invisible from -x (the domain only
        // reached one cell that way), so faces near that edge stayed unlit.
        let registry = BlockRegistry::builtin();
        let get = |x: i32, y: i32, z: i32| -> BlockId {
            if (x, y, z) == (-10, 0, 0) {
                BlockId::Lamp
            } else if y > 0 {
                BlockId::Stone // lid over everything: only the lamp shines
            } else {
                BlockId::Air
            }
        };
        let map = compute_light(&registry, &get);
        // The lamp's neighbour seeds at full strength, so a lamp ten cells
        // away leaves 15 - 9 on the target cell.
        assert_eq!(
            map.get(IVec3::new(0, 0, 0)),
            LIGHT_MAX - 9,
            "attenuation from a lamp ten blocks to the -x side"
        );
    }

    #[test]
    fn glass_passes_the_sky_column() {
        let registry = BlockRegistry::builtin();
        let get = |x: i32, y: i32, z: i32| -> BlockId {
            if x == 0 && y == 2 && z == 0 {
                BlockId::Glass
            } else {
                BlockId::Air
            }
        };
        let map = compute_light(&registry, &get);
        assert_eq!(
            map.get(IVec3::new(0, 1, 0)),
            LIGHT_MAX,
            "glass is not a roof"
        );
    }

    #[test]
    fn emissive_blocks_flood_their_chamber_with_attenuation() {
        let registry = BlockRegistry::builtin();
        // A 3x3x3 stone shell with one lamp at the centre: sky is cut off, so
        // every level comes from the lamp, -1 per block of distance.
        let get = |x: i32, y: i32, z: i32| -> BlockId {
            let inside = (0..=2).contains(&x) && (0..=2).contains(&y) && (0..=2).contains(&z);
            if (x, y, z) == (1, 1, 1) {
                BlockId::Lamp
            } else if inside {
                BlockId::Air
            } else {
                BlockId::Stone
            }
        };
        let map = compute_light(&registry, &get);
        assert_eq!(
            map.get(IVec3::new(0, 1, 1)),
            LIGHT_MAX,
            "directly beside the lamp"
        );
        assert_eq!(
            map.get(IVec3::new(0, 0, 1)),
            LIGHT_MAX - 1,
            "one block further"
        );
        assert_eq!(
            map.get(IVec3::new(0, 0, 0)),
            LIGHT_MAX - 2,
            "the far corner fades twice"
        );
    }

    #[test]
    fn partial_faces_crop_the_texture_instead_of_stretching() {
        // A bottom slab's side face is half a cell tall: it must show half of
        // the texture at native resolution, never the whole image squeezed
        // onto the smaller face.
        let bottom = Aabb::new([0.0, 0.0, 0.0], [1.0, 0.5, 1.0]);
        let face = &FACES[2]; // +X: tangents (y, z)
        let mut along_u = Vec::new();
        let mut along_v = Vec::new();
        for (i, &corner) in face.corners.iter().enumerate() {
            let coords = [
                corner[0] as f32 * (bottom.max[0] - bottom.min[0]) + bottom.min[0],
                corner[1] as f32 * (bottom.max[1] - bottom.min[1]) + bottom.min[1],
                corner[2] as f32 * (bottom.max[2] - bottom.min[2]) + bottom.min[2],
            ];
            let uv = face_uv(face, i, corner, coords);
            along_u.push(uv[0]);
            along_v.push(uv[1]);
        }
        along_u.sort_by(|a, b| a.total_cmp(b));
        along_u.dedup();
        along_v.sort_by(|a, b| a.total_cmp(b));
        along_v.dedup();
        // u runs along z across the whole texture; v runs along the cropped
        // height and shows only the half the face covers.
        assert_eq!(along_u, vec![0.0, 1.0], "width axis stays full");
        assert_eq!(along_v, vec![0.5, 1.0], "height axis crops to its half");
    }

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
        chunk.set(8, 7, 8, BlockId::Glass, 0, &registry);
        chunk.set(8, 8, 8, BlockId::Glass, 0, &registry);
        let mesh = mesh_cubic_chunk(&registry, &chunk, |_| BlockId::Air, |_| false);

        // 2 panes x 4 sides + top + bottom = 10 quads; the shared glass face is culled.
        assert_eq!(mesh.trans_indices.len(), 10 * 6);

        // +X faces: lower pane framed on all edges except its top (mask 0b0111), upper pane
        // framed on all edges except its bottom (mask 0b1011): one continuous pane.
        let east_layers: Vec<u16> = mesh
            .trans_vertices
            .iter()
            .filter(|v| v.packed_face == 2)
            .map(|v| v.layer)
            .collect();
        let start = registry.get(BlockId::Glass).connected_start.unwrap();
        assert!(east_layers.contains(&((start + 0b0111) as u16)));
        assert!(east_layers.contains(&((start + 0b1011) as u16)));
        assert!(!east_layers.contains(&((start + 0b1111) as u16)));
    }

    #[test]
    fn lone_slab_in_the_sky_is_lit_except_its_underside() {
        let registry = BlockRegistry::builtin();
        let mut chunk = CubicChunk::new_flat(IVec3::new(0, 2, 0)); // empty sky cube
        chunk.set(
            8,
            7,
            8,
            BlockId::Slab,
            crate::world::shape::SLAB_BOTTOM,
            &registry,
        );
        let mesh = mesh_cubic_chunk(&registry, &chunk, |p| flat_terrain_block(p.y), |_| false);
        assert!(!mesh.opaque_vertices.is_empty(), "the slab must mesh");
        // The slab overhead cuts the cell below from 15 to 0, but the open
        // sides still bleed one step in (14/15 -> 238): the vertical shadow
        // only reaches zero when no neighbour carries light, as specified.
        let mut undersides = 0;
        for v in &mesh.opaque_vertices {
            if v.packed_face == 1 {
                assert_eq!(v.ao, 238, "underside: sky cut, one bleed step remains");
                undersides += 1;
            } else {
                assert_eq!(v.ao, 255, "open sky lights every other face");
            }
        }
        assert_eq!(undersides, 4, "exactly the bottom face is shadowed");
    }

    #[test]
    fn top_slab_in_the_next_cell_does_not_darken_the_ground_below_it() {
        let registry = BlockRegistry::builtin();
        let mut chunk = CubicChunk::new_flat(IVec3::new(0, 2, 0)); // empty sky cube
        chunk.set(0, 0, 0, BlockId::Stone, 0, &registry);
        // A top slab one cell over sits 0.5 m above the ground's top plane: it
        // touches no corner of the ground block's top face, so the old cell-based
        // AO (which treated every opaque neighbour cell as a full cube) must not
        // darken it. World y of that top face is 33 in this sky chunk.
        chunk.set(
            1,
            1,
            0,
            BlockId::Slab,
            crate::world::shape::SLAB_TOP,
            &registry,
        );
        let mesh = mesh_cubic_chunk(&registry, &chunk, |p| flat_terrain_block(p.y), |_| false);
        let ground_top: Vec<_> = mesh
            .opaque_vertices
            .iter()
            .filter(|v| v.packed_face == 0 && v.pos[1] == 33.0)
            .collect();
        assert_eq!(ground_top.len(), 4, "the ground block emits one top quad");
        assert!(
            ground_top.iter().all(|v| v.ao == 255),
            "a half-block neighbour 0.5 m up must not shade the ground, got {:?}",
            ground_top.iter().map(|v| v.ao).collect::<Vec<_>>()
        );
    }

    #[test]
    fn merged_rectangles_tile_uvs_per_block_on_both_axes() {
        let registry = BlockRegistry::builtin();
        let mut chunk = CubicChunk::new_flat(IVec3::new(0, 2, 0)); // empty sky cube
        for x in 8..12 {
            for z in 8..10 {
                chunk.set(x, 7, z, BlockId::Stone, 0, &registry);
            }
        }
        let mesh = mesh_cubic_chunk(&registry, &chunk, |p| flat_terrain_block(p.y), |_| false);
        // The 4x2 platform's open-sky tops share one key and merge into a single
        // rectangle: world y of the top plane is 32 + 7 + 1 = 40.
        let top: Vec<_> = mesh
            .opaque_vertices
            .iter()
            .filter(|v| v.packed_face == 0 && v.pos[1] == 40.0)
            .collect();
        assert_eq!(top.len(), 4, "the 4x2 platform top merges into one quad");
        // +Y uv: u runs along x (must tile 4), v along z (must tile 2). A swap or
        // a lost scale here is exactly the "texture stretched over a region" bug.
        let max_u = top
            .iter()
            .map(|v| v.uv[0])
            .fold(f32::NEG_INFINITY, f32::max);
        let max_v = top
            .iter()
            .map(|v| v.uv[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (max_u - 4.0).abs() < 1e-4,
            "u tiles 4 blocks along x, got {max_u}"
        );
        assert!(
            (max_v - 2.0).abs() < 1e-4,
            "v tiles 2 blocks along z, got {max_v}"
        );
    }

    #[test]
    fn flat_surface_chunk_greedily_merges_into_one_quad() {
        let registry = BlockRegistry::builtin();
        let surface = CubicChunk::new_flat(IVec3::new(0, 0, 0));
        let mesh = mesh_cubic_chunk(
            &registry,
            &surface,
            |p| flat_terrain_block(p.y),
            |c| c.y < 0,
        );
        // Bottom faces culled against cy=-1 dirt; side faces culled against neighbor grass.
        // The 256 identical open-sky tops share one key, so greedy meshing collapses
        // them into a single 16x16 rectangle: four vertices, six indices.
        assert_eq!(mesh.opaque_indices.len(), 6);
        assert_eq!(mesh.opaque_vertices.len(), 4);
        let v = &mesh.opaque_vertices;
        // The merged quad still spans the whole surface (world x/z 0..16, y = 0).
        let min_x = v.iter().map(|v| v.pos[0]).fold(f32::INFINITY, f32::min);
        let max_x = v.iter().map(|v| v.pos[0]).fold(f32::NEG_INFINITY, f32::max);
        assert_eq!((min_x, max_x), (0.0, 16.0), "rect spans the chunk");
        // UVs tile once per block: the far corner reads 16, not 1.
        let max_u = v.iter().map(|v| v.uv[0]).fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_u >= 15.99,
            "uv tiles across the merged rect, got {max_u}"
        );
    }
}
