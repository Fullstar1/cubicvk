//! Deterministic data stage: core prototypes first, then namespaced mod prototypes in
//! dependency order. Only this module reads mod files; simulation and rendering consume
//! the immutable registry after startup, without embedding mod-specific branches.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::Deserialize;

use crate::world::block::{BlockId, BUILTIN_HOTBAR, BUILTIN_TEX_LAYER_COUNT, GLASS_VARIANT_BASE};

const MAX_TEXTURE_LAYERS: u32 = 1024;

/// Which geometry a prototype's `data` byte selects (see `world::shape`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockShape {
    #[default]
    Cube,
    Slab,
    /// A standing wall/floor panel: the vertical half of a slab, its own
    /// hotbar item so building does not depend on which face you clicked.
    VerticalSlab,
    Stairs,
    /// A thin leaf that swings open: `data` = facing bits + `DOOR_OPEN`.
    Door,
}

#[derive(Debug)]
pub struct BlockPrototype {
    /// The registry id, mirrored so prototypes stay self-describing. Nothing
    /// reads it back yet (the registry indexes by position), hence the allow.
    #[allow(dead_code)]
    pub id: BlockId,
    /// Stable name for future save serialization, e.g. `cubicvk:stone`.
    pub key: String,
    pub name: String,
    pub solid: bool,
    pub transparent: bool,
    pub emissive: bool,
    pub color: [u8; 3],
    /// Top, bottom, side layer numbers in the Vulkan 2D texture array.
    pub layers: [u32; 3],
    /// If present, 16 edge-frame variants live at `connected_start + mask`.
    pub connected_start: Option<u32>,
    pub connect_group: Option<String>,
    /// Cube, slab, vertical slab, stairs or door geometry; built-in shapes
    /// only for now.
    pub shape: BlockShape,
    /// When true (logs), `data` stores the log axis: 0 = vertical, 1 = along X, 2 = along Z.
    pub oriented: bool,
    /// Raw RGBA8 16x16 pixels decoded from a mod-supplied texture file, if any.
    pub texture_rgba: Option<Box<[u8; 1024]>>,
    pub mod_owned: bool,
}

impl BlockPrototype {
    #[inline]
    pub fn face_layer(&self, face: usize) -> u32 {
        self.layers[if face == 0 {
            0
        } else if face == 1 {
            1
        } else {
            2
        }]
    }
}

#[derive(Clone, Debug)]
pub struct LoadedMod {
    pub id: String,
    pub title: String,
    pub version: String,
    pub block_count: usize,
}

pub struct BlockRegistry {
    prototypes: Vec<BlockPrototype>,
    by_key: HashMap<String, BlockId>,
    pub hotbar: Vec<BlockId>,
    pub mods: Vec<LoadedMod>,
    texture_layers: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    id: String,
    title: String,
    version: String,
    #[serde(default)]
    dependencies: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockFile {
    blocks: Vec<BlockSpec>,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockSpec {
    id: String,
    name: String,
    color: String,
    /// Accepted and ignored: procedural patterns are gone. Mod art ships as a
    /// `texture` PNG; without one the block renders in its flat `color`.
    #[serde(default, rename = "pattern")]
    _pattern: Option<serde_json::Value>,
    #[serde(default = "yes")]
    solid: bool,
    #[serde(default)]
    transparent: bool,
    #[serde(default)]
    emissive: bool,
    #[serde(default = "yes")]
    hotbar: bool,
    #[serde(default)]
    connect_group: Option<String>,
    /// Optional texture file inside the mod folder (PNG, 16x16). When present it
    /// replaces the flat colour for this block.
    #[serde(default)]
    texture: Option<String>,
    /// Geometry: full cube (default), half-height slab, or stairs. The engine picks
    /// which half / which way the block faces when it is placed.
    #[serde(default)]
    shape: BlockShape,
}

impl BlockRegistry {
    /// Core prototypes are registered through the same immutable table as mods.
    /// The original ten IDs stay reserved; slab (10) and stairs (11) follow, and the
    /// 35 built-in texture layers are unchanged (both reuse existing layers).
    pub fn builtin() -> Self {
        let mut registry = Self {
            prototypes: Vec::new(),
            by_key: HashMap::new(),
            hotbar: BUILTIN_HOTBAR.to_vec(),
            mods: Vec::new(),
            texture_layers: BUILTIN_TEX_LAYER_COUNT,
        };

        // key, UI label, RGB, [top, bottom, side], solid, transparent, emissive
        let builtins = [
            ("air", "Air", [0, 0, 0], [0, 0, 0], false, true, false),
            (
                "grass",
                "Grass Block",
                [94, 168, 62],
                [0, 2, 1],
                true,
                false,
                false,
            ),
            ("dirt", "Dirt", [141, 98, 65], [2, 2, 2], true, false, false),
            (
                "stone",
                "Stone",
                [132, 139, 149],
                [3, 3, 3],
                true,
                false,
                false,
            ),
            (
                "cobble",
                "Cobblestone",
                [114, 121, 130],
                [4, 4, 4],
                true,
                false,
                false,
            ),
            (
                "log",
                "Oak Log",
                [107, 76, 48],
                [6, 6, 5],
                true,
                false,
                false,
            ),
            (
                "planks",
                "Oak Planks",
                [186, 141, 85],
                [7, 7, 7],
                true,
                false,
                false,
            ),
            (
                "brick",
                "Terracotta Brick",
                [168, 77, 58],
                [8, 8, 8],
                true,
                false,
                false,
            ),
            (
                "glass",
                "Framed Glass",
                [152, 206, 224],
                [9, 9, 9],
                true,
                true,
                false,
            ),
            (
                "lamp",
                "Amber Lamp",
                [245, 166, 56],
                [10, 10, 10],
                true,
                false,
                true,
            ),
            (
                "slab",
                "Stone Slab",
                [132, 139, 149],
                [3, 3, 3],
                true,
                false,
                false,
            ),
            (
                "stairs",
                "Oak Stairs",
                [186, 141, 85],
                [7, 7, 7],
                true,
                false,
                false,
            ),
            (
                "door",
                "Oak Door",
                [154, 109, 67],
                [7, 7, 7],
                true,
                false,
                false,
            ),
            (
                "vertical_slab",
                "Vertical Slab",
                [132, 139, 149],
                [3, 3, 3],
                true,
                false,
                false,
            ),
        ];
        for (index, (key, name, color, layers, solid, transparent, emissive)) in
            builtins.into_iter().enumerate()
        {
            let full_key = format!("cubicvk:{key}");
            let id = BlockId(index as u16);
            registry.by_key.insert(full_key.clone(), id);
            registry.prototypes.push(BlockPrototype {
                id,
                key: full_key,
                name: name.to_owned(),
                solid,
                transparent,
                emissive,
                color,
                layers,
                connected_start: (id == BlockId::Glass).then_some(GLASS_VARIANT_BASE),
                connect_group: (id == BlockId::Glass).then(|| "cubicvk:glass".to_owned()),
                shape: BlockShape::Cube,
                oriented: false,
                texture_rgba: None,
                mod_owned: false,
            });
        }
        registry.prototypes[BlockId::Log.0 as usize].oriented = true;
        registry.prototypes[BlockId::Slab.0 as usize].shape = BlockShape::Slab;
        registry.prototypes[BlockId::VerticalSlab.0 as usize].shape = BlockShape::VerticalSlab;
        registry.prototypes[BlockId::Stairs.0 as usize].shape = BlockShape::Stairs;
        registry.prototypes[BlockId::Door.0 as usize].shape = BlockShape::Door;
        debug_assert_eq!(registry.id("cubicvk:air"), Some(BlockId::Air));
        registry
    }

    /// Load each directory in `mods/` (manifest.json + blocks.json) in deterministic
    /// dependency order. Fail clearly on invalid content rather than silently dropping it.
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let mut registry = Self::builtin();
        if !dir.exists() {
            return Ok(registry);
        }
        if !dir.is_dir() {
            bail!("mods path {} is not a directory", dir.display());
        }
        let mut manifests = BTreeMap::<String, (Manifest, PathBuf)>::new();
        for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let path = entry.path();
            let manifest_path = path.join("manifest.json");
            let text = fs::read_to_string(&manifest_path)
                .with_context(|| format!("expected {}", manifest_path.display()))?;
            let manifest: Manifest = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", manifest_path.display()))?;
            validate_id(&manifest.id)?;
            if manifest.id == "cubicvk" {
                bail!("the 'cubicvk' namespace is reserved for the core game");
            }
            if entry.file_name().to_string_lossy() != manifest.id {
                bail!("mod folder must match manifest id '{}'", manifest.id);
            }
            if manifest.title.trim().is_empty() || manifest.title.len() > 64 {
                bail!("mod {}: title must be 1-64 characters", manifest.id);
            }
            if manifest.version.trim().is_empty() || manifest.version.len() > 32 {
                bail!("mod {}: version must be 1-32 characters", manifest.id);
            }
            let mod_id = manifest.id.clone();
            manifests.insert(mod_id, (manifest, path));
        }

        let mut marks = HashMap::<String, u8>::new();
        let mut order = Vec::new();
        for id in manifests.keys() {
            visit(id, &manifests, &mut marks, &mut order)?;
        }
        for id in order {
            let (manifest, path) = &manifests[&id];
            let block_path = path.join("blocks.json");
            let text = fs::read_to_string(&block_path)
                .with_context(|| format!("expected {}", block_path.display()))?;
            let data: BlockFile = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", block_path.display()))?;
            let block_count = data.blocks.len();
            for block in data.blocks {
                registry.register_mod_block(&id, block, path)?;
            }
            registry.mods.push(LoadedMod {
                id: id.clone(),
                title: manifest.title.clone(),
                version: manifest.version.clone(),
                block_count,
            });
        }
        Ok(registry)
    }

    fn register_mod_block(
        &mut self,
        namespace: &str,
        spec: BlockSpec,
        mod_dir: &Path,
    ) -> Result<()> {
        validate_id(&spec.id)?;
        let key = format!("{namespace}:{}", spec.id);
        if self.by_key.contains_key(&key) {
            bail!("duplicate block prototype {key}");
        }
        if spec.name.trim().is_empty() || spec.name.len() > 64 {
            bail!("{key}: name must be 1-64 characters");
        }
        if spec.connect_group.is_some() && !spec.transparent {
            bail!("{key}: connect_group requires transparent: true");
        }
        if let Some(group) = &spec.connect_group {
            let Some((group_ns, group_name)) = group.split_once(':') else {
                bail!("{key}: connect_group must be namespaced, e.g. '{namespace}:windows'");
            };
            validate_id(group_ns)?;
            validate_id(group_name)?;
        }
        if spec.shape != BlockShape::Cube && spec.connect_group.is_some() {
            bail!("{key}: connect_group requires a cube shape (glass slabs are not supported)");
        }
        if let Some(rel) = &spec.texture {
            if rel.is_empty()
                || rel.contains('/')
                || rel.contains('\\')
                || rel.contains("..")
                || !rel.ends_with(".png")
            {
                bail!("{key}: texture must be a plain .png file name inside the mod folder");
            }
            if spec.connect_group.is_some() {
                bail!("{key}: texture files are not supported with connect_group yet");
            }
        }
        if self.prototypes.len() > u16::MAX as usize {
            bail!("too many block prototypes (u16 ID limit)");
        }
        let next = self.texture_layers;
        let layers_used = if spec.connect_group.is_some() { 17 } else { 1 };
        if next + layers_used > MAX_TEXTURE_LAYERS {
            bail!("{key}: texture array exceeds {MAX_TEXTURE_LAYERS} layers");
        }
        self.texture_layers += layers_used;
        let id = BlockId(self.prototypes.len() as u16);
        let color = parse_hex_color(&spec.color)
            .with_context(|| format!("{key}: invalid color '{}'", spec.color))?;
        let texture_rgba = match &spec.texture {
            Some(rel) => {
                let tex_path = mod_dir.join(rel);
                Some(
                    load_texture_rgba(&tex_path)
                        .with_context(|| format!("{key}: loading texture '{rel}'"))?,
                )
            }
            None => None,
        };
        self.prototypes.push(BlockPrototype {
            id,
            key: key.clone(),
            name: spec.name,
            solid: spec.solid,
            transparent: spec.transparent,
            emissive: spec.emissive,
            color,
            layers: [next; 3],
            connected_start: spec.connect_group.as_ref().map(|_| next + 1),
            connect_group: spec.connect_group,
            shape: spec.shape,
            oriented: false,
            texture_rgba,
            mod_owned: true,
        });
        self.by_key.insert(key, id);
        if spec.hotbar {
            self.hotbar.push(id);
        }
        Ok(())
    }

    /// Stable digest of everything LAN peers must agree on: block ids and keys, behaviour
    /// flags, texture layers, hotbar order and the loaded mod versions.
    pub fn content_hash(&self) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |bytes: &[u8]| {
            for &byte in bytes {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        };
        feed(&self.texture_layers.to_le_bytes());
        feed(
            &u16::try_from(self.hotbar.len())
                .unwrap_or(u16::MAX)
                .to_le_bytes(),
        );
        for id in &self.hotbar {
            feed(&id.0.to_le_bytes());
        }
        for proto in &self.prototypes {
            feed(proto.key.as_bytes());
            feed(&[0]);
            feed(&[
                u8::from(proto.solid),
                u8::from(proto.transparent),
                u8::from(proto.emissive),
                proto.shape as u8,
                u8::from(proto.oriented),
            ]);
            for layer in proto.layers {
                feed(&layer.to_le_bytes());
            }
            feed(proto.connect_group.as_deref().unwrap_or("").as_bytes());
            feed(&[0]);
            match &proto.texture_rgba {
                Some(pixels) => {
                    feed(&[1]);
                    feed(&pixels[..]);
                }
                None => feed(&[0]),
            }
        }
        for manifest in &self.mods {
            feed(manifest.id.as_bytes());
            feed(&[0]);
            feed(manifest.version.as_bytes());
            feed(&[0]);
        }
        hash
    }

    #[inline]
    pub fn get(&self, id: BlockId) -> &BlockPrototype {
        &self.prototypes[usize::from(id.0)]
    }

    pub fn id(&self, key: &str) -> Option<BlockId> {
        self.by_key.get(key).copied()
    }

    #[inline]
    pub fn is_solid(&self, id: BlockId) -> bool {
        self.get(id).solid
    }

    #[inline]
    pub fn is_opaque(&self, id: BlockId) -> bool {
        let proto = self.get(id);
        id != BlockId::Air && !proto.transparent
    }

    #[inline]
    pub fn connects(&self, a: BlockId, b: BlockId) -> bool {
        self.get(a)
            .connect_group
            .as_ref()
            .is_some_and(|group| self.get(b).connect_group.as_ref() == Some(group))
    }

    #[inline]
    pub fn texture_layer_count(&self) -> u32 {
        self.texture_layers
    }

    pub fn mod_prototypes(&self) -> impl Iterator<Item = &BlockPrototype> {
        self.prototypes.iter().filter(|proto| proto.mod_owned)
    }

    /// The directory checked at startup, first beside the executable (release archives),
    /// then in the current working directory (`cargo run`), or via an explicit env override.
    pub fn discover_mods_dir() -> PathBuf {
        let env_mods =
            std::env::var_os("FACET_MODS_DIR").or_else(|| std::env::var_os("CUBICVK_MODS_DIR"));
        if let Some(path) = env_mods {
            return PathBuf::from(path);
        }
        let beside_exe = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|p| p.join("mods")));
        if let Some(path) = &beside_exe {
            if path.is_dir() {
                return path.clone();
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            let path = cwd.join("mods");
            if path.is_dir() {
                return path;
            }
        }
        beside_exe.unwrap_or_else(|| PathBuf::from("mods"))
    }
}

/// Decode a mod-supplied texture file to RGBA8 pixels, scaled-nearest to exactly 16x16
/// (larger images are rejected so authors control their pixel art).
fn load_texture_rgba(path: &Path) -> Result<Box<[u8; 1024]>> {
    let file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .with_context(|| format!("parsing {}", path.display()))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        info.width == 16 && info.height == 16,
        "{}: texture must be 16x16, got {}x{}",
        path.display(),
        info.width,
        info.height
    );
    let mut out = Box::new([0u8; 1024]);
    match info.color_type {
        png::ColorType::Rgba => out.copy_from_slice(&buf[..1024]),
        png::ColorType::Rgb => {
            for (i, pixel) in buf.chunks_exact(3).enumerate() {
                let base = i * 4;
                out[base] = pixel[0];
                out[base + 1] = pixel[1];
                out[base + 2] = pixel[2];
                out[base + 3] = 255;
            }
        }
        png::ColorType::Grayscale => {
            for (i, &luma) in buf.iter().take(256).enumerate() {
                let base = i * 4;
                out[base] = luma;
                out[base + 1] = luma;
                out[base + 2] = luma;
                out[base + 3] = 255;
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for (i, pixel) in buf.chunks_exact(2).enumerate() {
                let base = i * 4;
                out[base] = pixel[0];
                out[base + 1] = pixel[0];
                out[base + 2] = pixel[0];
                out[base + 3] = pixel[1];
            }
        }
        other => bail!("{}: unsupported PNG color type {other:?}", path.display()),
    }
    Ok(out)
}

fn validate_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 48
        || !id
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_' || c == b'-')
    {
        bail!("invalid id '{id}': use 1-48 lowercase ASCII letters, digits, _ or -");
    }
    Ok(())
}

fn parse_hex_color(s: &str) -> Result<[u8; 3]> {
    let raw = s
        .strip_prefix('#')
        .ok_or_else(|| anyhow!("expected #RRGGBB"))?;
    if raw.len() != 6 {
        bail!("expected #RRGGBB");
    }
    Ok([
        u8::from_str_radix(&raw[0..2], 16)?,
        u8::from_str_radix(&raw[2..4], 16)?,
        u8::from_str_radix(&raw[4..6], 16)?,
    ])
}

fn visit(
    id: &str,
    manifests: &BTreeMap<String, (Manifest, PathBuf)>,
    marks: &mut HashMap<String, u8>,
    order: &mut Vec<String>,
) -> Result<()> {
    match marks.get(id) {
        Some(1) => bail!("mod dependency cycle involving '{id}'"),
        Some(2) => return Ok(()),
        _ => {}
    }
    marks.insert(id.to_owned(), 1);
    let manifest = &manifests[id].0;
    for dep in &manifest.dependencies {
        if dep == "cubicvk" {
            continue;
        }
        if !manifests.contains_key(dep) {
            bail!("mod '{}' requires missing dependency '{dep}'", manifest.id);
        }
        visit(dep, manifests, marks, order)?;
    }
    marks.insert(id.to_owned(), 2);
    order.push(id.to_owned());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TEST: AtomicUsize = AtomicUsize::new(0);

    struct TestMods(PathBuf);
    impl TestMods {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!(
                "cubicvk-mod-tests-{}-{}",
                std::process::id(),
                NEXT_TEST.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn add(&self, id: &str, deps: &[&str], blocks: &str) {
            let dir = self.0.join(id);
            fs::create_dir_all(&dir).unwrap();
            fs::write(
                dir.join("manifest.json"),
                serde_json::json!({
                    "id": id, "title": id, "version": "1.0.0", "dependencies": deps
                })
                .to_string(),
            )
            .unwrap();
            fs::write(dir.join("blocks.json"), blocks).unwrap();
        }
    }
    impl Drop for TestMods {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn builtins_keep_the_original_numeric_ids() {
        let reg = BlockRegistry::builtin();
        assert_eq!(reg.id("cubicvk:glass"), Some(BlockId::Glass));
        assert_eq!(reg.hotbar.len(), 13);
        assert_eq!(reg.id("cubicvk:vertical_slab"), Some(BlockId::VerticalSlab));
        assert_eq!(reg.texture_layer_count(), 35);
        assert!(reg.is_opaque(BlockId::Stone));
        assert!(!reg.is_opaque(BlockId::Glass));
    }

    #[test]
    fn dependencies_load_before_dependents_in_stable_order() {
        let dir = TestMods::new();
        dir.add(
            "zinc",
            &["coremod"],
            r##"{"blocks":[{"id":"tile","name":"Zinc Tile","color":"#aabbcc"}]}"##,
        );
        dir.add(
            "coremod",
            &[],
            r##"{"blocks":[{"id":"tile","name":"Core Tile","color":"#eeeeee"}]}"##,
        );
        let reg = BlockRegistry::load_from_dir(&dir.0).unwrap();
        assert_eq!(reg.mods[0].id, "coremod");
        assert_eq!(reg.id("coremod:tile"), Some(BlockId(14)));
        assert_eq!(reg.id("zinc:tile"), Some(BlockId(15)));
        assert_eq!(reg.hotbar.len(), 15);
        assert_eq!(reg.texture_layer_count(), 37);
    }

    #[test]
    fn missing_dependency_and_cycle_fail_with_context() {
        let dir = TestMods::new();
        dir.add("broken", &["absent"], r#"{"blocks":[]}"#);
        assert!(BlockRegistry::load_from_dir(&dir.0)
            .err()
            .unwrap()
            .to_string()
            .contains("missing dependency"));
        fs::remove_dir_all(dir.0.join("broken")).unwrap();
        dir.add("first", &["second"], r#"{"blocks":[]}"#);
        dir.add("second", &["first"], r#"{"blocks":[]}"#);
        assert!(BlockRegistry::load_from_dir(&dir.0)
            .err()
            .unwrap()
            .to_string()
            .contains("cycle"));
    }

    #[test]
    fn connected_modded_glass_gets_sixteen_variant_layers() {
        let dir = TestMods::new();
        dir.add("windows", &[], r##"{"blocks":[{"id":"smoke","name":"Smoke Glass","color":"#607a99","transparent":true,"connect_group":"windows:smoke"}]}"##);
        let reg = BlockRegistry::load_from_dir(&dir.0).unwrap();
        let id = reg.id("windows:smoke").unwrap();
        assert_eq!(reg.get(id).connected_start, Some(36));
        assert_eq!(reg.texture_layer_count(), 52);
        assert!(reg.connects(id, id));
        assert!(!reg.connects(id, BlockId::Glass));
    }

    #[test]
    fn included_copperworks_mod_loads_and_extends_hotbar() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("mods");
        let reg = BlockRegistry::load_from_dir(&path).unwrap();
        assert_eq!(reg.mods.len(), 1);
        assert_eq!(reg.hotbar.len(), 15);
        assert_eq!(reg.id("copperworks:copper_bricks"), Some(BlockId(14)));
        let glass = reg.id("copperworks:smoked_glass").unwrap();
        assert!(reg.get(glass).transparent);
        assert!(reg.connects(glass, glass));
        assert!(!reg.connects(glass, BlockId::Glass));
    }

    #[test]
    fn non_solid_mod_block_still_gets_mesh_and_raycast_target() {
        use crate::world::chunk::CubicChunk;
        use crate::world::mesher::mesh_cubic_chunk;
        use crate::world::raycast::raycast_voxel;
        use glam::{IVec3, Vec3};

        let dir = TestMods::new();
        dir.add(
            "decor",
            &[],
            r##"{"blocks":[{"id":"screen","name":"Screen","color":"#55ffcc","solid":false}]}"##,
        );
        let reg = BlockRegistry::load_from_dir(&dir.0).unwrap();
        let id = reg.id("decor:screen").unwrap();
        assert!(!reg.is_solid(id));
        let mut chunk = CubicChunk::new_flat(IVec3::new(0, 2, 0));
        chunk.set(5, 5, 5, id, 0, &reg);
        assert!(!chunk.is_empty());
        assert_eq!(
            mesh_cubic_chunk(&reg, &chunk, |_| BlockId::Air, |_| false)
                .opaque_indices
                .len(),
            36
        );
        let hit = raycast_voxel(
            Vec3::new(5.5, 37.5, 8.5),
            Vec3::new(0.0, 0.0, -1.0),
            8.0,
            &reg,
            |pos| {
                if pos == IVec3::new(5, 37, 5) {
                    (id, 0)
                } else {
                    (BlockId::Air, 0)
                }
            },
        );
        assert_eq!(hit.unwrap().block_id, id);
    }

    /// Write a solid-colour 16x16 (or WxH) RGBA PNG for texture tests.
    fn write_png(path: &Path, w: u32, h: u32, rgba: [u8; 4]) {
        use std::io::BufWriter;
        let file = fs::File::create(path).unwrap();
        let mut encoder = png::Encoder::new(BufWriter::new(file), w, h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for px in pixels.chunks_exact_mut(4) {
            px.copy_from_slice(&rgba);
        }
        writer.write_image_data(&pixels).unwrap();
    }

    #[test]
    fn mod_texture_file_replaces_the_flat_color_and_enters_content_hash() {
        let textured = TestMods::new();
        textured.add(
            "pixelart",
            &[],
            r##"{"blocks":[{"id":"neon","name":"Neon","color":"#ff00ff","texture":"neon.png"}]}"##,
        );
        write_png(
            &textured.0.join("pixelart/neon.png"),
            16,
            16,
            [255, 0, 255, 255],
        );
        let reg = BlockRegistry::load_from_dir(&textured.0).unwrap();
        let id = reg.id("pixelart:neon").unwrap();
        let tex = reg
            .get(id)
            .texture_rgba
            .as_ref()
            .expect("texture file must be decoded");
        assert_eq!(&tex[..4], &[255, 0, 255, 255][..]);
        assert_eq!(&tex[1020..], &[255, 0, 255, 255][..]);

        // The same block without its file must hash differently: peers with different
        // texture files get rejected at the handshake.
        let plain = TestMods::new();
        plain.add(
            "pixelart",
            &[],
            r##"{"blocks":[{"id":"neon","name":"Neon","color":"#ff00ff"}]}"##,
        );
        let reg2 = BlockRegistry::load_from_dir(&plain.0).unwrap();
        assert_ne!(
            reg.content_hash(),
            reg2.content_hash(),
            "texture bytes must feed the content hash"
        );
    }

    #[test]
    fn mod_blocks_can_declare_slab_and_stairs_shapes() {
        let dir = TestMods::new();
        dir.add(
            "shapes",
            &[],
            r##"{"blocks":[
                {"id":"pavement","name":"Pavement","color":"#8a8f99","shape":"slab"},
                {"id":"step","name":"Step","color":"#b06a3c","shape":"stairs"}
            ]}"##,
        );
        let reg = BlockRegistry::load_from_dir(&dir.0).unwrap();
        assert_eq!(
            reg.get(reg.id("shapes:pavement").unwrap()).shape,
            BlockShape::Slab
        );
        assert_eq!(
            reg.get(reg.id("shapes:step").unwrap()).shape,
            BlockShape::Stairs
        );
        // A cube stays the default when no shape key is present.
        assert_eq!(
            reg.get(reg.id("cubicvk:grass").unwrap()).shape,
            BlockShape::Cube
        );
    }

    #[test]
    fn connected_glass_may_not_use_a_non_cube_shape() {
        let dir = TestMods::new();
        dir.add(
            "shapes",
            &[],
            r##"{"blocks":[{"id":"pane","name":"Pane","color":"#99d9ff","transparent":true,
                "shape":"slab","connect_group":"shapes:pane"}]}"##,
        );
        let err = format!("{:#}", BlockRegistry::load_from_dir(&dir.0).err().unwrap());
        assert!(
            err.contains("connect_group requires a cube shape"),
            "unexpected: {err}"
        );
    }

    #[test]
    fn texture_files_must_be_plain_16x16_pngs_inside_the_mod() {
        let dir = TestMods::new();
        dir.add(
            "badtex",
            &[],
            r##"{"blocks":[{"id":"t","name":"T","color":"#ffffff","texture":"../evil.png"}]}"##,
        );
        let err = format!("{:#}", BlockRegistry::load_from_dir(&dir.0).err().unwrap());
        assert!(err.contains("plain .png file name"), "unexpected: {err}");

        dir.add(
            "badtex",
            &[],
            r##"{"blocks":[{"id":"t","name":"T","color":"#ffffff","texture":"big.png"}]}"##,
        );
        write_png(&dir.0.join("badtex/big.png"), 32, 32, [1, 2, 3, 4]);
        let err = format!("{:#}", BlockRegistry::load_from_dir(&dir.0).err().unwrap());
        assert!(err.contains("must be 16x16"), "unexpected: {err}");
    }

    #[test]
    fn invalid_color_and_id_report_the_offending_block() {
        let dir = TestMods::new();
        dir.add(
            "sample",
            &[],
            r##"{"blocks":[{"id":"bad","name":"Bad","color":"blue"}]}"##,
        );
        assert!(BlockRegistry::load_from_dir(&dir.0)
            .err()
            .unwrap()
            .to_string()
            .contains("sample:bad"));
        fs::write(
            dir.0.join("sample/blocks.json"),
            r##"{"blocks":[{"id":"BAD","name":"Bad","color":"#ff0000"}]}"##,
        )
        .unwrap();
        assert!(BlockRegistry::load_from_dir(&dir.0)
            .err()
            .unwrap()
            .to_string()
            .contains("invalid id"));
    }
}
