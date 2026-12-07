//! Deterministic data stage: core prototypes first, then namespaced mod prototypes in
//! dependency order. Only this module reads mod files; simulation and rendering consume
//! the immutable registry after startup, without embedding mod-specific branches.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde::Deserialize;

use crate::world::block::BlockId;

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

type ComposedTextureKey = (
    String,
    String,
    Option<[u8; 3]>,
    Option<String>,
    Option<[u8; 3]>,
);

pub struct BlockRegistry {
    prototypes: Vec<BlockPrototype>,
    by_key: HashMap<String, BlockId>,
    pub hotbar: Vec<BlockId>,
    pub mods: Vec<LoadedMod>,
    base_loaded: bool,
    texture_layers: u32,
    /// Decoded 16x16 file pixels per texture layer; a file shared by several
    /// faces (or blocks) lives on one layer and appears here once.
    pub layer_pixels: HashMap<u32, Box<[u8; 1024]>>,
    /// First-use allocation of a texture file to a layer: `<scope>/<file>`.
    file_layers: HashMap<String, u32>,
    composed_layers: HashMap<ComposedTextureKey, u32>,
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
    /// Exact hotbar order contributed by this file. The base mod uses it to
    /// keep the classic slot order, which differs from id order (vertical
    /// slab sits before stairs in the hotbar, after it in ids).
    #[serde(default)]
    hotbar: Option<Vec<String>>,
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
    /// becomes the texture of every face that has no face-specific file below.
    #[serde(default)]
    texture: Option<String>,
    /// Per-face overrides for blocks whose faces differ (grass, log). Each is a
    /// plain file name in the mod folder, like `texture`.
    #[serde(default)]
    texture_top: Option<String>,
    #[serde(default)]
    texture_side: Option<String>,
    #[serde(default)]
    texture_bottom: Option<String>,
    /// Optional multiplicative tints and alpha overlays, independently per face.
    #[serde(default)]
    texture_tint_top: Option<String>,
    #[serde(default)]
    texture_tint_side: Option<String>,
    #[serde(default)]
    texture_tint_bottom: Option<String>,
    #[serde(default)]
    texture_overlay_top: Option<String>,
    #[serde(default)]
    texture_overlay_side: Option<String>,
    #[serde(default)]
    texture_overlay_bottom: Option<String>,
    #[serde(default)]
    texture_overlay_tint_top: Option<String>,
    #[serde(default)]
    texture_overlay_tint_side: Option<String>,
    #[serde(default)]
    texture_overlay_tint_bottom: Option<String>,
    /// Stores the log axis in `data` (0 = vertical, 1 = along X, 2 = along Z).
    #[serde(default)]
    oriented: bool,
    /// Geometry: full cube (default), half-height slab, or stairs. The engine picks
    /// which half / which way the block faces when it is placed.
    #[serde(default)]
    shape: BlockShape,
}

impl BlockRegistry {
    /// Engine-side air plus nothing else: the starting point for a registry
    /// that loads every block from disk (the shipped game with `mods/cubicvk`).
    fn air_only() -> Self {
        let mut registry = Self {
            prototypes: Vec::new(),
            by_key: HashMap::new(),
            hotbar: Vec::new(),
            mods: Vec::new(),
            base_loaded: false,
            texture_layers: 0,
            layer_pixels: HashMap::new(),
            file_layers: HashMap::new(),
            composed_layers: HashMap::new(),
        };
        let id = BlockId::Air;
        registry.by_key.insert("cubicvk:air".to_owned(), id);
        registry.prototypes.push(BlockPrototype {
            id,
            key: "cubicvk:air".to_owned(),
            name: "Air".to_owned(),
            solid: false,
            transparent: true,
            emissive: false,
            color: [0, 0, 0],
            layers: [0, 0, 0],
            connected_start: None,
            connect_group: None,
            shape: BlockShape::Cube,
            oriented: false,
            mod_owned: false,
        });
        debug_assert_eq!(registry.id("cubicvk:air"), Some(BlockId::Air));
        registry
    }

    /// Load the shipped base mod from disk for tests, without any compiled-in assets.
    #[cfg(test)]
    pub fn builtin() -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("mods/cubicvk");
        let text = fs::read_to_string(path.join("manifest.json")).expect("base manifest");
        let manifest: Manifest = serde_json::from_str(&text).expect("base manifest JSON");
        let mut registry = Self::air_only();
        registry
            .load_one("cubicvk", &manifest, &path)
            .expect("base mod");
        registry
    }

    /// Worlds require the base mod, which owns the engine's terrain block IDs.
    pub fn has_base_mod(&self) -> bool {
        self.base_loaded
    }

    /// Load each directory in `mods/` (manifest.json + blocks.json) in deterministic
    /// dependency order. Fail clearly on invalid content rather than silently dropping it.
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        if !dir.exists() {
            return Ok(Self::air_only());
        }
        if !dir.is_dir() {
            bail!("mods path {} is not a directory", dir.display());
        }
        // Without the base mod no worlds (or dependent mods) can be loaded.
        // Keep the menu available with an air-only registry instead.
        if !dir.join("cubicvk").exists() {
            return Ok(Self::air_only());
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
            // The 'cubicvk' folder is the shipped base mod - its namespace is
            // its own; a folder name still has to match the manifest id, so at
            // most one mod can ever claim it.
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

        // The engine's terrain and save format still rely on these stable IDs.
        let mut registry = Self::air_only();
        let (manifest, path) = manifests
            .remove("cubicvk")
            .ok_or_else(|| anyhow!("missing base mod cubicvk"))?;
        registry.load_one("cubicvk", &manifest, &path)?;
        for (index, name) in [
            "grass",
            "dirt",
            "stone",
            "cobble",
            "log",
            "planks",
            "brick",
            "glass",
            "lamp",
            "slab",
            "stairs",
            "door",
            "vertical_slab",
        ]
        .iter()
        .enumerate()
        {
            ensure!(registry.id(&format!("cubicvk:{name}")) == Some(BlockId((index + 1) as u16)),
                "base mod cubicvk: expected {name} at block ID {}; restore the required block order", index + 1);
        }
        let mut marks = HashMap::<String, u8>::new();
        let mut order = Vec::new();
        for id in manifests.keys() {
            visit(id, &manifests, &mut marks, &mut order)?;
        }
        for id in order {
            let (manifest, path) = &manifests[&id];
            registry.load_one(&id, manifest, path)?;
        }
        Ok(registry)
    }

    /// Parse one mod folder's blocks.json into the registry and record it.
    fn load_one(&mut self, id: &str, manifest: &Manifest, path: &Path) -> Result<()> {
        let block_path = path.join("blocks.json");
        let text = fs::read_to_string(&block_path)
            .with_context(|| format!("expected {}", block_path.display()))?;
        let data: BlockFile = serde_json::from_str(&text)
            .with_context(|| format!("parsing {}", block_path.display()))?;
        let scope = path.display().to_string();
        let load_png = |rel: &str| load_texture_rgba(&path.join(rel));
        let block_count = self.apply_block_file(id, data, &scope, &load_png)?;
        if id == "cubicvk" {
            self.base_loaded = true;
        }
        self.mods.push(LoadedMod {
            id: id.to_owned(),
            title: manifest.title.clone(),
            version: manifest.version.clone(),
            block_count,
        });
        Ok(())
    }

    /// Register every block of one blocks.json, then install its explicit
    /// hotbar order (if the file provides one).
    fn apply_block_file(
        &mut self,
        namespace: &str,
        data: BlockFile,
        scope: &str,
        load_png: &dyn Fn(&str) -> Result<Box<[u8; 1024]>>,
    ) -> Result<usize> {
        let block_count = data.blocks.len();
        for block in data.blocks {
            self.register_mod_block(namespace, block, scope, load_png)?;
        }
        if let Some(order) = data.hotbar {
            let mut ids = Vec::with_capacity(order.len());
            for key in &order {
                let full = format!("{namespace}:{key}");
                let Some(&id) = self.by_key.get(&full) else {
                    bail!("{namespace}: hotbar lists unknown block '{key}'");
                };
                if ids.contains(&id) {
                    bail!("{namespace}: hotbar lists '{key}' twice");
                }
                ids.push(id);
            }
            self.hotbar = ids;
        }
        Ok(block_count)
    }

    fn register_mod_block(
        &mut self,
        namespace: &str,
        spec: BlockSpec,
        scope: &str,
        load_png: &dyn Fn(&str) -> Result<Box<[u8; 1024]>>,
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
        let top = spec.texture_top.as_ref().or(spec.texture.as_ref());
        let bottom = spec.texture_bottom.as_ref().or(spec.texture.as_ref());
        let side = spec.texture_side.as_ref().or(spec.texture.as_ref());
        for rel in [
            top,
            bottom,
            side,
            spec.texture_overlay_top.as_ref(),
            spec.texture_overlay_bottom.as_ref(),
            spec.texture_overlay_side.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            if rel.is_empty()
                || rel.contains('/')
                || rel.contains('\\')
                || rel.contains("..")
                || !rel.ends_with(".png")
            {
                bail!("{key}: texture must be a plain .png file name inside the mod folder");
            }
        }
        if self.prototypes.len() > u16::MAX as usize {
            bail!("too many block prototypes (u16 ID limit)");
        }

        let parse_tint = |value: &Option<String>| -> Result<Option<[u8; 3]>> {
            value
                .as_ref()
                .map(|s| {
                    parse_hex_color(s).with_context(|| format!("{key}: invalid texture tint '{s}'"))
                })
                .transpose()
        };
        let tints = [
            parse_tint(&spec.texture_tint_top)?,
            parse_tint(&spec.texture_tint_bottom)?,
            parse_tint(&spec.texture_tint_side)?,
        ];
        let overlays = [
            spec.texture_overlay_top.as_ref(),
            spec.texture_overlay_bottom.as_ref(),
            spec.texture_overlay_side.as_ref(),
        ];
        let overlay_tints = [
            parse_tint(&spec.texture_overlay_tint_top)?,
            parse_tint(&spec.texture_overlay_tint_bottom)?,
            parse_tint(&spec.texture_overlay_tint_side)?,
        ];
        for (slot, base) in [top, bottom, side].into_iter().enumerate() {
            if base.is_none()
                && (tints[slot].is_some()
                    || overlays[slot].is_some()
                    || overlay_tints[slot].is_some())
            {
                bail!("{key}: texture tint or overlay requires a base texture on that face");
            }
            if overlay_tints[slot].is_some() && overlays[slot].is_none() {
                bail!("{key}: overlay tint requires an overlay on that face");
            }
        }
        if spec.connect_group.is_some()
            && (tints.iter().any(Option::is_some) || overlays.iter().any(Option::is_some))
        {
            bail!("{key}: texture tints and overlays are not supported with connect_group");
        }

        // Faces resolve top -> side -> bottom, each falling back to the
        // single `texture`. Files are allocated in top, side, bottom order so
        // the classic layer numbering survives (grass top = 0, glass = 9).
        let mut layers = [self.texture_layers; 3]; // [top, bottom, side]
        let mut flat_needed = false;
        for (slot, rel) in [(0usize, top), (2, side), (1, bottom)] {
            match rel {
                Some(file) => {
                    layers[slot] = if tints[slot].is_some() || overlays[slot].is_some() {
                        self.composed_face_layer(
                            scope,
                            file,
                            tints[slot],
                            overlays[slot].map(String::as_str),
                            overlay_tints[slot],
                            load_png,
                        )?
                    } else {
                        self.face_layer(scope, file, load_png)?
                    }
                }
                None => flat_needed = true,
            }
        }
        if top.is_none() && side.is_none() && bottom.is_none() {
            // No files at all: one flat-colour layer shared by every face.
            let layer = self.alloc_layer()?;
            layers = [layer; 3];
        } else if flat_needed {
            // A few faces have files, the rest render the flat colour.
            let layer = self.alloc_layer()?;
            for (slot, rel) in [(0usize, top), (2, side), (1, bottom)] {
                if rel.is_none() {
                    layers[slot] = layer;
                }
            }
        }

        let connected_start = if spec.connect_group.is_some() {
            let start = self.alloc_layers(16)?;
            Some(start)
        } else {
            None
        };

        let id = BlockId(self.prototypes.len() as u16);
        let color = parse_hex_color(&spec.color)
            .with_context(|| format!("{key}: invalid color '{}'", spec.color))?;
        self.prototypes.push(BlockPrototype {
            id,
            key: key.clone(),
            name: spec.name,
            solid: spec.solid,
            transparent: spec.transparent,
            emissive: spec.emissive,
            color,
            layers,
            connected_start,
            connect_group: spec.connect_group,
            shape: spec.shape,
            oriented: spec.oriented,
            mod_owned: true,
        });
        self.by_key.insert(key, id);
        if spec.hotbar {
            self.hotbar.push(id);
        }
        Ok(())
    }

    /// Reserve `count` consecutive texture layers, starting at the end.
    fn alloc_layers(&mut self, count: u32) -> Result<u32> {
        let start = self.texture_layers;
        if start + count > MAX_TEXTURE_LAYERS {
            bail!("texture array exceeds {MAX_TEXTURE_LAYERS} layers");
        }
        self.texture_layers += count;
        Ok(start)
    }

    fn alloc_layer(&mut self) -> Result<u32> {
        self.alloc_layers(1)
    }

    /// A texture file's layer: shared by every face and block that names the
    /// same file inside the same scope, decoded once on first use.
    fn face_layer(
        &mut self,
        scope: &str,
        rel: &str,
        load_png: &dyn Fn(&str) -> Result<Box<[u8; 1024]>>,
    ) -> Result<u32> {
        let file_key = format!("{scope}/{rel}");
        if let Some(&layer) = self.file_layers.get(&file_key) {
            return Ok(layer);
        }
        let layer = self.alloc_layer()?;
        let pixels = load_png(rel).with_context(|| format!("loading texture '{rel}'"))?;
        self.file_layers.insert(file_key, layer);
        self.layer_pixels.insert(layer, pixels);
        Ok(layer)
    }

    /// Bake a face once at load time. This keeps world, inventory and hand rendering
    /// on the same single-layer path and avoids z-fighting between coplanar quads.
    fn composed_face_layer(
        &mut self,
        scope: &str,
        base: &str,
        tint: Option<[u8; 3]>,
        overlay: Option<&str>,
        overlay_tint: Option<[u8; 3]>,
        load_png: &dyn Fn(&str) -> Result<Box<[u8; 1024]>>,
    ) -> Result<u32> {
        let key = (
            scope.to_owned(),
            base.to_owned(),
            tint,
            overlay.map(str::to_owned),
            overlay_tint,
        );
        if let Some(&layer) = self.composed_layers.get(&key) {
            return Ok(layer);
        }
        let mut pixels = load_png(base).with_context(|| format!("loading texture '{base}'"))?;
        if let Some(tint) = tint {
            tint_pixels(&mut pixels, tint);
        }
        if let Some(file) = overlay {
            let mut over =
                load_png(file).with_context(|| format!("loading texture overlay '{file}'"))?;
            if let Some(tint) = overlay_tint {
                tint_pixels(&mut over, tint);
            }
            composite_over(&mut pixels, &over);
        }
        let layer = self.alloc_layer()?;
        self.composed_layers.insert(key, layer);
        self.layer_pixels.insert(layer, pixels);
        Ok(layer)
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
            for &layer in &proto.layers {
                match self.layer_pixels.get(&layer) {
                    Some(pixels) => {
                        feed(&[1]);
                        feed(&pixels[..]);
                    }
                    None => feed(&[0]),
                }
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

/// Multiply RGB by a tint, leaving alpha unchanged.
fn tint_pixels(pixels: &mut [u8; 1024], tint: [u8; 3]) {
    for pixel in pixels.chunks_exact_mut(4) {
        for c in 0..3 {
            pixel[c] = ((u32::from(pixel[c]) * u32::from(tint[c]) + 127) / 255) as u8;
        }
    }
}

/// Straight-alpha source-over composition, including translucent base textures.
fn composite_over(base: &mut [u8; 1024], overlay: &[u8; 1024]) {
    for (dst, src) in base.chunks_exact_mut(4).zip(overlay.chunks_exact(4)) {
        let sa = u32::from(src[3]);
        let da = u32::from(dst[3]);
        let alpha = sa * 255 + da * (255 - sa);
        if alpha == 0 {
            dst.copy_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        for c in 0..3 {
            let value = u32::from(src[c]) * sa * 255 + u32::from(dst[c]) * da * (255 - sa);
            dst[c] = ((value + alpha / 2) / alpha) as u8;
        }
        dst[3] = ((alpha + 127) / 255) as u8;
    }
}

/// Decode a mod-supplied texture file to RGBA8 pixels, scaled-nearest to exactly 16x16
/// (larger images are rejected so authors control their pixel art).
fn load_texture_rgba(path: &Path) -> Result<Box<[u8; 1024]>> {
    let file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    decode_texture_png(std::io::BufReader::new(file), &path.display().to_string())
}

/// Decode one 16x16 mod/base texture PNG into RGBA8, whatever its colour type.
fn decode_texture_png<R: std::io::Read>(source: R, label: &str) -> Result<Box<[u8; 1024]>> {
    let mut decoder = png::Decoder::new(source);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .with_context(|| format!("parsing {label}"))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .with_context(|| format!("reading {label}"))?;
    ensure!(
        info.width == 16 && info.height == 16,
        "{label}: texture must be 16x16, got {}x{}",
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
        other => bail!("{label}: unsupported PNG color type {other:?}"),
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
    if raw.len() != 6 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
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
            let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("mods/cubicvk");
            let target = dir.join("cubicvk");
            fs::create_dir_all(&target).unwrap();
            for entry in fs::read_dir(base).unwrap() {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_file() {
                    fs::copy(entry.path(), target.join(entry.file_name())).unwrap();
                }
            }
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
    fn missing_base_mod_leaves_air_only_and_no_hotbar() {
        let dir = TestMods::new();
        fs::remove_dir_all(dir.0.join("cubicvk")).unwrap();
        let reg = BlockRegistry::load_from_dir(&dir.0).unwrap();
        assert!(!reg.has_base_mod());
        assert!(reg.hotbar.is_empty());
        assert_eq!(reg.id("cubicvk:air"), Some(BlockId::Air));
        assert_eq!(reg.id("cubicvk:grass"), None);
        assert!(!BlockRegistry::load_from_dir(&dir.0.join("missing"))
            .unwrap()
            .has_base_mod());
    }

    #[test]
    fn base_texture_names_are_read_from_json_at_runtime() {
        let dir = TestMods::new();
        let base = dir.0.join("cubicvk");
        let path = base.join("blocks.json");
        let mut json: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let grass = json["blocks"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|block| block["id"] == "grass")
            .unwrap();
        for (field, new) in [
            ("texture_top", "renamed_top.png"),
            ("texture_side", "renamed_side.png"),
            ("texture_overlay_side", "renamed_overlay.png"),
        ] {
            let old = grass[field].as_str().unwrap();
            fs::rename(base.join(old), base.join(new)).unwrap();
            grass[field] = new.into();
        }
        fs::write(path, serde_json::to_vec(&json).unwrap()).unwrap();
        let reg = BlockRegistry::load_from_dir(&dir.0).unwrap();
        assert!(reg.has_base_mod());
        assert!(reg
            .layer_pixels
            .contains_key(&reg.get(BlockId::Grass).layers[0]));
        assert!(reg
            .layer_pixels
            .contains_key(&reg.get(BlockId::Grass).layers[2]));
    }

    #[test]
    fn missing_base_leaves_menu_world_empty() {
        use std::sync::Arc;
        let dir = TestMods::new();
        fs::remove_dir_all(dir.0.join("cubicvk")).unwrap();
        let reg = Arc::new(BlockRegistry::load_from_dir(&dir.0).unwrap());
        let mut world = crate::world::CubicWorld::new(true, Arc::clone(&reg));
        assert!(world.chunks.is_empty());
        assert_eq!(world.get_block(glam::IVec3::new(0, -100, 0)), BlockId::Air);
        world.stream_around(glam::Vec3::ZERO);
        assert!(world.chunks.is_empty());
        let mut player = crate::player::Player::new();
        assert_eq!(player.selected_block(&reg), BlockId::Air);
        player.select_scroll(1, &reg);
    }

    #[test]
    fn builtins_keep_the_original_numeric_ids() {
        let reg = BlockRegistry::builtin();
        assert_eq!(reg.id("cubicvk:glass"), Some(BlockId::Glass));
        assert_eq!(reg.hotbar.len(), 13);
        assert_eq!(reg.id("cubicvk:vertical_slab"), Some(BlockId::VerticalSlab));
        // 11 unique texture files + 16 connected-glass variants.
        assert_eq!(reg.texture_layer_count(), 27);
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
        assert_eq!(reg.mods[1].id, "coremod");
        assert_eq!(reg.id("coremod:tile"), Some(BlockId(14)));
        assert_eq!(reg.id("zinc:tile"), Some(BlockId(15)));
        assert_eq!(reg.hotbar.len(), 15);
        // 27 base layers + one flat layer per extra block.
        assert_eq!(reg.texture_layer_count(), 29);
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
        // The base mod holds 27 layers; the block's own face is 27,
        // its 16 variants follow at 28.
        assert_eq!(reg.get(id).connected_start, Some(28));
        assert_eq!(reg.texture_layer_count(), 44);
        assert!(reg.connects(id, id));
        assert!(!reg.connects(id, BlockId::Glass));
    }

    #[test]
    fn included_copperworks_mod_loads_and_extends_hotbar() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("mods");
        let reg = BlockRegistry::load_from_dir(&path).unwrap();
        // The shipped mods/ folder carries the base mod itself.
        assert_eq!(reg.mods.len(), 2);
        assert_eq!(reg.mods[0].id, "cubicvk");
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
        let layer = reg.get(id).layers[0];
        let tex = reg
            .layer_pixels
            .get(&layer)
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
    fn grass_composition_matches_embedded_and_disk_assets() {
        let disk =
            BlockRegistry::load_from_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("mods"))
                .unwrap();
        let embedded = BlockRegistry::builtin();
        let grass = disk.get(BlockId::Grass);
        let built = embedded.get(BlockId::Grass);
        for slot in 0..3 {
            assert_eq!(
                disk.layer_pixels[&grass.layers[slot]],
                embedded.layer_pixels[&built.layers[slot]]
            );
        }
        let json = fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("mods/cubicvk/blocks.json"),
        )
        .unwrap();
        let file: BlockFile = serde_json::from_str(&json).unwrap();
        let spec = file
            .blocks
            .iter()
            .find(|block| block.id == "grass")
            .unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("mods/cubicvk");
        let mut top = load_texture_rgba(&path.join(spec.texture_top.as_ref().unwrap())).unwrap();
        tint_pixels(
            &mut top,
            parse_hex_color(spec.texture_tint_top.as_ref().unwrap()).unwrap(),
        );
        assert_eq!(disk.layer_pixels[&grass.layers[0]], top);
        let mut side = load_texture_rgba(&path.join(spec.texture_side.as_ref().unwrap())).unwrap();
        let mut overlay =
            load_texture_rgba(&path.join(spec.texture_overlay_side.as_ref().unwrap())).unwrap();
        tint_pixels(
            &mut overlay,
            parse_hex_color(spec.texture_overlay_tint_side.as_ref().unwrap()).unwrap(),
        );
        composite_over(&mut side, &overlay);
        assert_eq!(disk.layer_pixels[&grass.layers[2]], side);
        assert_eq!(
            disk.layer_pixels[&grass.layers[1]],
            load_texture_rgba(&path.join(spec.texture_bottom.as_ref().unwrap())).unwrap()
        );
    }

    #[test]
    fn alpha_overlay_and_tint_are_composed_without_mutating_shared_base() {
        let dir = TestMods::new();
        dir.add("layers", &[], r##"{"blocks":[
            {"id":"a","name":"A","color":"#ffffff","texture":"base.png",
             "texture_tint_top":"#80ff40", "texture_overlay_side":"overlay.png", "texture_overlay_tint_side":"#ff8000"},
            {"id":"b","name":"B","color":"#ffffff","texture":"base.png",
             "texture_overlay_side":"overlay.png", "texture_overlay_tint_side":"#ff8000"}
        ]}"##);
        write_png(&dir.0.join("layers/base.png"), 16, 16, [100, 200, 50, 255]);
        write_png(
            &dir.0.join("layers/overlay.png"),
            16,
            16,
            [200, 100, 50, 128],
        );
        let reg = BlockRegistry::load_from_dir(&dir.0).unwrap();
        let a = reg.get(reg.id("layers:a").unwrap());
        let b = reg.get(reg.id("layers:b").unwrap());
        assert_eq!(&reg.layer_pixels[&a.layers[0]][..4], &[50, 200, 13, 255]);
        assert_eq!(&reg.layer_pixels[&a.layers[1]][..4], &[100, 200, 50, 255]);
        assert_eq!(&reg.layer_pixels[&a.layers[2]][..4], &[150, 125, 25, 255]);
        assert_eq!(a.layers[2], b.layers[2]);
        assert_eq!(a.layers[1], b.layers[0]);
        let hash = reg.content_hash();
        write_png(
            &dir.0.join("layers/overlay.png"),
            16,
            16,
            [100, 100, 50, 128],
        );
        assert_ne!(
            hash,
            BlockRegistry::load_from_dir(&dir.0).unwrap().content_hash()
        );
    }

    #[test]
    fn overlay_validation_rejects_bad_inputs() {
        let dir = TestMods::new();
        for (fields, expected) in [
            (
                r##""texture_overlay_side":"../bad.png","texture":"base.png""##,
                "plain .png",
            ),
            (
                r##""texture_overlay_tint_side":"#ffffff","texture":"base.png""##,
                "overlay tint requires",
            ),
            (
                r##""texture_tint_top":"#ffffff""##,
                "requires a base texture",
            ),
            (
                r##""texture_tint_top":"#ééé","texture":"base.png""##,
                "invalid texture tint",
            ),
            (
                r##""texture_tint_top":"#ffffff","texture":"base.png","transparent":true,"connect_group":"layers:glass""##,
                "not supported with connect_group",
            ),
        ] {
            dir.add(
                "layers",
                &[],
                &format!(r##"{{"blocks":[{{"id":"a","name":"A","color":"#ffffff",{fields}}}]}}"##),
            );
            let err = format!("{:#}", BlockRegistry::load_from_dir(&dir.0).err().unwrap());
            assert!(err.contains(expected), "unexpected: {err}");
        }
    }

    #[test]
    fn source_over_handles_transparent_base() {
        let mut base = [0u8; 1024];
        let mut over = [0u8; 1024];
        base[..4].copy_from_slice(&[10, 20, 30, 128]);
        over[..4].copy_from_slice(&[210, 120, 30, 128]);
        composite_over(&mut base, &over);
        assert_eq!(&base[..4], &[144, 87, 30, 192]);
        assert_eq!(&base[4..8], &[0, 0, 0, 0]);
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
