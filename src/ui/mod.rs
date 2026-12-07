//! Small immediate-mode HUD drawn by one Vulkan draw call. No GUI framework, font atlas
//! or platform UI dependency: glyphs are packed 8x8 public-domain bitmaps. Block icons
//! in the hotbar sample the world's 16x16 texture array through the same descriptor set.
//!
//! Split into three layers so interfaces can grow past the built-in menus:
//! - [`paint`] — the drawing core ([`Painter`], [`UiFrame`], glyph text,
//!   block icons): geometry and hit-testing only, no layout policy.
//! - [`screens`] — the game's own menus and HUD, composed from painter
//!   calls; mod-defined screens plug in beside them later.
//! - this module — the shared model types ([`UiScreen`], [`UiAction`],
//!   [`UiModel`]) and the public [`build_ui`] entry point.

mod paint;
mod screens;

pub use paint::{HudVertex, UiFrame};
pub use screens::build_ui;
// Crate-internal plumbing the screens and their tests build on.
pub(crate) use paint::{Button, Painter, Rect};
#[cfg(test)]
pub(crate) use paint::{icon_faces, icon_project};

use crate::net::LanSession;
use crate::player::Player;
use crate::prototype::BlockRegistry;
use crate::world::raycast::RaycastHit;

const INK: [f32; 4] = [0.95, 0.97, 1.0, 1.0];
const MUTED: [f32; 4] = [0.63, 0.72, 0.83, 1.0];
const ORANGE: [f32; 4] = [1.0, 0.55, 0.22, 1.0];
const GREEN: [f32; 4] = [0.44, 0.88, 0.68, 1.0];
const PANEL: [f32; 4] = [0.035, 0.064, 0.11, 0.86];
const SOLID: [u32; 2] = [u32::MAX; 2];
/// `HudVertex::layer` value for flat colours and bitmap glyphs (anything not sampling
/// the block texture array).
pub const NO_TEXTURE: f32 = -1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiScreen {
    /// The hub over the panorama: singleplayer (world slots), join, settings, quit.
    MainMenu,
    Playing,
    Paused,
    /// Hosting controls (status, players, start/stop), one button away from the
    /// pause menu so ESC never lands here directly.
    Host,
    /// LAN server browser.
    Join,
    Mods,
    /// Unified settings: graphics sliders on top, the controls list below.
    Settings,
    /// Seven world slots; entering one loads or creates that world.
    Worlds,
}


#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UiAction {
    Resume,
    Reset,
    Quit,
    Mods,
    Back,
    ToggleGrid,
    SelectSlot(usize),
    /// LAN multiplayer: `Host` starts the server from the host tab, `OpenHost`
    /// only opens the tab (it never starts anything by itself).
    Host,
    OpenHost,
    Join,
    StopHost,
    Connect,
    Scan,
    SelectServer(usize),
    /// Open the world-slot list; `WorldSlot` enters slot 0-6.
    Singleplayer,
    WorldSlot(u8),
    /// Delete slot 0-6's save file; a second click on the same slot
    /// confirms (the label flips to SURE? while it is pending).
    DeleteSlot(u8),
    /// Leave the world back to the main menu (stops hosting / disconnects).
    ExitWorld,
    /// Open the unified settings screen.
    OpenSettings,
    /// Settings screen: toggles fire directly, sliders carry `SettingValue`.
    Setting(crate::settings::SettingKind),
    /// Settings screen: a slider click at ratio `t` across the track.
    SettingValue(crate::settings::SettingKind, f32),
}


/// Texture-array layers of the optional interface skins (`ui/panel.png`,
/// `ui/button.png`); `None` slots keep the flat fills.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UiLayerIds {
    pub panel: Option<f32>,
    pub button: Option<f32>,
}


pub struct UiModel<'a> {
    pub screen: UiScreen,
    /// Game version shown in the bottom-left corner of every screen.
    pub version: &'static str,
    pub player: &'a Player,
    pub registry: &'a BlockRegistry,
    pub target: Option<RaycastHit>,
    pub fps: u32,
    pub chunk_count: usize,
    pub gpu_chunks: usize,
    pub show_grid: bool,
    pub lan: &'a LanSession,
    /// Live graphics settings: the graphics screen edits these through
    /// `UiAction::Setting` / `SettingValue`.
    pub settings: &'a crate::settings::Settings,
    /// Interface texture layers (from the renderer), when the PNGs exist.
    pub ui_layers: Option<UiLayerIds>,
    /// Projected remote-player name tags: `(x, y, name)` in physical pixels.
    pub nametags: Vec<(f32, f32, String)>,
    /// Seven world-slot captions with a save-exists flag for the worlds
    /// screen ("NEW WORLD" / "SAVED ..." plus whether DELETE applies).
    pub world_slots: [(String, bool); 7],
    /// Slot waiting for a second DELETE click to confirm.
    pub delete_pending: Option<u8>,
}

