mod net;
mod player;
mod player_model;
mod prototype;
// Seeded world generation lands next; the deterministic generator is in
// place (and tested) now, so it stays unused-by-design until then.
#[allow(dead_code)]
mod rng;
mod settings;
mod ui;
mod vulkan;
mod world;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use glam::{IVec3, Vec3};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::net::protocol::{PlayerInfo, FLAG_MOVING};
use crate::net::{LanSession, LanState};
use crate::player::{Player, EYE_HEIGHT, REACH_DISTANCE};
use crate::player_model::{build_hand_mesh, build_player_mesh, lagged_body_yaw, skin_layers, Pose};
use crate::prototype::{BlockRegistry, BlockShape};
use crate::ui::{build_ui, UiAction, UiFrame, UiModel, UiScreen};
use crate::vulkan::texture::sun_layer;
use crate::vulkan::VulkanRenderer;
use crate::world::block::BlockId;
use crate::world::chunk::world_to_chunk;
use crate::world::mesher::{mesh_cubic_chunk, VoxelVertex};
use crate::world::raycast::{raycast_voxel, RaycastHit};
use crate::world::shape::{
    break_result, door_upper_pair, placement_for, representative_data, DOOR_OPEN, DOOR_UPPER,
};
use crate::world::CubicWorld;

/// Fixed simulation tick. Rendering runs at the display rate and interpolates between ticks.
const FIXED_DT: f32 = 1.0 / 60.0;
/// Per-frame CPU budget for background chunk meshing, so streaming never causes hitches.
const MESH_BUDGET_PER_FRAME: Duration = Duration::from_micros(3000);
/// Remote bodies only start turning once the head leads them by this much (15°).
const BODY_DEAD_ZONE: f32 = std::f32::consts::PI / 12.0;
/// Duration of the first-person hand swing after a break or place.
const HAND_SWING_TIME: f32 = 0.26;
/// Chunk render distance while the interface sits over the main-menu
/// panorama: the showcase world never needs more than this on screen.
const MENU_RADIUS_CAP: i32 = 8;
/// Duration of the remote arm-swing played when another player edits.
const REMOTE_SWING_TIME: f32 = 0.30;

struct App {
    // Declared BEFORE `window` so Vulkan destroys the swapchain & surface while the window is alive.
    renderer: Option<VulkanRenderer>,
    window: Option<Window>,
    registry: Arc<BlockRegistry>,
    world: CubicWorld,
    player: Player,
    /// Player position before the most recent fixed tick (start of the interpolation span).
    prev_pos: Vec3,
    keys: HashSet<KeyCode>,
    cursor_locked: bool,
    screen: UiScreen,
    cursor: Option<(f32, f32)>,
    hud: Option<UiFrame>,
    show_chunk_grid: bool,
    current_hit: Option<RaycastHit>,
    /// LAN session: not connected, hosting a listen server, joining, or connected as a client.
    lan: LanSession,
    /// Graphics settings: loaded at boot, saved on every change.
    settings: crate::settings::Settings,
    /// Screen ESC / Back returns to from a sub-screen (settings, mods, host
    /// panel, join browser, world list).
    ui_back: UiScreen,
    /// World slot (0-6) the on-screen local world came from; saved on exit.
    active_slot: Option<u8>,
    /// Angle of the slow camera orbit behind the main menu.
    panorama_yaw: f32,
    /// Pressed slider track: `(kind, physical left, physical width)` while the
    /// button is held, so the knob follows the cursor in divisions.
    slider_drag: Option<(crate::settings::SettingKind, f32, f32)>,
    /// World slot whose DELETE button waits for its confirming second click.
    pending_delete: Option<u8>,
    /// Seconds of simulated LAN time, drives the remote walk animation cycle.
    lan_time: f32,
    /// Remote players' body yaw; the head leads, the body follows past a dead zone.
    remote_body_yaw: HashMap<u8, f32>,
    /// Seconds left of the first-person hand swing (break/place feedback).
    hand_swing: f32,
    /// Remote player id -> seconds left of their interaction arm swing.
    remote_swing: HashMap<u8, f32>,
    last_frame: Instant,
    accum: f32,
    fps_frames: u32,
    fps_timer: f32,
    fps: u32,
}

impl App {
    fn new() -> Result<Self> {
        let mods_dir = BlockRegistry::discover_mods_dir();
        let registry = Arc::new(BlockRegistry::load_from_dir(&mods_dir)?);
        log::info!("Mods directory: {}", mods_dir.display());
        for info in &registry.mods {
            log::info!(
                "Loaded mod: {} v{} ({} blocks)",
                info.id,
                info.version,
                info.block_count
            );
        }
        if !registry.has_base_mod() {
            log::warn!(
                "Base mod missing: restore {}/cubicvk and restart",
                mods_dir.display()
            );
        }
        let player = Player::new();
        let settings = crate::settings::Settings::load();
        let mut world = CubicWorld::new(true, Arc::clone(&registry));
        world.set_horiz_radius(settings.render_distance);
        Ok(Self {
            renderer: None,
            window: None,
            world,
            registry,
            prev_pos: player.pos,
            player,
            keys: HashSet::new(),
            cursor_locked: false,
            screen: UiScreen::MainMenu,
            ui_back: UiScreen::MainMenu,
            cursor: None,
            hud: None,
            show_chunk_grid: false,
            current_hit: None,
            lan: LanSession::none(),
            settings,
            active_slot: None,
            panorama_yaw: 0.0,
            slider_drag: None,
            pending_delete: None,
            lan_time: 0.0,
            remote_body_yaw: HashMap::new(),
            hand_swing: 0.0,
            remote_swing: HashMap::new(),
            last_frame: Instant::now(),
            accum: 0.0,
            fps_frames: 0,
            fps_timer: 0.0,
            fps: 60,
        })
    }

    fn set_cursor_lock(&mut self, locked: bool) {
        let Some(window) = &self.window else { return };
        if locked {
            // Wayland/macOS support Locked; X11/Windows fall back to Confined.
            let ok = window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok();
            window.set_cursor_visible(!ok);
            self.cursor_locked = ok;
        } else {
            let _ = window.set_cursor_grab(CursorGrabMode::None);
            window.set_cursor_visible(true);
            self.cursor_locked = false;
            self.keys.clear();
        }
    }

    fn pause(&mut self) {
        self.screen = UiScreen::Paused;
        self.set_cursor_lock(false);
        self.prev_pos = self.player.pos;
    }

    fn resume_playing(&mut self) {
        self.screen = UiScreen::Playing;
        self.prev_pos = self.player.pos;
        self.last_frame = Instant::now();
        self.set_cursor_lock(true);
    }

    /// Stand the player on the generated surface of the current terrain
    /// (spawn heights differ per hill; flat worlds keep the old y = 1.01).
    fn respawn_on_surface(&mut self) {
        let x = self.player.pos.x.floor() as i32;
        let z = self.player.pos.z.floor() as i32;
        let top = self.world.surface_top(x, z);
        self.player.pos.y = top as f32 + 1.01;
    }

    fn ui_action(&mut self, action: UiAction, event_loop: &ActiveEventLoop) {
        // Any click other than DELETE drops a pending confirmation.
        if self.pending_delete.is_some() && !matches!(action, UiAction::DeleteSlot(_)) {
            self.pending_delete = None;
        }
        match action {
            UiAction::Resume => self.resume_playing(),
            UiAction::Reset => {
                self.reset_world();
                self.resume_playing();
            }
            UiAction::Quit => {
                // Leaving the app while hosting kicks every client first.
                self.save_before_quit();
                if self.lan.is_hosting() {
                    self.lan.stop_host();
                }
                event_loop.exit();
            }
            UiAction::Mods => self.open_sub(UiScreen::Mods),
            UiAction::Back => self.go_back(),
            UiAction::ToggleGrid => self.show_chunk_grid = !self.show_chunk_grid,
            UiAction::SelectSlot(slot) => {
                if slot < self.registry.hotbar.len() {
                    self.player.selected_slot = slot;
                }
            }
            // Main menu / world flow.
            UiAction::Singleplayer => {
                if self.registry.has_base_mod() {
                    self.open_sub(UiScreen::Worlds);
                } else {
                    self.lan.status =
                        "BASE MOD CUBICVK MISSING - RESTORE MODS/CUBICVK AND RESTART".to_owned();
                }
            }
            UiAction::WorldSlot(slot) => self.enter_world_slot(slot),
            UiAction::DeleteSlot(slot) => {
                if self.pending_delete == Some(slot) {
                    match std::fs::remove_file(world::save::slot_path(slot as usize)) {
                        Ok(()) => {
                            if self.active_slot == Some(slot) {
                                // Never resurrect a world the player just deleted.
                                self.active_slot = None;
                            }
                            self.lan.status = format!("SLOT {} DELETED", slot + 1);
                        }
                        Err(err) => self.lan.status = format!("DELETE FAILED: {err}"),
                    }
                    self.pending_delete = None;
                } else {
                    self.pending_delete = Some(slot);
                }
            }
            UiAction::ExitWorld => self.exit_world(),
            // LAN multiplayer: the pause-menu HOST button only opens the tab;
            // the tab's own button starts or stops the server.
            UiAction::OpenHost => self.open_sub(UiScreen::Host),
            UiAction::Host => {
                if !self.lan.is_hosting() {
                    if let Err(err) = self.lan.start_host() {
                        self.lan.status = format!("Host failed: {err:#}");
                    }
                }
            }
            UiAction::Join => {
                if !self.registry.has_base_mod() {
                    self.lan.status =
                        "BASE MOD CUBICVK MISSING - RESTORE MODS/CUBICVK AND RESTART".to_owned();
                    return;
                }
                if !matches!(self.lan.state, LanState::Joining { .. }) {
                    if let Err(err) = self.lan.start_join() {
                        self.lan.status = format!("Join failed: {err:#}");
                    }
                }
                self.open_sub(UiScreen::Join);
            }
            UiAction::StopHost => {
                self.lan.stop_host();
                // stop_host clears the status; report the result so the click
                // visibly does something.
                self.lan.status = "SERVER STOPPED".to_owned();
            }
            UiAction::Scan => {
                let _ = self.lan.scan();
            }
            UiAction::SelectServer(index) => self.lan.select_server(index),
            UiAction::Connect => {
                if !self.registry.has_base_mod() {
                    self.lan.status =
                        "BASE MOD CUBICVK MISSING - RESTORE MODS/CUBICVK AND RESTART".to_owned();
                    return;
                }
                match self
                    .lan
                    .connect_selected("PLAYER", &self.registry, &mut self.world)
                {
                    Ok(()) => {
                        self.active_slot = None;
                        self.respawn_on_surface();
                        self.resume_playing();
                    }
                    Err(err) => self.lan.status = format!("Connect failed: {err:#}"),
                }
            }
            UiAction::OpenSettings => self.open_sub(UiScreen::Settings),
            UiAction::Setting(kind) => {
                let old = self.settings.clone();
                match kind {
                    crate::settings::SettingKind::VSync => {
                        self.settings.apply_slider(kind, 0.0);
                    }
                    // Sliders only arrive as SettingValue with a real ratio.
                    crate::settings::SettingKind::RenderDistance
                    | crate::settings::SettingKind::MaxFps
                    | crate::settings::SettingKind::UiScale => {}
                }
                self.on_settings_changed(&old);
            }
            UiAction::SettingValue(kind, t) => {
                let old = self.settings.clone();
                self.settings.apply_slider(kind, t);
                self.on_settings_changed(&old);
            }
        }
    }

    /// True while the interface sits over the main-menu panorama (any
    /// sub-screen opened from the menu counts): the orbit camera runs and the
    /// chunk radius clamps to [`MENU_RADIUS_CAP`], so tweaking settings never
    /// drops you into the showcase world from the player's eyes.
    fn menu_camera(&self) -> bool {
        self.screen == UiScreen::MainMenu
            || (matches!(
                self.screen,
                UiScreen::Settings
                    | UiScreen::Mods
                    | UiScreen::Worlds
                    | UiScreen::Host
                    | UiScreen::Join
            ) && self.ui_back == UiScreen::MainMenu)
    }

    /// Render distance actually in force: menu screens clamp to 8 chunks.
    fn effective_radius(&self) -> i32 {
        if self.menu_camera() {
            self.settings.render_distance.min(MENU_RADIUS_CAP)
        } else {
            self.settings.render_distance
        }
    }

    /// Opens a sub-screen, remembering where Back / ESC returns to.
    fn open_sub(&mut self, target: UiScreen) {
        if !matches!(
            self.screen,
            UiScreen::Mods
                | UiScreen::Settings
                | UiScreen::Host
                | UiScreen::Join
                | UiScreen::Worlds
        ) {
            self.ui_back = self.screen;
        }
        self.screen = target;
        self.set_cursor_lock(false);
    }

    /// Returns from a sub-screen; leaving the join browser also drops it.
    fn go_back(&mut self) {
        if self.screen == UiScreen::Join && matches!(self.lan.state, LanState::Joining { .. }) {
            self.lan.disconnect();
        }
        self.pending_delete = None;
        self.screen = self.ui_back;
    }

    /// Exit world -> main menu: stops hosting (kicking clients) or disconnects
    /// as a client, and unlocks the cursor.
    fn exit_world(&mut self) {
        let was_client = matches!(self.lan.state, LanState::Playing { .. });
        if self.lan.is_hosting() {
            self.lan.stop_host();
        } else if !matches!(self.lan.state, LanState::None) {
            self.lan.disconnect();
        }
        // Local worlds autosave into their slot on the way out; a joined
        // host's world is not ours to write.
        if was_client {
            self.active_slot = None;
        } else {
            self.save_active_slot();
        }
        self.screen = UiScreen::MainMenu;
        self.set_cursor_lock(false);
        self.keys.clear();
    }

    /// Writes the active world into its slot file (no-op without a slot).
    fn save_active_slot(&mut self) {
        let Some(slot) = self.active_slot else {
            return;
        };
        let path = world::save::slot_path(slot as usize);
        match world::save::save_world_to_file(&self.world, &path) {
            Ok(chunks) => {
                self.lan.status = format!("SAVED SLOT {} ({chunks} CHUNKS)", slot + 1);
            }
            Err(err) => self.lan.status = format!("SAVE FAILED: {err}"),
        }
    }

    /// Quitting from inside a world saves it first (the menu path already
    /// saved on exit, and client worlds belong to the host).
    fn save_before_quit(&mut self) {
        if self.screen == UiScreen::MainMenu || matches!(self.lan.state, LanState::Playing { .. }) {
            return;
        }
        if self.active_slot.is_some() {
            self.save_active_slot();
        }
    }

    /// Enter world slot 0-6: load the saved file or start a fresh flat world.
    fn enter_world_slot(&mut self, slot: u8) {
        if !self.registry.has_base_mod() {
            self.lan.status =
                "BASE MOD CUBICVK MISSING - RESTORE MODS/CUBICVK AND RESTART".to_owned();
            return;
        }
        if slot as usize >= world::save::WORLD_SLOTS {
            return;
        }
        self.pending_delete = None;
        let path = world::save::slot_path(slot as usize);
        if path.exists() {
            match world::save::load_world_from_file(&mut self.world, &path) {
                Ok(stale) => {
                    // Old meshes go; every loaded chunk re-meshes through `dirty`.
                    if let Some(renderer) = &mut self.renderer {
                        for coord in &stale {
                            renderer.remove_chunk_mesh(*coord);
                        }
                    }
                }
                Err(err) => {
                    self.lan.status = format!("LOAD FAILED: {err}");
                    return;
                }
            }
            self.respawn_on_surface();
        } else {
            // An empty slot boots a brand-new world (seeded hills).
            self.reset_world();
        }
        self.active_slot = Some(slot);
        self.lan.status = String::new();
        self.resume_playing();
    }

    /// Applies a settings edit live and persists it.
    fn on_settings_changed(&mut self, old: &crate::settings::Settings) {
        if old.render_distance != self.settings.render_distance {
            self.world.set_horiz_radius(self.effective_radius());
        }
        let radius = self.effective_radius();
        if let Some(renderer) = &mut self.renderer {
            renderer.set_render_distance(radius);
            if crate::settings::Settings::vsync_changed(old, &self.settings) {
                renderer.set_vsync(self.settings.vsync);
            }
        }
        self.settings.save();
    }

    fn update_raycast(&mut self) {
        let world = &self.world;
        self.current_hit = raycast_voxel(
            self.player.eye_pos(),
            self.player.look_dir(),
            REACH_DISTANCE,
            &world.registry,
            |p| (world.get_block(p), world.get_data(p)),
        );
    }

    /// Meshes one dirty chunk and uploads it to the GPU.
    fn mesh_and_upload(&mut self, coord: IVec3) {
        let Some(renderer) = self.renderer.as_mut() else {
            self.world.dirty.remove(&coord);
            return;
        };
        // Chunks outside the render distance never reach the GPU: LAN edits can
        // create chunks far away, and those must not draw past the distance
        // slider. Anything already uploaded is dropped here too. The chunk
        // stays dirty so it re-meshes as soon as the player comes closer.
        let center = world_to_chunk(self.player.pos.floor().as_ivec3());
        if !self.world.in_render_range(coord, center) {
            renderer.remove_chunk_mesh(coord);
            return;
        }
        self.world.dirty.remove(&coord);
        let Some(chunk) = self.world.chunks.get(&coord) else {
            renderer.remove_chunk_mesh(coord);
            return;
        };
        let world = &self.world;
        let mesh = mesh_cubic_chunk(
            &self.registry,
            chunk,
            |p| world.get_block(p),
            |n| world.is_chunk_fully_opaque(n),
        );
        if let Some(chunk) = self.world.chunks.get_mut(&coord) {
            chunk.dirty = false;
        }
        if let Err(err) = renderer.upload_chunk_mesh(coord, &mesh) {
            log::error!("Failed to upload chunk mesh {coord}: {err:#}");
        }
    }

    /// Meshes dirty chunks nearest-first until `max_chunks` or the time `budget` runs out.
    /// At least one chunk is processed per call so streaming always makes progress.
    fn flush_dirty_chunks(&mut self, max_chunks: usize, budget: Duration) {
        if self.renderer.is_none() || self.world.dirty.is_empty() {
            return;
        }
        let start = Instant::now();
        let center = world_to_chunk(self.player.pos.floor().as_ivec3());
        let mut coords: Vec<IVec3> = self.world.dirty.iter().copied().collect();
        coords.sort_by_key(|c| (*c - center).length_squared());
        for (done, coord) in coords.into_iter().enumerate() {
            if done >= max_chunks || (done > 0 && start.elapsed() >= budget) {
                break;
            }
            self.mesh_and_upload(coord);
        }
    }

    /// Remeshes the edited chunk and its face neighbours right away so the change is visible
    /// on the very next frame. Diagonal neighbours (AO-only changes) follow in the background.
    fn remesh_edit(&mut self, touched: &[IVec3]) {
        let Some(&primary) = touched.first() else {
            return;
        };
        for &coord in touched {
            let d = (coord - primary).abs();
            if d.x + d.y + d.z <= 1 && self.world.dirty.contains(&coord) {
                self.mesh_and_upload(coord);
            }
        }
    }

    fn break_block(&mut self) {
        self.update_raycast();
        let Some(hit) = self.current_hit else {
            return;
        };
        // A double slab loses one half; everything else vanishes whole.
        let current = self.world.get_block(hit.block);
        let current_data = self.world.get_data(hit.block);
        let (id, data) = break_result(&self.registry, current, current_data, hit.point, hit.normal);
        if (id, data) == (current, current_data) {
            return;
        }
        let mut writes = vec![(hit.block, id, data)];
        // A two-tall door loses its partner half in the same swing.
        if current == BlockId::Door && id == BlockId::Air {
            let partner = if current_data & DOOR_UPPER != 0 {
                hit.block - IVec3::Y
            } else {
                hit.block + IVec3::Y
            };
            if self.world.get_block(partner) == BlockId::Door {
                writes.push((partner, BlockId::Air, 0));
            }
        }
        let mut touched = Vec::new();
        for (pos, write_id, write_data) in &writes {
            touched.extend(
                self.world
                    .set_block_data(*pos, *write_id, *write_data, true),
            );
        }
        if !touched.is_empty() {
            self.hand_swing = HAND_SWING_TIME;
            self.remesh_edit(&touched);
            self.update_raycast();
            for (pos, write_id, write_data) in &writes {
                if self.lan.is_hosting() {
                    self.lan
                        .broadcast_local_edit(*pos, *write_id, *write_data, true);
                } else if self.lan.is_connected() {
                    self.lan
                        .request_edit(&mut self.world, *pos, *write_id, *write_data);
                }
            }
        }
    }

    fn place_block(&mut self) {
        self.update_raycast();
        let Some(hit) = self.current_hit else {
            return;
        };
        // Clicking a door swings its leaf instead of placing a block.
        let current = self.world.get_block(hit.block);
        if self.registry.get(current).shape == BlockShape::Door {
            let old = self.world.get_data(hit.block);
            let new = old ^ DOOR_OPEN;
            // The upper and lower leaf of a two-tall door swing together.
            let mut writes = vec![(hit.block, current, new)];
            let partner = if old & DOOR_UPPER != 0 {
                Some(hit.block - IVec3::Y)
            } else {
                let upper = hit.block + IVec3::Y;
                (self.world.get_block(upper) == BlockId::Door).then_some(upper)
            };
            if let Some(upper) = partner {
                if self.world.get_block(upper) == BlockId::Door {
                    let upper_data = self.world.get_data(upper) ^ DOOR_OPEN;
                    writes.push((upper, BlockId::Door, upper_data));
                }
            }
            let mut touched = Vec::new();
            for (pos, write_id, write_data) in &writes {
                touched.extend(
                    self.world
                        .set_block_data(*pos, *write_id, *write_data, true),
                );
            }
            if !touched.is_empty() {
                self.hand_swing = HAND_SWING_TIME;
                self.remesh_edit(&touched);
                self.update_raycast();
                for (pos, write_id, write_data) in &writes {
                    if self.lan.is_hosting() {
                        self.lan
                            .broadcast_local_edit(*pos, *write_id, *write_data, true);
                    } else if self.lan.is_connected() {
                        self.lan
                            .request_edit(&mut self.world, *pos, *write_id, *write_data);
                    }
                }
            }
            return;
        }
        let selected = self.player.selected_block(&self.registry);
        // Aim decides the shape: slab half vs double vs wall panel, stair direction,
        // log axis (horizontal against a wall).
        let Some((target, data)) = placement_for(&self.world, &hit, self.player.pos, selected)
        else {
            return;
        };
        let mut writes = vec![(target, selected, data)];
        // A door takes two cells: the leaf plus its upper half (refused when
        // the cell above is occupied).
        if self.registry.get(selected).shape == BlockShape::Door {
            let Some((upper, upper_data)) = door_upper_pair(&self.world, target, data) else {
                return;
            };
            writes.push((upper, selected, upper_data));
        }
        if writes
            .iter()
            .any(|(pos, _, _)| self.player.overlaps_block(*pos))
        {
            return;
        }
        let mut touched = Vec::new();
        for (pos, write_id, write_data) in &writes {
            touched.extend(
                self.world
                    .set_block_data(*pos, *write_id, *write_data, true),
            );
        }
        if !touched.is_empty() {
            self.hand_swing = HAND_SWING_TIME;
            self.remesh_edit(&touched);
            self.update_raycast();
            for (pos, write_id, write_data) in &writes {
                if self.lan.is_hosting() {
                    self.lan
                        .broadcast_local_edit(*pos, *write_id, *write_data, true);
                } else if self.lan.is_connected() {
                    self.lan
                        .request_edit(&mut self.world, *pos, *write_id, *write_data);
                }
            }
        }
    }

    fn pick_block(&mut self) {
        self.update_raycast();
        if let Some(hit) = self.current_hit {
            if let Some(idx) = self.registry.hotbar.iter().position(|&b| b == hit.block_id) {
                self.player.selected_slot = idx;
            }
        }
    }

    fn reset_world(&mut self) {
        let removed = self.world.reset(false);
        if let Some(renderer) = &mut self.renderer {
            for coord in removed {
                renderer.remove_chunk_mesh(coord);
            }
        }
        self.player = Player::new();
        self.respawn_on_surface();
        self.prev_pos = self.player.pos;
        self.flush_dirty_chunks(usize::MAX, Duration::from_secs(2));
        if self.lan.is_hosting() {
            let terrain = self.world.terrain;
            self.lan.broadcast_world_reset(false, terrain);
        } else if self.lan.is_connected() {
            self.lan.request_reset();
        }
    }

    fn update_title(&self) {
        let Some(window) = &self.window else { return };
        let gpu_chunks = self
            .renderer
            .as_ref()
            .map(VulkanRenderer::active_gpu_chunks)
            .unwrap_or(0);
        let c = world_to_chunk(self.player.pos.floor().as_ivec3());
        let mode = if self.player.flying { "FLY" } else { "WALK" };
        let grid = if self.show_chunk_grid { " | GRID" } else { "" };
        let lock_hint = if self.cursor_locked {
            ""
        } else {
            " | Click to lock mouse"
        };
        window.set_title(&format!(
            "FACET — {} FPS | 16³ Chunk ({},{},{}) | GPU {}/{} | [{}: {}] | {}{}{}",
            self.fps,
            c.x,
            c.y,
            c.z,
            gpu_chunks,
            self.world.chunks.len(),
            self.player.selected_slot + 1,
            self.registry
                .get(self.player.selected_block(&self.registry))
                .name,
            mode,
            grid,
            lock_hint,
        ));
    }

    fn tick_and_render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.05);
        self.last_frame = now;
        if self.menu_camera() {
            // Slow orbit over the starting terrain behind the menu.
            self.panorama_yaw += dt * 0.12;
        }
        // Keep the world's streaming radius on the menu cap (or back to the
        // full setting in-game) whenever the screen context changes, and the
        // fog band with it so the horizon still hides the chunk edge.
        let want_radius = self.effective_radius();
        if self.world.horiz_radius != want_radius {
            self.world.set_horiz_radius(want_radius);
        }
        if let Some(renderer) = &mut self.renderer {
            renderer.set_render_distance(want_radius);
        }

        self.accum += dt;
        while self.accum >= FIXED_DT {
            // Remember where this tick started; rendering interpolates from here.
            self.prev_pos = self.player.pos;
            self.world.tick_flashes(FIXED_DT);
            let playing_and_locked = self.screen == UiScreen::Playing && self.cursor_locked;
            // Moving drives the remote walk animation; keys are only tracked while playing.
            let moving = playing_and_locked
                && self.keys.iter().any(|c| {
                    matches!(
                        c,
                        KeyCode::KeyW | KeyCode::KeyA | KeyCode::KeyS | KeyCode::KeyD
                    )
                });
            if playing_and_locked {
                self.player.step(FIXED_DT, &self.keys, &self.world);
            }
            self.lan_time += FIXED_DT;
            self.hand_swing = (self.hand_swing - FIXED_DT).max(0.0);
            self.remote_swing.retain(|_, seconds| {
                *seconds -= FIXED_DT;
                *seconds > 0.0
            });
            // LAN: the host keeps ticking even while its menu is open.
            let held = self.player.selected_block(&self.registry).0;
            if self.lan.is_hosting() {
                self.lan.set_host_pose(
                    self.player.pos,
                    self.player.yaw,
                    self.player.pitch,
                    moving,
                    held,
                );
                let _departed = self.lan.tick_host(&mut self.world);
                for id in self.lan.drain_host_actions() {
                    self.remote_swing.insert(id, REMOTE_SWING_TIME);
                }
            } else if self.lan.is_connected() {
                let local = PlayerInfo {
                    id: self.lan.your_id(),
                    pos: self.player.pos,
                    yaw: self.player.yaw,
                    pitch: self.player.pitch,
                    flags: if moving { FLAG_MOVING } else { 0 },
                    held,
                };
                let events = self.lan.tick_client(&mut self.world, &local);
                for id in &events.acted {
                    self.remote_swing.insert(*id, REMOTE_SWING_TIME);
                }
                if events.host_left || events.disconnected {
                    // The host leaving (or a dead socket) kicks the client out
                    // of the world back to the main menu.
                    let reason = if events.host_left {
                        "HOST LEFT THE GAME"
                    } else {
                        "CONNECTION LOST"
                    };
                    self.lan.disconnect();
                    self.lan.status = reason.to_owned();
                    self.screen = UiScreen::MainMenu;
                    self.set_cursor_lock(false);
                    self.keys.clear();
                }
            }
            let unloaded = self.world.stream_around(self.player.pos);
            if let Some(renderer) = &mut self.renderer {
                for coord in unloaded {
                    renderer.remove_chunk_mesh(coord);
                }
            }
            self.accum -= FIXED_DT;
        }

        // Draw the camera between the last two ticks: smooth motion on 120/144/240 Hz
        // displays while the simulation stays at a fixed 60 Hz. Mouse look is not
        // interpolated; it is applied as soon as the input arrives.
        let alpha = (self.accum / FIXED_DT).clamp(0.0, 1.0);
        let mut view = self.player.clone();
        view.pos = self.prev_pos.lerp(self.player.pos, alpha);
        if self.menu_camera() {
            // The menu camera orbits the spawn instead of sitting in the player.
            let radius = 42.0;
            let eye = Vec3::new(
                self.panorama_yaw.cos() * radius,
                15.0,
                self.panorama_yaw.sin() * radius,
            );
            view.pos = eye - Vec3::new(0.0, EYE_HEIGHT, 0.0);
            let to_center = (Vec3::new(0.0, 4.0, 0.0) - eye).normalize();
            view.pitch = to_center.y.asin();
            view.yaw = to_center.x.atan2(-to_center.z);
        }

        // Remote players are rigs built from VoxelVertex quads, rendered through the voxel
        // pipeline straight from world space. Poses are interpolated between 60 Hz
        // snapshots so avatars glide instead of stepping.
        let block_layers = self.registry.texture_layer_count();
        let mut remote_vertices: Vec<VoxelVertex> = Vec::new();
        let mut remote_ranges: Vec<(u32, u32)> = Vec::new();
        let remotes = self.lan.remote_players(Instant::now());
        self.remote_body_yaw
            .retain(|id, _| remotes.iter().any(|info| info.id == *id));
        for info in remotes {
            let start = u32::try_from(remote_vertices.len()).expect("vertex count fits in u32");
            let skin = skin_layers(block_layers, info.id);
            let interact = self.remote_swing.get(&info.id).copied().unwrap_or(0.0);
            let swing = if interact > 0.0 {
                // They just broke or placed a block: one big arm pump.
                let phase = 1.0 - interact / REMOTE_SWING_TIME;
                (phase * std::f32::consts::PI).sin() * 1.2
            } else if info.moving() {
                (self.lan_time * 4.0).sin()
            } else {
                0.0
            };
            // The head turns first; the body only follows past the dead zone.
            let body = self.remote_body_yaw.entry(info.id).or_insert(info.yaw);
            *body = lagged_body_yaw(*body, info.yaw, BODY_DEAD_ZONE);
            let pose = Pose {
                yaw: info.yaw,
                body_yaw: *body,
                pitch: info.pitch,
                swing,
            };
            // What they hold, drawn in their right hand: the block's own face
            // layers, same rule as the first-person viewmodel.
            let held_layers = (info.held != 0).then(|| {
                let proto = self.registry.get(crate::world::block::BlockId(info.held));
                let top = proto.face_layer(0);
                let bottom = proto.face_layer(1);
                let side = proto.face_layer(2);
                [top, bottom, side, side, side, side]
            });
            build_player_mesh(info.pos, &pose, &skin, held_layers, &mut remote_vertices);
            let end = u32::try_from(remote_vertices.len()).expect("vertex count fits in u32");
            remote_ranges.push((start, end - start));
        }
        // The selected block in the right hand (first-person viewmodel), drawn with the
        // same rigs through the opaque voxel pipeline.
        if self.screen == UiScreen::Playing {
            let selected = self.player.selected_block(&self.registry);
            let proto = self.registry.get(selected);
            let layers = [
                proto.face_layer(0),
                proto.face_layer(1),
                proto.face_layer(2),
            ];
            let phase = 1.0 - self.hand_swing / HAND_SWING_TIME;
            let (start, len) = build_hand_mesh(
                view.eye_pos(),
                view.look_dir(),
                layers,
                proto.shape,
                representative_data(proto.shape),
                phase,
                &mut remote_vertices,
            );
            remote_ranges.push((start, len));
        }
        // The sun: a far billboard through the opaque voxel pipeline, anchored
        // just past the fog end (behind every terrain face, inside the far
        // plane). The shader exempts its texture layer from fog and lighting.
        if let Some(renderer) = self.renderer.as_ref() {
            let distance = renderer.fog_end() + 24.0;
            let anchor = view.eye_pos() + crate::world::mesher::SUN_DIR * distance;
            let fwd = view.look_dir();
            let right = {
                let r = fwd.cross(Vec3::Y);
                if r.length_squared() < 1e-6 {
                    Vec3::X
                } else {
                    r.normalize()
                }
            };
            let up = right.cross(fwd);
            let half = distance * 0.035;
            let layer = sun_layer(&self.registry) as u16;
            let corners = [
                anchor - right * half - up * half,
                anchor + right * half - up * half,
                anchor + right * half + up * half,
                anchor - right * half + up * half,
            ];
            let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
            // Two counter-clockwise triangles: bl, br, tr + bl, tr, tl.
            let order = [0usize, 1, 2, 0, 2, 3];
            let start = u32::try_from(remote_vertices.len()).expect("vertex count fits in u32");
            for &index in &order {
                let pos = corners[index];
                remote_vertices.push(VoxelVertex {
                    pos: [pos.x, pos.y, pos.z],
                    uv: uvs[index],
                    layer,
                    packed_face: 0,
                    ao: 255,
                });
            }
            let end = u32::try_from(remote_vertices.len()).expect("vertex count fits in u32");
            remote_ranges.push((start, end - start));
        }
        if let Some(renderer) = self.renderer.as_mut() {
            let _ = renderer.update_remote_players(&remote_vertices, &remote_ranges);
        }

        self.flush_dirty_chunks(64, MESH_BUDGET_PER_FRAME);
        if self.screen == UiScreen::Playing {
            self.update_raycast();
        } else {
            self.current_hit = None;
        }

        if let Some(window) = &self.window {
            let size = window.inner_size();
            // Remote-player name tags, projected to pixels for the HUD.
            let screen_size = [size.width as f32, size.height as f32];
            let aspect = screen_size[0] / screen_size[1].max(1.0);
            let mut nametags: Vec<(f32, f32, String)> = Vec::new();
            if self.screen == UiScreen::Playing {
                for info in self.lan.remote_players(Instant::now()) {
                    let Some(name) = self.lan.player_name(info.id) else {
                        continue;
                    };
                    let head = info.pos + Vec3::new(0.0, 2.05, 0.0);
                    if let Some([x, y]) = view.project_to_screen(aspect, head, screen_size) {
                        let in_x = (-90.0..screen_size[0] + 90.0).contains(&x);
                        let in_y = (-50.0..screen_size[1] + 50.0).contains(&y);
                        if in_x && in_y {
                            nametags.push((x, y, name));
                        }
                    }
                }
            }
            let hud = build_ui(
                size.width,
                size.height,
                window.scale_factor() as f32,
                self.cursor,
                &UiModel {
                    screen: self.screen,
                    version: env!("CARGO_PKG_VERSION"),
                    player: &self.player,
                    registry: &self.registry,
                    target: self.current_hit,
                    fps: self.fps,
                    chunk_count: self.world.chunks.len(),
                    gpu_chunks: self
                        .renderer
                        .as_ref()
                        .map_or(0, VulkanRenderer::active_gpu_chunks),
                    show_grid: self.show_chunk_grid,
                    lan: &self.lan,
                    settings: &self.settings,
                    ui_layers: self.renderer.as_ref().and_then(VulkanRenderer::ui_layers),
                    nametags,
                    world_slots: std::array::from_fn(|slot| {
                        (
                            world::save::slot_label(slot),
                            world::save::slot_path(slot).exists(),
                        )
                    }),
                    delete_pending: self.pending_delete,
                },
            );
            if let Some(renderer) = &mut self.renderer {
                if let Err(err) = renderer.render(
                    window,
                    &self.world,
                    &view,
                    self.current_hit,
                    self.show_chunk_grid,
                    &hud,
                ) {
                    log::error!("Vulkan render error: {err:#}");
                }
            }
            self.hud = Some(hud);
        }

        self.fps_frames += 1;
        self.fps_timer += dt;
        if self.fps_timer >= 0.35 {
            self.fps = (self.fps_frames as f32 / self.fps_timer).round() as u32;
            self.fps_frames = 0;
            self.fps_timer = 0.0;
            self.update_title();
        }
    }

    fn on_key_pressed(&mut self, code: KeyCode, text: Option<&str>) {
        match code {
            KeyCode::Escape => {
                match self.screen {
                    UiScreen::Playing => self.pause(),
                    // ESC never opens the hosting panel: sub-screens return to
                    // whatever menu they were opened from.
                    UiScreen::Paused => self.resume_playing(),
                    UiScreen::Host
                    | UiScreen::Join
                    | UiScreen::Settings
                    | UiScreen::Worlds
                    | UiScreen::Mods => self.go_back(),
                    UiScreen::MainMenu => {}
                }
                return;
            }
            KeyCode::F1 => {
                if self.screen == UiScreen::Settings {
                    self.go_back();
                } else {
                    self.open_sub(UiScreen::Settings);
                }
                return;
            }
            KeyCode::F2 => {
                if self.screen == UiScreen::Mods {
                    self.go_back();
                } else {
                    self.open_sub(UiScreen::Mods);
                }
                return;
            }
            _ => {}
        }
        // Manual-IP text entry while browsing for a server: the key's layout-aware
        // text payload feeds the field ('.', ':', numpad, non-US layouts) and the
        // physical-key map below is the fallback when a platform omits it.
        if matches!(self.lan.state, LanState::Joining { .. }) {
            let mut consumed = false;
            match code {
                KeyCode::Backspace => {
                    self.lan.type_ip_char('\u{8}');
                    consumed = true;
                }
                KeyCode::Enter | KeyCode::NumpadEnter => {
                    let addr = match self.lan.manual_addr() {
                        Ok(addr) => addr,
                        Err(err) => {
                            self.lan.status = format!("Bad address: {err:#}");
                            return;
                        }
                    };
                    match self
                        .lan
                        .connect("PLAYER", &self.registry, addr, &mut self.world)
                    {
                        Ok(()) => {
                            self.active_slot = None;
                            self.screen = UiScreen::Playing;
                            self.resume_playing();
                        }
                        Err(err) => self.lan.status = format!("Connect failed: {err:#}"),
                    }
                    consumed = true;
                }
                _ if text.is_some() => {
                    // Layout-aware text payload: the only way to enter ':', numpad
                    // keys and non-US layouts. Physical keys below are the fallback.
                    if let Some(chars) = text {
                        for ch in chars.chars() {
                            if self.lan.type_ip_char(ch) {
                                consumed = true;
                            }
                        }
                    }
                }
                KeyCode::Period => {
                    self.lan.type_ip_char('.');
                    consumed = true;
                }
                KeyCode::Digit0 => {
                    self.lan.type_ip_char('0');
                    consumed = true;
                }
                KeyCode::Digit1 => {
                    self.lan.type_ip_char('1');
                    consumed = true;
                }
                KeyCode::Digit2 => {
                    self.lan.type_ip_char('2');
                    consumed = true;
                }
                KeyCode::Digit3 => {
                    self.lan.type_ip_char('3');
                    consumed = true;
                }
                KeyCode::Digit4 => {
                    self.lan.type_ip_char('4');
                    consumed = true;
                }
                KeyCode::Digit5 => {
                    self.lan.type_ip_char('5');
                    consumed = true;
                }
                KeyCode::Digit6 => {
                    self.lan.type_ip_char('6');
                    consumed = true;
                }
                KeyCode::Digit7 => {
                    self.lan.type_ip_char('7');
                    consumed = true;
                }
                KeyCode::Digit8 => {
                    self.lan.type_ip_char('8');
                    consumed = true;
                }
                KeyCode::Digit9 => {
                    self.lan.type_ip_char('9');
                    consumed = true;
                }
                _ => {}
            }
            if consumed {
                return;
            }
        }
        if self.screen != UiScreen::Playing {
            return;
        }
        match code {
            KeyCode::KeyG => self.show_chunk_grid = !self.show_chunk_grid,
            KeyCode::KeyF => {
                self.player.flying = !self.player.flying;
                self.player.vel.y = 0.0;
            }
            KeyCode::KeyE => self.place_block(),
            KeyCode::KeyQ => self.pick_block(),
            KeyCode::KeyR => self.reset_world(),
            KeyCode::Space => self.player.on_space_pressed(),
            KeyCode::Digit1
            | KeyCode::Digit2
            | KeyCode::Digit3
            | KeyCode::Digit4
            | KeyCode::Digit5
            | KeyCode::Digit6
            | KeyCode::Digit7
            | KeyCode::Digit8
            | KeyCode::Digit9 => {
                let offset = match code {
                    KeyCode::Digit1 => 0,
                    KeyCode::Digit2 => 1,
                    KeyCode::Digit3 => 2,
                    KeyCode::Digit4 => 3,
                    KeyCode::Digit5 => 4,
                    KeyCode::Digit6 => 5,
                    KeyCode::Digit7 => 6,
                    KeyCode::Digit8 => 7,
                    KeyCode::Digit9 => 8,
                    _ => unreachable!(),
                };
                let slot = self.player.selected_slot / 9 * 9 + offset;
                if slot < self.registry.hotbar.len() {
                    self.player.selected_slot = slot;
                }
            }
            _ => {}
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("FACET — Rust + Vulkan (16³ Cubic Chunks)")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = event_loop
            .create_window(attrs)
            .expect("failed to create window");
        let mut renderer = VulkanRenderer::new(&window, &self.registry)
            .expect("failed to initialize Vulkan renderer");
        renderer.set_vsync(self.settings.vsync);
        renderer.set_render_distance(self.effective_radius());

        self.window = Some(window);
        self.renderer = Some(renderer);
        // Mesh the whole initial world up front (a few ms in release builds).
        self.flush_dirty_chunks(usize::MAX, Duration::from_secs(2));
        // The main menu opens first; SINGLEPLAYER grabs the cursor.
        self.set_cursor_lock(false);
        self.last_frame = Instant::now();
        self.update_title();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                // Closing the window while hosting kicks the clients first.
                self.save_before_quit();
                if self.lan.is_hosting() {
                    self.lan.stop_host();
                }
                event_loop.exit();
            }
            WindowEvent::Resized(_) => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.mark_resized();
                }
            }
            WindowEvent::Focused(false) => {
                if self.screen == UiScreen::Playing {
                    self.pause();
                } else {
                    self.set_cursor_lock(false);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = Some((position.x as f32, position.y as f32));
                // A held slider keeps snapping to divisions under the cursor.
                if let Some((kind, left, width)) = self.slider_drag {
                    if width > 1.0 {
                        let t = ((position.x as f32 - left) / width).clamp(0.0, 1.0);
                        let old = self.settings.clone();
                        self.settings.apply_slider(kind, t);
                        if old != self.settings {
                            self.on_settings_changed(&old);
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if state == ElementState::Released {
                    self.slider_drag = None;
                    return;
                }
                if self.screen != UiScreen::Playing {
                    if button == MouseButton::Left {
                        if let Some((x, y)) = self.cursor {
                            if let Some(action) =
                                self.hud.as_ref().and_then(|frame| frame.action_at(x, y))
                            {
                                self.ui_action(action, event_loop);
                            }
                            if let Some(drag) = self
                                .hud
                                .as_ref()
                                .and_then(|frame| frame.slider_drag_at(x, y))
                            {
                                self.slider_drag = Some(drag);
                            }
                        }
                    }
                    return;
                }
                if !self.cursor_locked {
                    if button == MouseButton::Left {
                        if let Some(action) = self.cursor.and_then(|(x, y)| {
                            self.hud.as_ref().and_then(|frame| frame.action_at(x, y))
                        }) {
                            self.ui_action(action, event_loop);
                            return;
                        }
                    }
                    self.set_cursor_lock(true);
                    return;
                }
                match button {
                    MouseButton::Left => self.break_block(),
                    MouseButton::Right => self.place_block(),
                    MouseButton::Middle => self.pick_block(),
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32,
                };
                if y.abs() > 0.01 && self.screen == UiScreen::Playing {
                    self.player
                        .select_scroll(if y < 0.0 { 1 } else { -1 }, &self.registry);
                    self.update_title();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                match event.state {
                    ElementState::Pressed => {
                        if !event.repeat {
                            self.on_key_pressed(code, event.text.as_deref());
                        }
                        if self.screen == UiScreen::Playing
                            && !matches!(code, KeyCode::Escape | KeyCode::F1 | KeyCode::F2)
                        {
                            self.keys.insert(code);
                        }
                    }
                    ElementState::Released => {
                        self.keys.remove(&code);
                    }
                }
            }
            WindowEvent::RedrawRequested => self.tick_and_render(),
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if self.cursor_locked {
            if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
                self.player.on_mouse_delta(dx, dy);
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // Max-FPS cap: idle out the rest of the frame's slot. With V-Sync on
        // the present already blocks, so this mostly bites with it off.
        let budget = Duration::from_secs_f32(1.0 / self.settings.max_fps.max(1) as f32);
        let spent = self.last_frame.elapsed();
        if spent < budget {
            std::thread::sleep(budget - spent);
        }
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new()?;
    event_loop.run_app(&mut app)?;
    Ok(())
}
