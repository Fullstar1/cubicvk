mod player;
mod prototype;
mod ui;
mod vulkan;
mod world;

use std::collections::HashSet;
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

use crate::player::{Player, REACH_DISTANCE};
use crate::prototype::BlockRegistry;
use crate::ui::{build_ui, UiAction, UiFrame, UiModel, UiScreen};
use crate::vulkan::VulkanRenderer;
use crate::world::block::BlockId;
use crate::world::chunk::world_to_chunk;
use crate::world::mesher::mesh_cubic_chunk;
use crate::world::raycast::{raycast_voxel, RaycastHit};
use crate::world::CubicWorld;

/// Fixed simulation tick. Rendering runs at the display rate and interpolates between ticks.
const FIXED_DT: f32 = 1.0 / 60.0;
/// Per-frame CPU budget for background chunk meshing, so streaming never causes hitches.
const MESH_BUDGET_PER_FRAME: Duration = Duration::from_micros(3000);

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
        let player = Player::new();
        Ok(Self {
            renderer: None,
            window: None,
            world: CubicWorld::new(true, Arc::clone(&registry)),
            registry,
            prev_pos: player.pos,
            player,
            keys: HashSet::new(),
            cursor_locked: false,
            screen: UiScreen::Playing,
            cursor: None,
            hud: None,
            show_chunk_grid: false,
            current_hit: None,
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

    fn ui_action(&mut self, action: UiAction, event_loop: &ActiveEventLoop) {
        match action {
            UiAction::Resume => self.resume_playing(),
            UiAction::Reset => {
                self.reset_world();
                self.resume_playing();
            }
            UiAction::Quit => event_loop.exit(),
            UiAction::Help => {
                self.screen = UiScreen::Help;
                self.set_cursor_lock(false);
            }
            UiAction::Mods => {
                self.screen = UiScreen::Mods;
                self.set_cursor_lock(false);
            }
            UiAction::Back => self.screen = UiScreen::Paused,
            UiAction::ToggleGrid => self.show_chunk_grid = !self.show_chunk_grid,
            UiAction::SelectSlot(slot) => {
                if slot < self.registry.hotbar.len() {
                    self.player.selected_slot = slot;
                }
            }
        }
    }

    fn update_raycast(&mut self) {
        let world = &self.world;
        self.current_hit = raycast_voxel(
            self.player.eye_pos(),
            self.player.look_dir(),
            REACH_DISTANCE,
            |p| world.get_block(p),
        );
    }

    /// Meshes one dirty chunk and uploads it to the GPU.
    fn mesh_and_upload(&mut self, coord: IVec3) {
        self.world.dirty.remove(&coord);
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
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
        let touched = self.world.set_block(hit.block, BlockId::Air, true);
        if !touched.is_empty() {
            self.remesh_edit(&touched);
            self.update_raycast();
        }
    }

    fn place_block(&mut self) {
        self.update_raycast();
        let Some(hit) = self.current_hit else {
            return;
        };
        let target = hit.block + hit.normal;
        if self.player.overlaps_block(target) {
            return;
        }
        let touched =
            self.world
                .set_block(target, self.player.selected_block(&self.registry), true);
        if !touched.is_empty() {
            self.remesh_edit(&touched);
            self.update_raycast();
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
        self.prev_pos = self.player.pos;
        self.flush_dirty_chunks(usize::MAX, Duration::from_secs(2));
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
            "CUBICVK — {} FPS | 16³ Chunk ({},{},{}) | GPU {}/{} | [{}: {}] | {}{}{}",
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

        self.accum += dt;
        while self.accum >= FIXED_DT {
            // Remember where this tick started; rendering interpolates from here.
            self.prev_pos = self.player.pos;
            self.world.tick_flashes(FIXED_DT);
            if self.screen == UiScreen::Playing && self.cursor_locked {
                self.player.step(FIXED_DT, &self.keys, &self.world);
            }
            let unloaded = self.world.stream_around(self.player.pos);
            if let Some(renderer) = &mut self.renderer {
                for coord in unloaded {
                    renderer.remove_chunk_mesh(coord);
                }
            }
            self.accum -= FIXED_DT;
        }

        self.flush_dirty_chunks(64, MESH_BUDGET_PER_FRAME);
        if self.screen == UiScreen::Playing {
            self.update_raycast();
        } else {
            self.current_hit = None;
        }

        // Draw the camera between the last two ticks: smooth motion on 120/144/240 Hz
        // displays while the simulation stays at a fixed 60 Hz. Mouse look is not
        // interpolated; it is applied as soon as the input arrives.
        let alpha = (self.accum / FIXED_DT).clamp(0.0, 1.0);
        let mut view = self.player.clone();
        view.pos = self.prev_pos.lerp(self.player.pos, alpha);

        if let Some(window) = &self.window {
            let size = window.inner_size();
            let hud = build_ui(
                size.width,
                size.height,
                window.scale_factor() as f32,
                self.cursor,
                &UiModel {
                    screen: self.screen,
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

    fn on_key_pressed(&mut self, code: KeyCode) {
        match code {
            KeyCode::Escape => {
                match self.screen {
                    UiScreen::Playing => self.pause(),
                    UiScreen::Paused => self.resume_playing(),
                    UiScreen::Help | UiScreen::Mods => self.screen = UiScreen::Paused,
                }
                return;
            }
            KeyCode::F1 => {
                if self.screen == UiScreen::Help {
                    self.screen = UiScreen::Paused;
                } else {
                    self.screen = UiScreen::Help;
                    self.set_cursor_lock(false);
                }
                return;
            }
            KeyCode::F2 => {
                if self.screen == UiScreen::Mods {
                    self.screen = UiScreen::Paused;
                } else {
                    self.screen = UiScreen::Mods;
                    self.set_cursor_lock(false);
                }
                return;
            }
            _ => {}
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
            .with_title("CUBICVK — Rust + Vulkan (16³ Cubic Chunks)")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = event_loop
            .create_window(attrs)
            .expect("failed to create window");
        let renderer = VulkanRenderer::new(&window, &self.registry)
            .expect("failed to initialize Vulkan renderer");

        self.window = Some(window);
        self.renderer = Some(renderer);
        // Mesh the whole initial world up front (a few ms in release builds).
        self.flush_dirty_chunks(usize::MAX, Duration::from_secs(2));
        self.set_cursor_lock(true);
        self.last_frame = Instant::now();
        self.update_title();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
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
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button,
                ..
            } => {
                if self.screen != UiScreen::Playing {
                    if button == MouseButton::Left {
                        if let Some(action) = self.cursor.and_then(|(x, y)| {
                            self.hud.as_ref().and_then(|frame| frame.action_at(x, y))
                        }) {
                            self.ui_action(action, event_loop);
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
                            self.on_key_pressed(code);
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
