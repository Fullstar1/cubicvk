mod player;
mod vulkan;
mod world;

use std::collections::HashSet;
use std::time::Instant;

use glam::IVec3;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::player::{Player, REACH_DISTANCE};
use crate::vulkan::VulkanRenderer;
use crate::world::block::{BlockId, HOTBAR_BLOCKS};
use crate::world::chunk::world_to_chunk;
use crate::world::mesher::mesh_cubic_chunk;
use crate::world::raycast::{raycast_voxel, RaycastHit};
use crate::world::CubicWorld;

const FIXED_DT: f32 = 1.0 / 60.0;

struct App {
    // Declared BEFORE `window` so Vulkan destroys the swapchain & surface while the window is alive.
    renderer: Option<VulkanRenderer>,
    window: Option<Window>,
    world: CubicWorld,
    player: Player,
    keys: HashSet<KeyCode>,
    cursor_locked: bool,
    show_chunk_grid: bool,
    current_hit: Option<RaycastHit>,
    last_frame: Instant,
    accum: f32,
    fps_frames: u32,
    fps_timer: f32,
    fps: u32,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            world: CubicWorld::new(true),
            player: Player::new(),
            keys: HashSet::new(),
            cursor_locked: false,
            show_chunk_grid: false,
            current_hit: None,
            last_frame: Instant::now(),
            accum: 0.0,
            fps_frames: 0,
            fps_timer: 0.0,
            fps: 60,
        }
    }

    fn set_cursor_lock(&mut self, locked: bool) {
        let Some(window) = &self.window else { return };
        if locked {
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

    fn update_raycast(&mut self) {
        let world = &self.world;
        self.current_hit = raycast_voxel(
            self.player.eye_pos(),
            self.player.look_dir(),
            REACH_DISTANCE,
            |p| world.get_block(p),
        );
    }

    fn flush_dirty_chunks(&mut self, budget: usize) {
        let Some(renderer) = &mut self.renderer else {
            return;
        };
        if self.world.dirty.is_empty() {
            return;
        }

        let pc = world_to_chunk(self.player.pos.floor().as_ivec3());
        let mut coords: Vec<IVec3> = self.world.dirty.iter().copied().collect();
        if coords.len() > budget {
            coords.sort_by_key(|c| (*c - pc).length_squared());
        }

        for coord in coords.into_iter().take(budget) {
            self.world.dirty.remove(&coord);
            let Some(chunk) = self.world.chunks.get(&coord) else {
                continue;
            };
            let mesh = mesh_cubic_chunk(
                chunk,
                |p| self.world.get_block(p),
                |n| self.world.is_chunk_fully_opaque(n),
            );
            if let Some(c) = self.world.chunks.get_mut(&coord) {
                c.dirty = false;
            }
            if let Err(err) = renderer.upload_chunk_mesh(coord, &mesh) {
                log::error!("Failed to upload chunk mesh {coord}: {err:#}");
            }
        }
    }

    fn break_block(&mut self) {
        self.update_raycast();
        if let Some(hit) = self.current_hit {
            if self.world.set_block(hit.block, BlockId::Air, true) {
                self.flush_dirty_chunks(1);
                self.update_raycast();
            }
        }
    }

    fn place_block(&mut self) {
        self.update_raycast();
        if let Some(hit) = self.current_hit {
            let target = hit.block + hit.normal;
            if self.player.overlaps_block(target) {
                return;
            }
            let block = self.player.selected_block();
            if self.world.set_block(target, block, true) {
                self.flush_dirty_chunks(1);
                self.update_raycast();
            }
        }
    }

    fn pick_block(&mut self) {
        self.update_raycast();
        if let Some(hit) = self.current_hit {
            if let Some(idx) = HOTBAR_BLOCKS.iter().position(|&b| b == hit.block_id) {
                self.player.selected_slot = idx;
            }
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
        let block = self.player.selected_block().name();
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
            block,
            mode,
            grid,
            lock_hint,
        ));
    }

    fn tick_and_render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.05);
        self.last_frame = now;

        // Capture positions before the fixed-step loop so the camera can be
        // interpolated smoothly on high-refresh displays (120/144/165 Hz).
        let interp_start = self.player.pos;
        self.accum += dt;

        while self.accum >= FIXED_DT {
            self.world.tick_flashes(FIXED_DT);
            if self.cursor_locked {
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

        self.flush_dirty_chunks(2);
        self.update_raycast();

        // Interpolated render clone: fixes judder when physics ticks at 60 Hz
        // but the display refreshes faster.
        let mut render_player = self.player.clone();
        let alpha = (self.accum / FIXED_DT).clamp(0.0, 1.0);
        render_player.pos = interp_start.lerp(self.player.pos, alpha);

        if let (Some(window), Some(renderer)) = (&self.window, &mut self.renderer) {
            if let Err(err) = renderer.render(
                window,
                &self.world,
                &render_player,
                self.current_hit,
                self.show_chunk_grid,
            ) {
                log::error!("Vulkan render error: {err:#}");
            }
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
        let renderer = VulkanRenderer::new(&window).expect("failed to initialize Vulkan renderer");

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.flush_dirty_chunks(200);
        self.set_cursor_lock(true);
        self.update_title();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) => {
                if let Some(r) = &mut self.renderer {
                    r.mark_resized();
                }
            }
            WindowEvent::Focused(false) => self.set_cursor_lock(false),
            WindowEvent::MouseInput { state, button, .. } if state == ElementState::Pressed => {
                if !self.cursor_locked {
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
                if y.abs() > 0.01 {
                    self.player.select_scroll(if y < 0.0 { 1 } else { -1 });
                    self.update_title();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                match event.state {
                    ElementState::Pressed if !event.repeat => {
                        match code {
                            KeyCode::Escape => self.set_cursor_lock(!self.cursor_locked),
                            KeyCode::KeyG => self.show_chunk_grid = !self.show_chunk_grid,
                            KeyCode::KeyF => {
                                self.player.flying = !self.player.flying;
                                self.player.vel.y = 0.0;
                            }
                            KeyCode::KeyE => self.place_block(),
                            KeyCode::KeyQ => self.pick_block(),
                            KeyCode::KeyR => {
                                let removed = self.world.reset(false);
                                if let Some(r) = &mut self.renderer {
                                    for c in removed {
                                        r.remove_chunk_mesh(c);
                                    }
                                }
                                self.player = Player::new();
                                self.flush_dirty_chunks(200);
                            }
                            KeyCode::Space => self.player.on_space_pressed(),
                            KeyCode::Digit1 => self.player.selected_slot = 0,
                            KeyCode::Digit2 => self.player.selected_slot = 1,
                            KeyCode::Digit3 => self.player.selected_slot = 2,
                            KeyCode::Digit4 => self.player.selected_slot = 3,
                            KeyCode::Digit5 => self.player.selected_slot = 4,
                            KeyCode::Digit6 => self.player.selected_slot = 5,
                            KeyCode::Digit7 => self.player.selected_slot = 6,
                            KeyCode::Digit8 => self.player.selected_slot = 7,
                            KeyCode::Digit9 => self.player.selected_slot = 8,
                            _ => {}
                        }
                        self.keys.insert(code);
                    }
                    ElementState::Released => {
                        self.keys.remove(&code);
                    }
                    _ => {}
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

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    event_loop.run_app(&mut app).expect("event loop error");
}
