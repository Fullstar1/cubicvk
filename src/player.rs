//! First-person voxel player controller with axis-separated AABB collision,
//! sprint, jump, double-tap Space fly mode, hotbar state, and 3D frustum helpers.

use std::collections::HashSet;

use glam::{IVec3, Mat4, Vec3, Vec4};
use winit::keyboard::KeyCode;

use crate::prototype::BlockRegistry;
use crate::world::block::BlockId;
use crate::world::CubicWorld;

pub const PLAYER_RADIUS: f32 = 0.3;
pub const PLAYER_HEIGHT: f32 = 1.8;
pub const EYE_HEIGHT: f32 = 1.62;
pub const REACH_DISTANCE: f32 = 7.2;

const GRAVITY: f32 = 26.0;
const JUMP_SPEED: f32 = 8.9;
const WALK_SPEED: f32 = 5.4;
const SPRINT_SPEED: f32 = 8.4;
const FLY_SPEED: f32 = 12.0;
const FLY_FAST_SPEED: f32 = 22.0;

#[derive(Clone)]
pub struct Player {
    pub pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub grounded: bool,
    pub flying: bool,
    pub selected_slot: usize,
    coyote_timer: f32,
    jump_buffer: f32,
    last_space_age: f32,
}

impl Default for Player {
    fn default() -> Self {
        Self::new()
    }
}

impl Player {
    pub fn new() -> Self {
        Self {
            pos: Vec3::new(-0.5, 1.01, 4.5),
            vel: Vec3::ZERO,
            yaw: 0.14,
            pitch: -0.1,
            grounded: true,
            flying: false,
            selected_slot: 0,
            coyote_timer: 0.0,
            jump_buffer: 0.0,
            last_space_age: 10.0,
        }
    }

    pub fn eye_pos(&self) -> Vec3 {
        self.pos + Vec3::new(0.0, EYE_HEIGHT, 0.0)
    }

    pub fn look_dir(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(self.yaw.sin() * cp, self.pitch.sin(), -self.yaw.cos() * cp).normalize()
    }

    pub fn selected_block(&self, registry: &BlockRegistry) -> BlockId {
        registry.hotbar[self.selected_slot % registry.hotbar.len()]
    }

    pub fn on_mouse_delta(&mut self, dx: f64, dy: f64) {
        const SENS: f32 = 0.0022;
        self.yaw += dx as f32 * SENS;
        self.pitch = (self.pitch - dy as f32 * SENS).clamp(-1.553, 1.553);
    }

    pub fn on_space_pressed(&mut self) {
        if self.last_space_age < 0.27 {
            self.flying = !self.flying;
            self.vel.y = 0.0;
            self.last_space_age = 10.0;
        } else {
            self.last_space_age = 0.0;
            self.jump_buffer = 0.09;
        }
    }

    pub fn select_scroll(&mut self, delta: i32, registry: &BlockRegistry) {
        let len = registry.hotbar.len() as i32;
        self.selected_slot = (self.selected_slot as i32 + delta).rem_euclid(len) as usize;
    }

    pub fn view_proj_vulkan(&self, aspect: f32) -> Mat4 {
        let eye = self.eye_pos();
        let view = Mat4::look_at_rh(eye, eye + self.look_dir(), Vec3::Y);
        let mut proj = Mat4::perspective_rh(72.0_f32.to_radians(), aspect.max(0.01), 0.08, 220.0);
        // Vulkan clip-space Y points downward; combined with VK_FRONT_FACE_COUNTER_CLOCKWISE
        // this preserves standard right-handed CCW winding.
        proj.y_axis.y *= -1.0;
        proj * view
    }

    pub fn overlaps_block(&self, b: IVec3) -> bool {
        let eps = 0.01;
        let min = Vec3::new(
            self.pos.x - PLAYER_RADIUS + eps,
            self.pos.y + eps,
            self.pos.z - PLAYER_RADIUS + eps,
        );
        let max = Vec3::new(
            self.pos.x + PLAYER_RADIUS - eps,
            self.pos.y + PLAYER_HEIGHT - eps,
            self.pos.z + PLAYER_RADIUS - eps,
        );
        let bf = b.as_vec3();
        max.x > bf.x
            && min.x < bf.x + 1.0
            && max.y > bf.y
            && min.y < bf.y + 1.0
            && max.z > bf.z
            && min.z < bf.z + 1.0
    }

    fn collides_at(world: &CubicWorld, p: Vec3) -> bool {
        let min_x = (p.x - PLAYER_RADIUS).floor() as i32;
        let max_x = (p.x + PLAYER_RADIUS - 1e-4).floor() as i32;
        let min_y = p.y.floor() as i32;
        let max_y = (p.y + PLAYER_HEIGHT - 1e-4).floor() as i32;
        let min_z = (p.z - PLAYER_RADIUS).floor() as i32;
        let max_z = (p.z + PLAYER_RADIUS - 1e-4).floor() as i32;

        for by in min_y..=max_y {
            for bz in min_z..=max_z {
                for bx in min_x..=max_x {
                    if world
                        .registry
                        .is_solid(world.get_block(IVec3::new(bx, by, bz)))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn step(&mut self, dt: f32, keys: &HashSet<KeyCode>, world: &CubicWorld) {
        self.last_space_age = (self.last_space_age + dt).min(10.0);

        let fwd = (if keys.contains(&KeyCode::KeyW) {
            1.0
        } else {
            0.0
        }) - (if keys.contains(&KeyCode::KeyS) {
            1.0
        } else {
            0.0
        });
        let right = (if keys.contains(&KeyCode::KeyD) {
            1.0
        } else {
            0.0
        }) - (if keys.contains(&KeyCode::KeyA) {
            1.0
        } else {
            0.0
        });

        let (sy, cy) = self.yaw.sin_cos();
        let mut wish = Vec3::new(sy * fwd + cy * right, 0.0, -cy * fwd + sy * right);
        if wish.length_squared() > 0.0 {
            wish = wish.normalize();
        }

        let shift = keys.contains(&KeyCode::ShiftLeft) || keys.contains(&KeyCode::ShiftRight);
        let ctrl = keys.contains(&KeyCode::ControlLeft) || keys.contains(&KeyCode::ControlRight);

        if self.flying {
            let speed = if ctrl { FLY_FAST_SPEED } else { FLY_SPEED };
            let vert = (if keys.contains(&KeyCode::Space) {
                1.0
            } else {
                0.0
            }) - (if shift { 1.0 } else { 0.0 });
            let blend = (dt * 11.0).min(1.0);
            self.vel.x += (wish.x * speed - self.vel.x) * blend;
            self.vel.z += (wish.z * speed - self.vel.z) * blend;
            self.vel.y += (vert * speed * 0.85 - self.vel.y) * blend;
            self.grounded = false;
        } else {
            let speed = if shift && fwd > 0.0 {
                SPRINT_SPEED
            } else {
                WALK_SPEED
            };
            let accel = if self.grounded { 16.0 } else { 6.5 };
            let blend = (dt * accel).min(1.0);
            self.vel.x += (wish.x * speed - self.vel.x) * blend;
            self.vel.z += (wish.z * speed - self.vel.z) * blend;

            if self.grounded {
                self.coyote_timer = 0.09;
            } else {
                self.coyote_timer = (self.coyote_timer - dt).max(0.0);
            }
            self.jump_buffer = (self.jump_buffer - dt).max(0.0);

            if (self.jump_buffer > 0.0 || keys.contains(&KeyCode::Space)) && self.coyote_timer > 0.0
            {
                self.vel.y = JUMP_SPEED;
                self.grounded = false;
                self.coyote_timer = 0.0;
                self.jump_buffer = 0.0;
            }
            self.vel.y = (self.vel.y - GRAVITY * dt).max(-48.0);
        }

        // Axis-separated AABB resolution
        let try_x = Vec3::new(self.pos.x + self.vel.x * dt, self.pos.y, self.pos.z);
        if !Self::collides_at(world, try_x) {
            self.pos.x = try_x.x;
        } else {
            self.vel.x = 0.0;
        }

        let try_z = Vec3::new(self.pos.x, self.pos.y, self.pos.z + self.vel.z * dt);
        if !Self::collides_at(world, try_z) {
            self.pos.z = try_z.z;
        } else {
            self.vel.z = 0.0;
        }

        let try_y = Vec3::new(self.pos.x, self.pos.y + self.vel.y * dt, self.pos.z);
        if !Self::collides_at(world, try_y) {
            self.pos.y = try_y.y;
            self.grounded = false;
        } else {
            if self.vel.y < 0.0 {
                self.pos.y = try_y.y.floor() + 1.0002;
                self.grounded = true;
            } else if self.vel.y > 0.0 {
                self.pos.y = (try_y.y + PLAYER_HEIGHT).floor() - PLAYER_HEIGHT - 0.0002;
            }
            self.vel.y = 0.0;
        }
    }
}

/// Six normalized clip planes for 3D cubic-chunk frustum culling (Vulkan depth [0, 1]).
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    pub fn from_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);
        let norm = |p: Vec4| -> Vec4 {
            let len = p.truncate().length().max(1e-6);
            p / len
        };
        Self {
            planes: [
                norm(r3 + r0), // left
                norm(r3 - r0), // right
                norm(r3 + r1), // bottom
                norm(r3 - r1), // top
                norm(r2),      // near (Vulkan z >= 0)
                norm(r3 - r2), // far  (Vulkan z <= w)
            ],
        }
    }

    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        for p in &self.planes {
            let px = if p.x >= 0.0 { max.x } else { min.x };
            let py = if p.y >= 0.0 { max.y } else { min.y };
            let pz = if p.z >= 0.0 { max.z } else { min.z };
            if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
                return false;
            }
        }
        true
    }
}
