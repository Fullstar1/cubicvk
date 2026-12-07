//! First-person voxel player controller with axis-separated AABB collision,
//! sprint, jump, double-tap Space fly mode, hotbar state, and 3D frustum helpers.

use std::collections::HashSet;

use glam::{IVec3, Mat4, Vec3, Vec4};
use winit::keyboard::KeyCode;

use crate::prototype::{BlockRegistry, BlockShape};
use crate::world::block::BlockId;
use crate::world::shape::{shape_boxes, Aabb};
use crate::world::CubicWorld;

pub const PLAYER_RADIUS: f32 = 0.3;
pub const PLAYER_HEIGHT: f32 = 1.8;
pub const EYE_HEIGHT: f32 = 1.62;
pub const REACH_DISTANCE: f32 = 7.2;

const GRAVITY: f32 = 26.0;
/// Auto step-up: the tallest ledge the player walks over without jumping
/// (half a block: slabs and stair risers).
const STEP_HEIGHT: f32 = 0.5;
const JUMP_SPEED: f32 = 8.9;
const WALK_SPEED: f32 = 5.4;
const SPRINT_SPEED: f32 = 8.4;
/// LShift crouch: slower ground speed and a slightly lower camera.
const CROUCH_SPEED: f32 = 2.9;
const CROUCH_DROP: f32 = 0.22;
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
    /// LShift held while grounded: the camera sits `CROUCH_DROP` lower.
    pub crouching: bool,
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
            crouching: false,
            selected_slot: 0,
            coyote_timer: 0.0,
            jump_buffer: 0.0,
            last_space_age: 10.0,
        }
    }

    pub fn eye_pos(&self) -> Vec3 {
        let drop = if self.crouching { CROUCH_DROP } else { 0.0 };
        self.pos + Vec3::new(0.0, EYE_HEIGHT - drop, 0.0)
    }

    /// Project a world point to physical pixels through this camera's Vulkan
    /// view-projection (the same convention the HUD shader uses: `0,0` top-left).
    /// `None` when the point sits behind the camera.
    pub fn project_to_screen(&self, aspect: f32, world: Vec3, size: [f32; 2]) -> Option<[f32; 2]> {
        // The x/y projection is independent of the clip planes; only the
        // behind-the-camera test through clip.w matters here.
        let clip =
            self.view_proj_vulkan(aspect, 4096.0) * Vec4::new(world.x, world.y, world.z, 1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some([(ndc.x * 0.5 + 0.5) * size[0], (ndc.y * 0.5 + 0.5) * size[1]])
    }

    pub fn look_dir(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(self.yaw.sin() * cp, self.pitch.sin(), -self.yaw.cos() * cp).normalize()
    }

    pub fn selected_block(&self, registry: &BlockRegistry) -> BlockId {
        if registry.hotbar.is_empty() {
            BlockId::Air
        } else {
            registry.hotbar[self.selected_slot % registry.hotbar.len()]
        }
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
        if len == 0 {
            return;
        }
        self.selected_slot = (self.selected_slot as i32 + delta).rem_euclid(len) as usize;
    }

    /// `far` follows the render distance so distant chunks never clip into a
    /// straight line at the horizon.
    pub fn view_proj_vulkan(&self, aspect: f32, far: f32) -> Mat4 {
        let eye = self.eye_pos();
        let view = Mat4::look_at_rh(eye, eye + self.look_dir(), Vec3::Y);
        let mut proj =
            Mat4::perspective_rh(72.0_f32.to_radians(), aspect.max(0.01), 0.08, far.max(32.0));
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
        let min = Vec3::new(p.x - PLAYER_RADIUS, p.y, p.z - PLAYER_RADIUS);
        let max = Vec3::new(
            p.x + PLAYER_RADIUS,
            p.y + PLAYER_HEIGHT,
            p.z + PLAYER_RADIUS,
        );
        let min_x = min.x.floor() as i32;
        let max_x = (max.x - 1e-4).floor() as i32;
        let min_y = min.y.floor() as i32;
        let max_y = (max.y - 1e-4).floor() as i32;
        let min_z = min.z.floor() as i32;
        let max_z = (max.z - 1e-4).floor() as i32;

        for by in min_y..=max_y {
            for bz in min_z..=max_z {
                for bx in min_x..=max_x {
                    let cell = IVec3::new(bx, by, bz);
                    let id = world.get_block(cell);
                    if !world.registry.is_solid(id) {
                        continue;
                    }
                    let proto = world.registry.get(id);
                    if proto.shape == BlockShape::Cube {
                        return true;
                    }
                    // Slab/stair: overlap the player box with the real geometry so you
                    // can stand on a half slab and walk under a stair step.
                    for box_ in shape_boxes(proto.shape, world.get_data(cell))
                        .into_iter()
                        .flatten()
                    {
                        let b = box_.at(cell);
                        if max.x > b.min[0]
                            && min.x < b.max[0]
                            && max.y > b.min[1]
                            && min.y < b.max[1]
                            && max.z > b.min[2]
                            && min.z < b.max[2]
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Walk up a ledge no taller than `STEP_HEIGHT` when a horizontal move is
    /// blocked: retry the same move raised by the smallest clearance that fits,
    /// scanning in `1/16 m` increments. Only while grounded — jumping into a wall
    /// never teleports upward, and a low ceiling keeps the step from fitting.
    fn step_up(&mut self, world: &CubicWorld, blocked: Vec3) -> bool {
        if !self.grounded || self.flying {
            return false;
        }
        const INCREMENTS: u32 = 8;
        for i in 1..=INCREMENTS {
            let lift = i as f32 * (STEP_HEIGHT / INCREMENTS as f32);
            let candidate = Vec3::new(blocked.x, self.pos.y + lift, blocked.z);
            if !Self::collides_at(world, candidate) {
                self.pos = candidate;
                return true;
            }
        }
        false
    }

    /// Highest solid top the feet can rest on between `feet.y` (new, penetrating) and
    /// `prev_y` (old, above the surface), scanning the XZ footprint. Falls back to the
    /// cell top under the feet, matching full-cube behaviour.
    fn support_height(world: &CubicWorld, feet: Vec3, prev_y: f32) -> f32 {
        let px_min = feet.x - PLAYER_RADIUS;
        let px_max = feet.x + PLAYER_RADIUS;
        let pz_min = feet.z - PLAYER_RADIUS;
        let pz_max = feet.z + PLAYER_RADIUS;
        let min_x = px_min.floor() as i32;
        let max_x = (px_max - 1e-4).floor() as i32;
        let min_z = pz_min.floor() as i32;
        let max_z = (pz_max - 1e-4).floor() as i32;
        let y_lo = feet.y.floor() as i32;
        let y_hi = (prev_y.ceil() as i32).max(y_lo);

        let mut best: Option<f32> = None;
        for by in y_lo..=y_hi {
            for bz in min_z..=max_z {
                for bx in min_x..=max_x {
                    let cell = IVec3::new(bx, by, bz);
                    let id = world.get_block(cell);
                    if !world.registry.is_solid(id) {
                        continue;
                    }
                    let proto = world.registry.get(id);
                    let boxes = if proto.shape == BlockShape::Cube {
                        [Some(Aabb::FULL), None]
                    } else {
                        shape_boxes(proto.shape, world.get_data(cell))
                    };
                    for box_ in boxes.into_iter().flatten() {
                        let b = box_.at(cell);
                        if px_max <= b.min[0]
                            || px_min >= b.max[0]
                            || pz_max <= b.min[2]
                            || pz_min >= b.max[2]
                        {
                            continue;
                        }
                        let top = b.max[1];
                        if top <= prev_y + 1e-3 && top + 1e-3 >= feet.y {
                            best = Some(best.map_or(top, |b: f32| b.max(top)));
                        }
                    }
                }
            }
        }
        best.unwrap_or_else(|| feet.y.floor() + 1.0)
    }

    /// Lowest solid bottom the head hits while moving up; falls back to the cell floor
    /// under the head (the full-cube formula).
    fn ceiling_bottom(world: &CubicWorld, feet: Vec3) -> f32 {
        let head_top = feet.y + PLAYER_HEIGHT;
        let px_min = feet.x - PLAYER_RADIUS;
        let px_max = feet.x + PLAYER_RADIUS;
        let pz_min = feet.z - PLAYER_RADIUS;
        let pz_max = feet.z + PLAYER_RADIUS;
        let min_x = px_min.floor() as i32;
        let max_x = (px_max - 1e-4).floor() as i32;
        let min_z = pz_min.floor() as i32;
        let max_z = (pz_max - 1e-4).floor() as i32;
        let y_lo = feet.y.floor() as i32;
        let y_hi = head_top.ceil() as i32;

        let mut best: Option<f32> = None;
        for by in y_lo..=y_hi {
            for bz in min_z..=max_z {
                for bx in min_x..=max_x {
                    let cell = IVec3::new(bx, by, bz);
                    let id = world.get_block(cell);
                    if !world.registry.is_solid(id) {
                        continue;
                    }
                    let proto = world.registry.get(id);
                    let boxes = if proto.shape == BlockShape::Cube {
                        [Some(Aabb::FULL), None]
                    } else {
                        shape_boxes(proto.shape, world.get_data(cell))
                    };
                    for box_ in boxes.into_iter().flatten() {
                        let b = box_.at(cell);
                        if px_max <= b.min[0]
                            || px_min >= b.max[0]
                            || pz_max <= b.min[2]
                            || pz_min >= b.max[2]
                        {
                            continue;
                        }
                        let bottom = b.min[1];
                        if bottom <= head_top + 1e-3 && bottom >= feet.y - 1e-3 {
                            best = Some(best.map_or(bottom, |b: f32| b.min(bottom)));
                        }
                    }
                }
            }
        }
        best.unwrap_or_else(|| head_top.floor() - PLAYER_HEIGHT)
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
            self.crouching = false;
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
            // LCtrl sprints forward; LShift crouches (camera lower, slower walk).
            self.crouching = self.grounded && shift;
            let speed = if ctrl && fwd > 0.0 {
                SPRINT_SPEED
            } else if self.crouching {
                CROUCH_SPEED
            } else {
                WALK_SPEED
            };
            let accel = if self.grounded { 6.0 } else { 3.0 };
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

        // Axis-separated AABB resolution, with a half-block step-up assist: walking
        // into a slab or a stair riser climbs it instead of stopping.
        let try_x = Vec3::new(self.pos.x + self.vel.x * dt, self.pos.y, self.pos.z);
        if !Self::collides_at(world, try_x) {
            self.pos.x = try_x.x;
        } else if !self.step_up(world, try_x) {
            self.vel.x = 0.0;
        }

        let try_z = Vec3::new(self.pos.x, self.pos.y, self.pos.z + self.vel.z * dt);
        if !Self::collides_at(world, try_z) {
            self.pos.z = try_z.z;
        } else if !self.step_up(world, try_z) {
            self.vel.z = 0.0;
        }

        let try_y = Vec3::new(self.pos.x, self.pos.y + self.vel.y * dt, self.pos.z);
        if !Self::collides_at(world, try_y) {
            self.pos.y = try_y.y;
            self.grounded = false;
        } else {
            if self.vel.y < 0.0 {
                // Land on the real surface top (slab top, stair tread, cell top).
                self.pos.y = Self::support_height(world, try_y, self.pos.y) + 0.0002;
                self.grounded = true;
            } else if self.vel.y > 0.0 {
                self.pos.y = Self::ceiling_bottom(world, try_y) - 0.0002 - PLAYER_HEIGHT;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prototype::BlockRegistry;
    use crate::world::block::BlockId;
    use crate::world::shape::SLAB_BOTTOM;
    use std::sync::Arc;

    fn world_with_ground(cells: &[IVec3]) -> CubicWorld {
        let mut world = CubicWorld::new(false, Arc::new(BlockRegistry::builtin()));
        world.reset_with_terrain(false, crate::world::gen::Terrain::Flat);
        for &cell in cells {
            world.set_block(cell, BlockId::Grass, false);
        }
        world
    }

    fn walking(yaw: f32) -> (HashSet<KeyCode>, Player) {
        let mut keys = HashSet::new();
        keys.insert(KeyCode::KeyW);
        let mut player = Player::new();
        player.yaw = yaw;
        player.grounded = true;
        (keys, player)
    }

    #[test]
    fn walking_into_a_slab_climbs_it_without_jumping() {
        let mut world = world_with_ground(&[
            IVec3::new(0, 0, 0),
            IVec3::new(1, 0, 0),
            IVec3::new(2, 0, 0),
            IVec3::new(3, 0, 0),
        ]);
        world.set_block_data(IVec3::new(1, 1, 0), BlockId::Slab, SLAB_BOTTOM, false);
        let (keys, mut player) = walking(std::f32::consts::FRAC_PI_2); // forward = +X
        player.pos = Vec3::new(0.5, 1.01, 0.5);
        let mut peak = player.pos.y;
        for _ in 0..120 {
            player.step(1.0 / 60.0, &keys, &world);
            peak = peak.max(player.pos.y);
        }
        assert!(
            player.pos.x > 1.2,
            "walked over the slab, x = {}",
            player.pos.x
        );
        assert!(peak > 1.4, "stepped onto the slab, peak y = {peak}");
    }

    #[test]
    fn walking_into_a_full_block_does_not_step_up() {
        let mut world = world_with_ground(&[
            IVec3::new(0, 0, 0),
            IVec3::new(1, 0, 0),
            IVec3::new(2, 0, 0),
        ]);
        world.set_block(IVec3::new(1, 1, 0), BlockId::Stone, false);
        let (keys, mut player) = walking(std::f32::consts::FRAC_PI_2); // forward = +X
        player.pos = Vec3::new(0.5, 1.01, 0.5);
        let mut peak = player.pos.y;
        for _ in 0..60 {
            player.step(1.0 / 60.0, &keys, &world);
            peak = peak.max(player.pos.y);
        }
        assert!(
            player.pos.x < 1.0,
            "must stay in front of the wall, x = {}",
            player.pos.x
        );
        assert!(
            peak < 1.2,
            "must not teleport onto the wall, peak y = {peak}"
        );
    }

    #[test]
    fn walking_speed_builds_up_gradually_instead_of_snapping() {
        let cells: Vec<IVec3> = (0..16).map(|x| IVec3::new(x, 0, 0)).collect();
        let world = world_with_ground(&cells);
        let (keys, mut player) = walking(std::f32::consts::FRAC_PI_2); // forward = +X
        player.pos = Vec3::new(0.5, 1.0, 0.5);
        player.step(1.0 / 60.0, &keys, &world);
        assert!(
            player.vel.x > 0.0 && player.vel.x < WALK_SPEED * 0.15,
            "first tick must only start the ramp, got {}",
            player.vel.x
        );
        for _ in 0..120 {
            player.step(1.0 / 60.0, &keys, &world);
        }
        assert!(
            player.vel.x > WALK_SPEED * 0.9,
            "after two seconds the ramp must reach walking speed, got {}",
            player.vel.x
        );
    }

    #[test]
    fn stairs_can_be_climbed_from_the_front_in_two_half_block_steps() {
        let mut world = world_with_ground(&[
            IVec3::new(0, 0, 1),
            IVec3::new(0, 0, 0),
            IVec3::new(0, 0, -1),
            IVec3::new(0, 0, -2),
        ]);
        // data 0: ascends toward -Z, so the player walks north (yaw = 0).
        world.set_block_data(IVec3::new(0, 1, 0), BlockId::Stairs, 0, false);
        let (keys, mut player) = walking(0.0);
        player.pos = Vec3::new(0.5, 1.01, 1.5);
        let mut peak = player.pos.y;
        for _ in 0..180 {
            player.step(1.0 / 60.0, &keys, &world);
            peak = peak.max(player.pos.y);
        }
        assert!(
            player.pos.z < 0.5,
            "walked up and past the stair, z = {}",
            player.pos.z
        );
        assert!(peak > 1.9, "reached the upper tread, peak y = {peak}");
    }

    #[test]
    fn nametag_projection_maps_world_points_to_pixels_and_hides_what_is_behind() {
        let mut player = Player::new();
        player.pos = Vec3::new(0.0, 1.0, 0.0);
        player.yaw = 0.0; // looking down -Z
        player.pitch = 0.0;
        let size = [1280.0, 720.0];
        let aspect = 16.0 / 9.0;
        let eye_ahead = Vec3::new(0.0, 1.0 + EYE_HEIGHT, -5.0); // straight ahead at eye height
        let centre = player
            .project_to_screen(aspect, eye_ahead, size)
            .expect("in front of the camera");
        assert!(
            (centre[0] - 640.0).abs() < 1.0 && (centre[1] - 360.0).abs() < 1.0,
            "eye-level point ahead lands at the screen centre, got {centre:?}"
        );
        let above = player
            .project_to_screen(aspect, eye_ahead + Vec3::Y, size)
            .unwrap();
        let below = player
            .project_to_screen(aspect, eye_ahead - Vec3::Y, size)
            .unwrap();
        assert!(
            above[1] < centre[1],
            "higher world points draw higher on screen"
        );
        assert!(
            below[1] > centre[1],
            "lower world points draw lower on screen"
        );
        let behind = player
            .project_to_screen(aspect, Vec3::new(0.0, 1.0, 5.0), size)
            .is_none();
        assert!(behind, "points behind the camera are hidden");
    }
}
