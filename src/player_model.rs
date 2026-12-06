//! Blocky humanoid (head, torso, two arms, two legs) for remote LAN players. The rig is
//! rebuilt from the latest pose every frame into plain world-space cube quads, so it
//! renders through the existing voxel pipeline and is lit and fogged exactly like terrain.
//! Skins are 16x16 procedural texture layers appended after the block layers.

use glam::Vec3;

use crate::player::PLAYER_HEIGHT;
use crate::prototype::BlockShape;
use crate::world::mesher::{face_uv, FaceDef, VoxelVertex, FACES};
use crate::world::shape::shape_boxes;

/// Texture layers per skin: face, hair, shirt, arm, leg.
pub const SKIN_PARTS: u32 = 5;
/// Colour variants (skin tone x shirt colour), cycled through by player id.
pub const SKIN_VARIANTS: u32 = 6;
/// Texture-array layers reserved for player skins after the block layers.
pub const PLAYER_LAYER_COUNT: u32 = SKIN_PARTS * SKIN_VARIANTS;

/// One model pixel: the 32 px tall rig is scaled to the collision height.
const PX: f32 = PLAYER_HEIGHT / 32.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkinLayers {
    pub face: u32,
    pub hair: u32,
    pub shirt: u32,
    pub arm: u32,
    pub leg: u32,
}

/// Layers of `player_id`'s skin variant, placed right after the `block_layers` block
/// textures of the shared texture array.
pub fn skin_layers(block_layers: u32, player_id: u8) -> SkinLayers {
    let base = block_layers + (u32::from(player_id) % SKIN_VARIANTS) * SKIN_PARTS;
    SkinLayers {
        face: base,
        hair: base + 1,
        shirt: base + 2,
        arm: base + 3,
        leg: base + 4,
    }
}

/// Orientation and walk cycle of one remote player.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pose {
    /// Same convention as `Player::yaw`: 0 looks towards -Z, growing towards +X.
    pub yaw: f32,
    /// Torso and limb yaw. Trails `yaw` through a dead zone (see `lagged_body_yaw`)
    /// so the body only turns once the head has led it far enough.
    pub body_yaw: f32,
    /// Head tilt; positive looks up, like `Player::pitch`.
    pub pitch: f32,
    /// Leg swing angle in radians; the arms swing by the same amount the other way.
    pub swing: f32,
}

/// A rigid box of the rig in model pixels, rotated around `pivot`.
struct Part {
    min: [f32; 3],
    size: [f32; 3],
    pivot: [f32; 3],
    rot_x: f32,
    rot_y: f32,
    /// Texture layer per face in mesher order: +Y, -Y, +X, -X, +Z, -Z.
    layers: [u32; 6],
}

impl Part {
    /// World-space (rig-pixel) positions of the face's four corners: the part
    /// swings about its own pivot, then the whole swung position is carried
    /// around the body's vertical axis, so limbs orbit the torso instead of
    /// spinning in place when the body turns.
    fn corners(&self, face: &FaceDef) -> [[f32; 3]; 4] {
        let (sin_x, cos_x) = self.rot_x.sin_cos();
        let (sin_y, cos_y) = self.rot_y.sin_cos();
        let mut out = [[0.0; 3]; 4];
        for (corner, unit) in out.iter_mut().zip(face.corners) {
            let x = self.min[0] + unit[0] as f32 * self.size[0] - self.pivot[0];
            let y = self.min[1] + unit[1] as f32 * self.size[1] - self.pivot[1];
            let z = self.min[2] + unit[2] as f32 * self.size[2] - self.pivot[2];
            let swung_y = y * cos_x - z * sin_x;
            let swung_z = y * sin_x + z * cos_x;
            // Absolute rig position after the swing: the body turn rotates it
            // about the model's vertical axis (x = z = 0), not about the
            // limb's own pivot.
            let ax = self.pivot[0] + x;
            let az = self.pivot[2] + swung_z;
            *corner = [
                ax * cos_y + az * sin_y,
                self.pivot[1] + swung_y,
                -ax * sin_y + az * cos_y,
            ];
        }
        out
    }
}

/// Body yaw for a head at `head` given the body's previous angle: inside the dead
/// zone the body holds still; past it the body trails the head by exactly the zone,
/// so small look-arounds never twist the torso.
pub fn lagged_body_yaw(body: f32, head: f32, dead_zone: f32) -> f32 {
    let diff = crate::net::protocol::shortest_angle(head - body);
    if diff.abs() <= dead_zone {
        body
    } else {
        body + diff - dead_zone * diff.signum()
    }
}

/// Appends the boxes of a player standing with their feet at `feet`, facing `pose`.
/// `held` are the per-face texture layers of the block in their right hand
/// (mesher order: +Y, -Y, +X, -X, +Z, -Z); `None` draws no held block.
#[allow(clippy::cast_possible_truncation)] // face_index is 0-5, always fits in u32
pub fn build_player_mesh(
    feet: Vec3,
    pose: &Pose,
    skin: &SkinLayers,
    held: Option<[u32; 6]>,
    out: &mut Vec<VoxelVertex>,
) {
    let head = Part {
        min: [-4.0, 24.0, -4.0],
        size: [8.0, 8.0, 8.0],
        pivot: [0.0, 24.0, 0.0],
        rot_x: pose.pitch,
        // Turning by -yaw maps the rig's -Z front onto `Player::look_dir`.
        rot_y: -pose.yaw,
        layers: [
            skin.hair, skin.hair, skin.hair, skin.hair, skin.hair, skin.face,
        ],
    };
    let torso = Part {
        min: [-4.0, 12.0, -2.0],
        size: [8.0, 12.0, 4.0],
        pivot: [0.0, 12.0, 0.0],
        rot_x: 0.0,
        rot_y: -pose.body_yaw,
        layers: [skin.shirt; 6],
    };
    let arm = |x: f32, rot_x: f32| Part {
        min: [x, 12.0, -2.0],
        size: [4.0, 12.0, 4.0],
        pivot: [x + 2.0, 22.0, 0.0],
        rot_x,
        rot_y: -pose.body_yaw,
        layers: [skin.arm; 6],
    };
    let leg = |x: f32, rot_x: f32| Part {
        min: [x, 0.0, -2.0],
        size: [4.0, 12.0, 4.0],
        pivot: [x + 2.0, 12.0, 0.0],
        rot_x,
        rot_y: -pose.body_yaw,
        layers: [skin.leg; 6],
    };
    // The block rides the right hand: a 16-rig-pixel cube centred just forward
    // of the hand, swung by the arm and carried around the body with it.
    let held_part = held.map(|layers| Part {
        min: [-2.0, 6.0, -16.0],
        size: [16.0, 16.0, 16.0],
        pivot: [6.0, 22.0, 0.0],
        rot_x: -pose.swing,
        rot_y: -pose.body_yaw,
        layers,
    });
    let standing = [
        head,
        torso,
        arm(-8.0, pose.swing),
        arm(4.0, -pose.swing),
        leg(-4.0, -pose.swing),
        leg(0.0, pose.swing),
    ];
    for part in standing.iter().chain(held_part.iter()) {
        for (face_index, face) in FACES.iter().enumerate() {
            let corners = part.corners(face);
            for index in [0, 1, 2, 0, 2, 3] {
                let corner = corners[index];
                out.push(VoxelVertex {
                    pos: [
                        feet.x + corner[0] * PX,
                        feet.y + corner[1] * PX,
                        feet.z + corner[2] * PX,
                    ],
                    uv: face.uvs[index],
                    layer: part.layers[face_index] as f32,
                    packed_face: face_index as f32,
                    ao: 1.0,
                });
            }
        }
    }
}

/// First-person viewmodel of the selected block, glued to the camera (slightly right
/// and below centre, `0.55 m` ahead). Full cubes draw as one box exactly like before;
/// slabs and stairs draw their real shape boxes. `layers` is `[top, bottom, side]`.
/// Appends to the shared voxel buffer and returns the `(start, len)` range for the
/// dynamic draw.
#[allow(clippy::cast_possible_truncation)]
pub fn build_hand_mesh(
    cam_pos: Vec3,
    look_dir: Vec3,
    layers: [u32; 3],
    shape: BlockShape,
    data: u8,
    // Swing phase in [0, 1]: 0 and 1 rest, 0.5 is the mid-swing pose.
    swing: f32,
    out: &mut Vec<VoxelVertex>,
) -> (u32, u32) {
    let forward = if look_dir.length_squared() < 1e-6 {
        Vec3::new(0.0, 0.0, -1.0)
    } else {
        look_dir.normalize()
    };
    let right = {
        let r = forward.cross(Vec3::Y);
        if r.length_squared() < 1e-6 {
            Vec3::X
        } else {
            r.normalize()
        }
    };
    let up = right.cross(forward);
    let back = -forward; // FACES' local +Z; (right, up, back) stays right-handed
                         // Break/place swing: the held block lunges at the aimed spot —
                         // a sharp 110° tilt about the view-right axis, pivoting on its
                         // bottom edge, plus a short slide forward and toward the view
                         // center; phase 0 and 1 rest, 0.5 is the peak, then it snaps
                         // straight back.
    let pump = (swing.clamp(0.0, 1.0) * std::f32::consts::PI).sin();
    let angle = pump * 110.0_f32.to_radians();
    let h = 0.14; // 0.28 m cube
    let pivot = -up * h; // bottom edge the tilt rotates around
    let center = cam_pos
        + forward * (0.55 + pump * 0.14)
        + right * (0.30 * (1.0 - 0.35 * pump))
        - up * (0.24 + pump * 0.05);
    let start = u32::try_from(out.len()).expect("vertex count fits in u32");
    for box_ in shape_boxes(shape, data).into_iter().flatten() {
        for face in FACES.iter() {
            // Light by where the face actually points in the world, not its camera-space slot.
            let wn = right * face.normal[0] as f32
                + up * face.normal[1] as f32
                + back * face.normal[2] as f32;
            let packed = if wn.y.abs() >= wn.x.abs() && wn.y.abs() >= wn.z.abs() {
                if wn.y > 0.0 {
                    0.0
                } else {
                    1.0
                }
            } else if wn.x.abs() >= wn.z.abs() {
                if wn.x > 0.0 {
                    2.0
                } else {
                    3.0
                }
            } else if wn.z > 0.0 {
                4.0
            } else {
                5.0
            };
            // Every face samples the layer that matches its direction: grass gets
            // dirt underneath, logs get end grain on the caps and bark on the sides.
            let layer = match face.normal[1] {
                1 => layers[0],
                -1 => layers[1],
                _ => layers[2],
            };
            for index in [0, 1, 2, 0, 2, 3] {
                let corner = face.corners[index];
                let unit = |axis: usize| -> f32 {
                    if corner[axis] == 1 {
                        box_.max[axis]
                    } else {
                        box_.min[axis]
                    }
                };
                let lx = (unit(0) - 0.5) * 2.0 * h;
                let ly = (unit(1) - 0.5) * 2.0 * h;
                let lz = (unit(2) - 0.5) * 2.0 * h;
                // Tilt about the right axis through the bottom pivot: the top
                // of the block swings toward the aim point.
                let rel = right * lx + up * ly + back * lz - pivot;
                let (sin_a, cos_a) = (angle.sin(), angle.cos());
                let rotated =
                    rel * cos_a - right.cross(rel) * sin_a + right * right.dot(rel) * (1.0 - cos_a);
                let world = center + pivot + rotated;
                out.push(VoxelVertex {
                    pos: [world.x, world.y, world.z],
                    uv: face_uv(face, index, corner, [unit(0), unit(1), unit(2)]),
                    layer: layer as f32,
                    packed_face: packed,
                    ao: 1.0,
                });
            }
        }
    }
    let end = u32::try_from(out.len()).expect("vertex count fits in u32");
    (start, end - start)
}

type Rgb = [f32; 3];

const SKIN_TONES: [Rgb; 2] = [[236.0, 196.0, 160.0], [152.0, 106.0, 72.0]];
const HAIR_TONES: [Rgb; 2] = [[56.0, 40.0, 30.0], [222.0, 200.0, 130.0]];
const SHIRTS: [Rgb; 3] = [
    [44.0, 128.0, 196.0],
    [196.0, 76.0, 64.0],
    [72.0, 164.0, 96.0],
];
const PANTS: Rgb = [54.0, 62.0, 96.0];
const SHOES: Rgb = [42.0, 34.0, 32.0];
const EYE_WHITE: Rgb = [245.0, 245.0, 240.0];
const EYE_DARK: Rgb = [36.0, 40.0, 56.0];

#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)] // rgb components are 0..255
fn put(buf: &mut [u8], layer: u32, x: u32, y: u32, rgb: Rgb) {
    let index = ((layer * 256 + y * 16 + x) * 4) as usize;
    buf[index..index + 4].copy_from_slice(&[rgb[0] as u8, rgb[1] as u8, rgb[2] as u8, 255]);
}

/// Deterministic +-6% brightness jitter so flat areas still read as fabric or skin.
fn jitter(rgb: Rgb, x: u32, y: u32, salt: u32) -> Rgb {
    let factor = 0.94 + 0.02 * ((x * 7 + y * 13 + salt * 5) % 7) as f32;
    [rgb[0] * factor, rgb[1] * factor, rgb[2] * factor]
}

fn scaled(rgb: Rgb, factor: f32) -> Rgb {
    [rgb[0] * factor, rgb[1] * factor, rgb[2] * factor]
}

/// Paints every skin variant into `buf`, starting at texture layer `first_layer`.
pub fn paint_skin_layers(buf: &mut [u8], first_layer: u32) {
    for variant in 0..SKIN_VARIANTS {
        let tone = (variant % 2) as usize;
        let skin = SKIN_TONES[tone];
        let hair = HAIR_TONES[tone];
        let shirt = SHIRTS[(variant / 2) as usize];
        let base = first_layer + variant * SKIN_PARTS;
        for y in 0..16u32 {
            for x in 0..16u32 {
                // Face: hair line on top, two eyes looking forward, a mouth.
                let mut face = jitter(skin, x, y, 1);
                if y < 2 || (y == 2 && !(2..=13).contains(&x)) {
                    face = jitter(hair, x, y, 2);
                } else if (y == 4 || y == 5) && ((4..=5).contains(&x) || (10..=11).contains(&x)) {
                    let pupil = y == 5 && (x == 5 || x == 10);
                    face = if pupil { EYE_DARK } else { EYE_WHITE };
                } else if y == 10 && (6..=9).contains(&x) {
                    face = scaled(skin, 0.72);
                }
                put(buf, base, x, y, face);

                // Hair: dense thatch with a lighter highlight band.
                let highlight = y == 3 && (3..=12).contains(&x);
                let top = if highlight { scaled(hair, 1.25) } else { hair };
                put(buf, base + 1, x, y, jitter(top, x, y, 3));

                // Shirt: collar at the top, hem at the bottom.
                let body = if y < 2 || y == 15 {
                    scaled(shirt, 0.72)
                } else {
                    shirt
                };
                put(buf, base + 2, x, y, jitter(body, x, y, 4));

                // Arm: short sleeve, bare skin below.
                let limb = if y < 4 {
                    jitter(shirt, x, y, 5)
                } else {
                    jitter(skin, x, y, 6)
                };
                put(buf, base + 3, x, y, limb);

                // Leg: trousers with a shoe.
                let leg = if y >= 12 {
                    jitter(SHOES, x, y, 7)
                } else {
                    jitter(PANTS, x, y, 8)
                };
                put(buf, base + 4, x, y, leg);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rig_spans_the_collision_height_and_is_centred_above_the_feet() {
        let skin = skin_layers(35, 3);
        let pose = Pose {
            yaw: 0.0,
            body_yaw: 0.0,
            pitch: 0.0,
            swing: 0.0,
        };
        let mut mesh = Vec::new();
        build_player_mesh(Vec3::new(10.0, 2.0, -3.0), &pose, &skin, None, &mut mesh);
        // 6 boxes x 6 faces x 6 vertices.
        assert_eq!(mesh.len(), 6 * 6 * 6);
        let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
        for vertex in &mesh {
            min_y = min_y.min(vertex.pos[1]);
            max_y = max_y.max(vertex.pos[1]);
        }
        assert!((min_y - 2.0).abs() < 1e-4, "feet at y=2, got {min_y}");
        assert!(
            (max_y - 2.0 - PLAYER_HEIGHT).abs() < 1e-4,
            "head at 2 + height"
        );
        // Every vertex references a skin layer of the variant.
        for vertex in &mesh {
            let layer = vertex.layer as u32;
            assert!((skin.face..skin.leg + 1).contains(&layer));
        }
    }

    #[test]
    fn hand_mesh_samples_the_layer_that_matches_each_face() {
        // Grass: top green, dirt underneath, grass-side around the middle.
        let layers = [0, 2, 1];
        let mut mesh = Vec::new();
        build_hand_mesh(
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -1.0),
            layers,
            BlockShape::Cube,
            0,
            0.0,
            &mut mesh,
        );
        // FACES order: +Y, -Y, +X, -X, +Z, -Z — six vertices per face.
        assert_eq!(mesh.len(), 6 * 6);
        for (face_index, face) in FACES.iter().enumerate() {
            let want = match face.normal[1] {
                1 => layers[0],
                -1 => layers[1],
                _ => layers[2],
            };
            for vertex in &mesh[face_index * 6..face_index * 6 + 6] {
                assert_eq!(
                    vertex.layer as u32, want,
                    "face {face_index} must sample its own layer"
                );
            }
        }
    }

    #[test]
    fn yaw_turns_the_face_towards_the_look_direction() {
        let skin = skin_layers(0, 0);
        let facing = Pose {
            yaw: std::f32::consts::FRAC_PI_2, // look_dir = +X
            ..Default::default()
        };
        let mut mesh = Vec::new();
        build_player_mesh(Vec3::ZERO, &facing, &skin, None, &mut mesh);
        // Front (-Z) face of the head is the 6th face of the 1st box.
        let face_front = &mesh[5 * 6..6 * 6];
        let mean_x: f32 = face_front.iter().map(|v| v.pos[0]).sum::<f32>() / 6.0;
        assert!(
            mean_x > 0.2,
            "face should point towards +X, mean x = {mean_x}"
        );
    }

    #[test]
    fn body_yaw_lags_the_head_only_past_the_dead_zone() {
        // Inside the zone (a 15-degree dead band) the body holds its angle.
        let dead = std::f32::consts::PI / 12.0;
        assert_eq!(lagged_body_yaw(1.0, 1.2, dead), 1.0);
        // Past it the body trails the head by exactly the zone.
        let head = 1.6;
        let body = lagged_body_yaw(1.0, head, dead);
        assert!((body - (head - dead)).abs() < 1e-6, "trail by the zone");
        // Across the -pi/pi seam the turn takes the short way round.
        let body0 = -std::f32::consts::PI + 0.05;
        let head = std::f32::consts::PI - 0.5;
        let wrapped = lagged_body_yaw(body0, head, dead);
        let expect = body0 - 0.55 + dead;
        assert!(
            (wrapped - expect).abs() < 1e-4,
            "short-way wrap, got {wrapped}, want {expect}"
        );
    }

    #[test]
    fn limbs_orbit_the_body_axis_when_the_body_turns() {
        // A quarter turn must swing the limbs around the torso's vertical axis,
        // not spin each limb in place around its own pivot.
        let skin = skin_layers(35, 3);
        let pose = Pose {
            yaw: 0.0,
            body_yaw: std::f32::consts::FRAC_PI_2,
            pitch: 0.0,
            swing: 0.0,
        };
        let mut mesh = Vec::new();
        build_player_mesh(Vec3::ZERO, &pose, &skin, None, &mut mesh);
        // Left arm: part index 2, 36 vertices (6 faces x 6).
        let arm = &mesh[2 * 36..3 * 36];
        let mean_x = arm.iter().map(|v| v.pos[0]).sum::<f32>() / arm.len() as f32;
        let mean_z = arm.iter().map(|v| v.pos[2]).sum::<f32>() / arm.len() as f32;
        // The arm's pivot is 6 rig-pixels left of the axis; after the turn it
        // must sit ON the axis (x = 0) and 6 pixels behind it (z = -6px).
        assert!(
            mean_x.abs() < 1e-3,
            "limb should orbit onto the body axis, mean x = {mean_x}"
        );
        assert!(
            (mean_z + 6.0 * PX).abs() < 1e-3,
            "limb should orbit to -Z, mean z = {mean_z}"
        );
    }

    #[test]
    fn held_block_adds_a_box_in_the_right_hand() {
        let skin = skin_layers(35, 3);
        let pose = Pose {
            yaw: 0.0,
            body_yaw: 0.0,
            pitch: 0.0,
            swing: 0.0,
        };
        let mut bare = Vec::new();
        build_player_mesh(Vec3::ZERO, &pose, &skin, None, &mut bare);
        assert_eq!(bare.len(), 6 * 6 * 6, "six boxes without a held block");
        let mut held = Vec::new();
        build_player_mesh(
            Vec3::ZERO,
            &pose,
            &skin,
            Some([1, 2, 3, 3, 3, 3]),
            &mut held,
        );
        assert_eq!(held.len(), 7 * 6 * 6, "one extra box, six faces");
        // The held block uses exactly the layers it was given.
        for vertex in &held[7 * 6 * 6 - 6 * 6..] {
            assert!((1..=3).contains(&(vertex.layer as u32)));
        }
    }

    #[test]
    fn skins_are_opaque_and_differ_between_variants() {
        let mut buf = vec![0u8; 16 * 16 * PLAYER_LAYER_COUNT as usize * 4];
        paint_skin_layers(&mut buf, 0);
        assert!(buf.chunks_exact(4).all(|rgba| rgba[3] == 255));
        let layer = |index: usize| &buf[index * 16 * 16 * 4..(index + 1) * 16 * 16 * 4];
        // Variant 0 and 1 share no shirt colour (shirts differ per variant / 2).
        assert_ne!(layer(2), layer(2 + SKIN_PARTS as usize * 2));
    }
}
