//! Length-prefixed binary protocol shared by the LAN listen server and its clients.
//!
//! Every TCP frame is `[u32 LE payload length][u8 message kind][payload]`; primitives are
//! little-endian and strings are `[u16 byte length][utf-8 bytes]`. No dependencies, so a
//! future headless dedicated server can reuse this module as-is.

use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use glam::{IVec3, Vec3};

use crate::world::block::BlockId;
use crate::world::chunk::CHUNK_VOLUME;

/// Bumped whenever the wire format changes; mismatched peers are rejected on hello.
/// v2 adds the per-block `data` byte (slab/stair/log state) to edits and chunk data.
/// v3 adds `PlayerInfo::held` (the block in hand) and the `HostLeft` kick.
/// v4 syncs procedural terrain (`terrain` + `seed` on `Welcome`/`WorldReset`) and
/// records which player made a `BlockEdit` so peers can animate their arm swing.
pub const PROTOCOL_VERSION: u16 = 4;
/// TCP port a host listens on when the player does not choose one.
pub const DEFAULT_PORT: u16 = 7777;
/// UDP port a host answers LAN discovery probes on.
pub const DISCOVERY_PORT: u16 = 7778;
pub const MAX_NAME_LEN: usize = 16;
pub const MAX_PLAYERS: usize = 8;
/// Position snapshots are sent 20 times per second.
pub const SNAPSHOT_INTERVAL: f32 = 1.0 / 60.0;
/// Largest accepted frame; a `ChunkData` is ~12 KiB (blocks + data), so this leaves ample
/// headroom.
pub const MAX_FRAME_LEN: u32 = 1 << 20;
/// `PlayerInfo::flags`: the player is moving, which drives the walk animation remotely.
pub const FLAG_MOVING: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MessageKind {
    Hello = 1,
    Welcome = 2,
    Reject = 3,
    PlayerJoin = 4,
    PlayerLeave = 5,
    PlayerState = 6,
    Snapshot = 7,
    EditRequest = 8,
    BlockEdit = 9,
    ChunkData = 10,
    SyncDone = 11,
    WorldReset = 12,
    ResetRequest = 13,
    HostLeft = 14,
}

impl MessageKind {
    fn from_byte(byte: u8) -> Result<Self> {
        Ok(match byte {
            1 => Self::Hello,
            2 => Self::Welcome,
            3 => Self::Reject,
            4 => Self::PlayerJoin,
            5 => Self::PlayerLeave,
            6 => Self::PlayerState,
            7 => Self::Snapshot,
            8 => Self::EditRequest,
            9 => Self::BlockEdit,
            10 => Self::ChunkData,
            11 => Self::SyncDone,
            12 => Self::WorldReset,
            13 => Self::ResetRequest,
            14 => Self::HostLeft,
            other => bail!("unknown message kind {other}"),
        })
    }
}

/// Position and orientation of one player, as carried on the wire.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerInfo {
    pub id: u8,
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub flags: u8,
    /// Block id in the player's hand, so other players see what they hold.
    pub held: u16,
}

impl PlayerInfo {
    pub fn moving(&self) -> bool {
        self.flags & FLAG_MOVING != 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    /// Client -> host, first message on a connection.
    Hello {
        version: u16,
        name: String,
        registry_hash: u64,
    },
    /// Host -> client: accepted; chunk data and `SyncDone` follow.
    /// `terrain`/`seed` describe the generator (`world::gen::Terrain` wire
    /// form) so pristine chunks rebuild identically on the joining client.
    Welcome {
        your_id: u8,
        showcase: bool,
        players: Vec<(u8, String)>,
        terrain: u8,
        seed: u64,
    },
    /// Host -> client, then the connection is closed.
    Reject {
        reason: String,
    },
    PlayerJoin {
        id: u8,
        name: String,
    },
    PlayerLeave {
        id: u8,
    },
    /// Client -> host at 60 Hz.
    PlayerState(PlayerInfo),
    /// Host -> everyone at 60 Hz; the host itself is always id 0.
    Snapshot {
        players: Vec<PlayerInfo>,
    },
    /// Client -> host: please apply this edit (the client already predicted it).
    EditRequest {
        pos: IVec3,
        id: BlockId,
        data: u8,
    },
    /// Host -> everyone: authoritative edit. `player` is the acting player's
    /// id (the host itself is `0`), used to animate their arm swing.
    BlockEdit {
        pos: IVec3,
        id: BlockId,
        data: u8,
        flash: bool,
        player: u8,
    },
    /// Host -> one client, part of the join sync.
    ChunkData {
        coord: IVec3,
        blocks: Vec<BlockId>,
        data: Vec<u8>,
    },
    /// Host -> one client: the join sync is complete.
    SyncDone,
    /// Host -> everyone: the world was reset. `terrain`/`seed` carry the new
    /// generator (see `Welcome`), so clients rebuild the same pristine chunks.
    WorldReset {
        showcase: bool,
        terrain: u8,
        seed: u64,
    },
    /// Client -> host: ask for a world reset.
    ResetRequest,
    /// Host -> everyone: the host left the game; clients return to the menu.
    HostLeft,
}

impl Message {
    pub fn kind(&self) -> MessageKind {
        match self {
            Self::Hello { .. } => MessageKind::Hello,
            Self::Welcome { .. } => MessageKind::Welcome,
            Self::Reject { .. } => MessageKind::Reject,
            Self::PlayerJoin { .. } => MessageKind::PlayerJoin,
            Self::PlayerLeave { .. } => MessageKind::PlayerLeave,
            Self::PlayerState(_) => MessageKind::PlayerState,
            Self::Snapshot { .. } => MessageKind::Snapshot,
            Self::EditRequest { .. } => MessageKind::EditRequest,
            Self::BlockEdit { .. } => MessageKind::BlockEdit,
            Self::ChunkData { .. } => MessageKind::ChunkData,
            Self::SyncDone => MessageKind::SyncDone,
            Self::WorldReset { .. } => MessageKind::WorldReset,
            Self::ResetRequest => MessageKind::ResetRequest,
            Self::HostLeft => MessageKind::HostLeft,
        }
    }

    /// Serialises the message into a complete frame, length prefix included.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.u8(self.kind() as u8);
        match self {
            Self::Hello {
                version,
                name,
                registry_hash,
            } => {
                w.u16(*version);
                w.text(name);
                w.u64(*registry_hash);
            }
            Self::Welcome {
                your_id,
                showcase,
                players,
                terrain,
                seed,
            } => {
                w.u8(*your_id);
                w.bool(*showcase);
                w.u16(u16::try_from(players.len()).expect("player count fits in u16"));
                for (id, name) in players {
                    w.u8(*id);
                    w.text(name);
                }
                w.u8(*terrain);
                w.u64(*seed);
            }
            Self::Reject { reason } => w.text(reason),
            Self::PlayerJoin { id, name } => {
                w.u8(*id);
                w.text(name);
            }
            Self::PlayerLeave { id } => w.u8(*id),
            Self::PlayerState(info) => encode_player_info(&mut w, info),
            Self::Snapshot { players } => {
                w.u16(u16::try_from(players.len()).expect("player count fits in u16"));
                for info in players {
                    encode_player_info(&mut w, info);
                }
            }
            Self::EditRequest { pos, id, data } => {
                w.ivec3(*pos);
                w.u16(id.0);
                w.u8(*data);
            }
            Self::BlockEdit {
                pos,
                id,
                data,
                flash,
                player,
            } => {
                w.ivec3(*pos);
                w.u16(id.0);
                w.u8(*data);
                w.bool(*flash);
                w.u8(*player);
            }
            Self::ChunkData {
                coord,
                blocks,
                data,
            } => {
                w.ivec3(*coord);
                w.u16(u16::try_from(CHUNK_VOLUME).expect("chunk volume fits in u16"));
                for block in blocks {
                    w.u16(block.0);
                }
                for byte in data {
                    w.u8(*byte);
                }
            }
            Self::SyncDone => {}
            Self::WorldReset {
                showcase,
                terrain,
                seed,
            } => {
                w.bool(*showcase);
                w.u8(*terrain);
                w.u64(*seed);
            }
            Self::ResetRequest => {}
            Self::HostLeft => {}
        }
        let mut frame = Vec::with_capacity(w.bytes.len() + 4);
        frame.extend_from_slice(
            &(u32::try_from(w.bytes.len()).expect("frame length fits in u32")).to_le_bytes(),
        );
        frame.extend_from_slice(&w.bytes);
        frame
    }

    /// Decodes one frame payload, i.e. the bytes after the length prefix.
    pub fn decode(payload: &[u8]) -> Result<Self> {
        let mut r = Reader {
            bytes: payload,
            pos: 0,
        };
        let kind = MessageKind::from_byte(r.u8()?)?;
        let message = match kind {
            MessageKind::Hello => Self::Hello {
                version: r.u16()?,
                name: r.text()?,
                registry_hash: r.u64()?,
            },
            MessageKind::Welcome => {
                let your_id = r.u8()?;
                let showcase = r.bool()?;
                let count = r.u16()?;
                let mut players = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    let id = r.u8()?;
                    let name = r.text()?;
                    players.push((id, name));
                }
                let terrain = r.u8()?;
                let seed = r.u64()?;
                Self::Welcome {
                    your_id,
                    showcase,
                    players,
                    terrain,
                    seed,
                }
            }
            MessageKind::Reject => Self::Reject { reason: r.text()? },
            MessageKind::PlayerJoin => Self::PlayerJoin {
                id: r.u8()?,
                name: r.text()?,
            },
            MessageKind::PlayerLeave => Self::PlayerLeave { id: r.u8()? },
            MessageKind::PlayerState => Self::PlayerState(decode_player_info(&mut r)?),
            MessageKind::Snapshot => {
                let count = r.u16()?;
                let mut players = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    players.push(decode_player_info(&mut r)?);
                }
                Self::Snapshot { players }
            }
            MessageKind::EditRequest => Self::EditRequest {
                pos: r.ivec3()?,
                id: BlockId(r.u16()?),
                data: r.u8()?,
            },
            MessageKind::BlockEdit => Self::BlockEdit {
                pos: r.ivec3()?,
                id: BlockId(r.u16()?),
                data: r.u8()?,
                flash: r.bool()?,
                player: r.u8()?,
            },
            MessageKind::ChunkData => {
                let coord = r.ivec3()?;
                let count = r.u16()?;
                ensure!(
                    count as usize == CHUNK_VOLUME,
                    "chunk snapshot has {count} blocks, expected {CHUNK_VOLUME}"
                );
                let mut blocks = Vec::with_capacity(CHUNK_VOLUME);
                for _ in 0..count {
                    blocks.push(BlockId(r.u16()?));
                }
                let mut data = Vec::with_capacity(CHUNK_VOLUME);
                for _ in 0..count {
                    data.push(r.u8()?);
                }
                Self::ChunkData {
                    coord,
                    blocks,
                    data,
                }
            }
            MessageKind::SyncDone => Self::SyncDone,
            MessageKind::WorldReset => {
                let showcase = r.bool()?;
                let terrain = r.u8()?;
                let seed = r.u64()?;
                Self::WorldReset {
                    showcase,
                    terrain,
                    seed,
                }
            }
            MessageKind::ResetRequest => Self::ResetRequest,
            MessageKind::HostLeft => Self::HostLeft,
        };
        ensure!(
            r.pos == payload.len(),
            "{} bytes of trailing garbage in a {kind:?} frame",
            payload.len() - r.pos
        );
        Ok(message)
    }
}

/// Interpolation weight for a pose that arrived at `at`: how far past one snapshot
/// interval we are, clamped to `[0, 1]`. Beyond the interval the pose is simply the
/// newest one (the sender stalled).
pub fn snapshot_alpha(at: Instant, now: Instant) -> f32 {
    (now.saturating_duration_since(at).as_secs_f32() / SNAPSHOT_INTERVAL).clamp(0.0, 1.0)
}

/// Smallest signed rotation taking `delta` onto the equivalent angle in `(-π, π]`.
pub fn shortest_angle(delta: f32) -> f32 {
    let pi = std::f32::consts::PI;
    (delta + pi).rem_euclid(std::f32::consts::TAU) - pi
}

/// Blend two snapshots for smooth rendering: positions lerp linearly, yaw/pitch take
/// the shortest arc, flags and id come from the newer pose.
pub fn lerp_pose(from: PlayerInfo, to: PlayerInfo, t: f32) -> PlayerInfo {
    let t = t.clamp(0.0, 1.0);
    PlayerInfo {
        id: to.id,
        pos: from.pos.lerp(to.pos, t),
        yaw: from.yaw + shortest_angle(to.yaw - from.yaw) * t,
        pitch: from.pitch + (to.pitch - from.pitch) * t,
        flags: to.flags,
        held: to.held,
    }
}

fn encode_player_info(w: &mut Writer, info: &PlayerInfo) {
    w.u8(info.id);
    w.vec3(info.pos);
    w.f32(info.yaw);
    w.f32(info.pitch);
    w.u8(info.flags);
    w.u16(info.held);
}

fn decode_player_info(r: &mut Reader<'_>) -> Result<PlayerInfo> {
    Ok(PlayerInfo {
        id: r.u8()?,
        pos: r.vec3()?,
        yaw: r.f32()?,
        pitch: r.f32()?,
        flags: r.u8()?,
        held: r.u16()?,
    })
}

/// Printable, space-free, length-capped player name for the wire and LAN discovery.
pub fn sanitize_name(raw: &str) -> String {
    let mut name: String = raw
        .chars()
        .map(|c| if c.is_ascii_graphic() { c } else { '_' })
        .take(MAX_NAME_LEN)
        .collect();
    if name.is_empty() {
        name.push_str("PLAYER");
    }
    name
}

/// Reassembles length-prefixed frames from an arbitrary byte stream.
#[derive(Default)]
pub struct FrameBuffer {
    data: Vec<u8>,
}

impl FrameBuffer {
    pub fn extend(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
    }

    /// Pops the payload of the next complete frame, if one has arrived.
    pub fn next_frame(&mut self) -> Result<Option<Vec<u8>>> {
        if self.data.len() < 4 {
            return Ok(None);
        }
        let len = u32::from_le_bytes([self.data[0], self.data[1], self.data[2], self.data[3]]);
        ensure!(
            (1..=MAX_FRAME_LEN).contains(&len),
            "frame of {len} bytes is outside the accepted range"
        );
        let end = 4 + len as usize;
        if self.data.len() < end {
            return Ok(None);
        }
        let payload = self.data[4..end].to_vec();
        self.data.drain(..end);
        Ok(Some(payload))
    }
}

#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn i32(&mut self, value: i32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn f32(&mut self, value: f32) {
        self.u32(value.to_bits());
    }

    fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    fn text(&mut self, value: &str) {
        let bytes = value.as_bytes();
        let len = bytes.len().min(u16::MAX as usize);
        self.u16(u16::try_from(len).expect("length fits in u16"));
        self.bytes.extend_from_slice(&bytes[..len]);
    }

    fn vec3(&mut self, value: Vec3) {
        self.f32(value.x);
        self.f32(value.y);
        self.f32(value.z);
    }

    fn ivec3(&mut self, value: IVec3) {
        self.i32(value.x);
        self.i32(value.y);
        self.i32(value.z);
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(count)
            .context("frame length overflow")?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .with_context(|| format!("truncated frame, {count} bytes missing"))?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn bool(&mut self) -> Result<bool> {
        Ok(self.u8()? != 0)
    }

    fn text(&mut self) -> Result<String> {
        let len = self.u16()? as usize;
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }

    fn vec3(&mut self) -> Result<Vec3> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }

    fn ivec3(&mut self) -> Result<IVec3> {
        Ok(IVec3::new(self.i32()?, self.i32()?, self.i32()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(message: Message) {
        let frame = message.encode();
        // Split the stream at every possible boundary: framing must be boundary-agnostic.
        let mut inbox = FrameBuffer::default();
        let mut decoded = Vec::new();
        for cut in 0..frame.len() {
            inbox.extend(&frame[cut..cut + 1]);
            while let Some(payload) = inbox.next_frame().unwrap() {
                decoded.push(Message::decode(&payload).unwrap());
            }
        }
        assert_eq!(decoded, vec![message]);
    }

    #[test]
    fn every_message_round_trips() {
        round_trip(Message::Hello {
            version: PROTOCOL_VERSION,
            name: "steve".to_owned(),
            registry_hash: 0x1234_5678_9abc_def0,
        });
        round_trip(Message::Welcome {
            your_id: 3,
            showcase: true,
            players: vec![(0, "host".to_owned()), (3, "me".to_owned())],
            terrain: 1,
            seed: 0xDEAD_BEEF_CAFE_F00D,
        });
        round_trip(Message::Reject {
            reason: "different blocks or mods loaded".to_owned(),
        });
        round_trip(Message::PlayerJoin {
            id: 2,
            name: "alex".to_owned(),
        });
        round_trip(Message::PlayerLeave { id: 2 });
        round_trip(Message::PlayerState(PlayerInfo {
            id: 1,
            pos: Vec3::new(1.5, -2.25, 3.0),
            yaw: 0.14,
            pitch: -0.1,
            flags: FLAG_MOVING,
            held: 7,
        }));
        round_trip(Message::HostLeft);
        round_trip(Message::Snapshot {
            players: vec![
                PlayerInfo {
                    id: 0,
                    pos: Vec3::ZERO,
                    yaw: 0.0,
                    pitch: 0.0,
                    flags: 0,
                    held: 0,
                },
                PlayerInfo {
                    id: 1,
                    pos: Vec3::new(1.0, 2.0, 3.0),
                    yaw: 1.0,
                    pitch: 0.5,
                    flags: FLAG_MOVING,
                    held: 3,
                },
            ],
        });
        round_trip(Message::EditRequest {
            pos: IVec3::new(-1, 2, 3),
            id: BlockId(7),
            data: 5,
        });
        round_trip(Message::BlockEdit {
            pos: IVec3::new(5, -6, 7),
            id: BlockId(0),
            data: 0b1011,
            flash: true,
            player: 2,
        });
        round_trip(Message::ChunkData {
            coord: IVec3::new(1, -2, 3),
            blocks: (0..CHUNK_VOLUME as u16).map(BlockId).collect(),
            data: (0..CHUNK_VOLUME).map(|i| i as u8).collect(),
        });
        round_trip(Message::SyncDone);
        round_trip(Message::WorldReset {
            showcase: false,
            terrain: 1,
            seed: 42,
        });
        round_trip(Message::ResetRequest);
    }

    #[test]
    fn truncated_or_oversized_frames_are_rejected() {
        let frame = Message::PlayerLeave { id: 4 }.encode();
        assert!(Message::decode(&frame[4..frame.len() - 1]).is_err());
        assert!(Message::decode(&frame[4..]).is_ok());
        // A hostile length prefix never allocates.
        let mut inbox = FrameBuffer::default();
        inbox.extend(&u32::MAX.to_le_bytes());
        assert!(inbox.next_frame().is_err());
    }

    #[test]
    fn names_are_printable_and_capped() {
        assert_eq!(sanitize_name("steve"), "steve");
        assert_eq!(sanitize_name("steve the miner"), "steve_the_miner");
        assert_eq!(sanitize_name("\u{1b}[31m").len(), 5);
        assert_eq!(sanitize_name(""), "PLAYER");
        assert_eq!(
            sanitize_name("abcdefghijklmnopqrstuvwxyz").len(),
            MAX_NAME_LEN
        );
    }
}
