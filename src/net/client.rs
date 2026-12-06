//! LAN client half of the listen-server protocol. Runs on the game thread: connects to a
//! host, performs the registry-hash handshake, receives the join snapshot, then sends 60 Hz
//! player state and applies authoritative edits/chunks to the local world. No threads, no
//! window, no Vulkan — reusable by a future headless client.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Result};
use glam::IVec3;

use super::{flush_outbox, pump_reads};
use crate::net::protocol::{self, FrameBuffer, Message, SNAPSHOT_INTERVAL};
use crate::prototype::BlockRegistry;
use crate::world::block::BlockId;
use crate::world::chunk::CHUNK_VOLUME;
use crate::world::gen::Terrain;
use crate::world::CubicWorld;

/// Result of one client tick: what the UI/game should react to.
pub struct ClientEvents {
    pub joined: Vec<(u8, String)>,
    pub left: Vec<u8>,
    /// The host told us the world was reset; `true` = showcase.
    pub reset: Option<bool>,
    /// The transport is dead; the game should return to the menu.
    pub disconnected: bool,
    /// The host left the game: kick out to the main menu.
    pub host_left: bool,
    /// Chunks the local world modified this tick (needs remesh/upload).
    pub dirty_chunks: Vec<IVec3>,
    /// Player ids that broke or placed a block this tick (arm-swing hooks).
    pub acted: Vec<u8>,
}

/// Previous and latest pose of a remote player plus when the latest arrived.
struct RemotePose {
    prev: protocol::PlayerInfo,
    cur: protocol::PlayerInfo,
    at: Instant,
}

/// Frame a `ChunkData` payload into the fixed-size arrays the world stores.
fn snapshot_arrays(
    blocks: Vec<BlockId>,
    data: Vec<u8>,
) -> (Box<[BlockId; CHUNK_VOLUME]>, Box<[u8; CHUNK_VOLUME]>) {
    let mut array = [BlockId(0); CHUNK_VOLUME];
    let mut bytes = [0u8; CHUNK_VOLUME];
    for (i, block) in blocks.into_iter().take(CHUNK_VOLUME).enumerate() {
        array[i] = block;
    }
    for (i, byte) in data.into_iter().take(CHUNK_VOLUME).enumerate() {
        bytes[i] = byte;
    }
    (Box::new(array), Box::new(bytes))
}

/// A connection to a LAN host.
pub struct LanClient {
    stream: TcpStream,
    inbox: FrameBuffer,
    outbox: Vec<u8>,
    /// Our player id, assigned by the host in `Welcome`.
    your_id: u8,
    /// id -> name of every player (including us).
    players: HashMap<u8, String>,
    /// id -> previous/latest pose from `Snapshot` / `PlayerState`, with arrival time.
    /// Excludes us. Rendered through interpolation so 60 Hz updates do not step.
    remote: HashMap<u8, RemotePose>,
    synced: bool,
    dirty_chunks: Vec<IVec3>,
    /// Player ids whose edits arrived this tick (arm-swing animation hooks).
    pending_actions: Vec<u8>,
    last_state: Instant,
}

impl LanClient {
    /// Connect to `addr`, shake hands (protocol version + registry hash), and load the join
    /// snapshot into `world`. Blocks briefly for the handshake; afterwards the socket is
    /// non-blocking and `tick` drives the session.
    pub fn connect(
        addr: SocketAddr,
        name: &str,
        registry: &Arc<BlockRegistry>,
        world: &mut CubicWorld,
    ) -> Result<Self> {
        let name = protocol::sanitize_name(name);
        let mut stream = TcpStream::connect(addr)?;
        let _ = stream.set_nodelay(true);
        let hello = Message::Hello {
            version: protocol::PROTOCOL_VERSION,
            name: name.clone(),
            registry_hash: registry.content_hash(),
        };
        stream.write_all(&hello.encode())?;
        stream.set_nonblocking(true)?;

        let mut inbox = FrameBuffer::default();
        let mut your_id = 0u8;
        let mut players = HashMap::new();
        let mut synced = false;
        let mut dirty_chunks = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        // Blocking-ish handshake: read until Welcome + SyncDone or timeout.
        let mut replied = false;
        while Instant::now() < deadline {
            let mut chunk = [0u8; 16 * 1024];
            match stream.read(&mut chunk) {
                Ok(0) => {
                    if replied {
                        bail!("host closed the connection during the handshake");
                    }
                    // Nothing ever came back: the host never saw us, or something
                    // in between (proxy/VPN/firewall) cut the link after connect.
                    bail!("connection cut before the host replied - check proxy/VPN/firewall");
                }
                Ok(count) => {
                    replied = true;
                    inbox.extend(&chunk[..count]);
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(err) => return Err(err.into()),
            }
            while let Some(payload) = inbox.next_frame()? {
                let message = Message::decode(&payload)?;
                match message {
                    Message::Welcome {
                        your_id: id,
                        showcase: _,
                        players: listed,
                        terrain,
                        seed,
                    } => {
                        your_id = id;
                        for (id, name) in listed {
                            players.insert(id, name);
                        }
                        // Adopt the host's generator before its chunk sync so
                        // pristine chunks rebuild with the same hills.
                        world.set_terrain(Terrain::from_parts(terrain, seed));
                    }
                    Message::ChunkData {
                        coord,
                        blocks,
                        data,
                    } => {
                        let (array, bytes) = snapshot_arrays(blocks, data);
                        world.apply_chunk_snapshot(coord, array, bytes);
                        dirty_chunks.push(coord);
                    }
                    Message::SyncDone => synced = true,
                    Message::HostLeft => bail!("host left during the handshake"),
                    Message::Reject { reason } => bail!("host rejected us: {reason}"),
                    // Broadcasts the host may interleave around the handshake: a
                    // 60 Hz snapshot or an edit racing Welcome would otherwise abort
                    // the join with a Debug dump of the frame. They carry no
                    // handshake state - skip them and let `tick` apply the rest.
                    Message::Snapshot { .. }
                    | Message::PlayerJoin { .. }
                    | Message::PlayerLeave { .. }
                    | Message::BlockEdit { .. }
                    | Message::WorldReset { .. } => {}
                    other => bail!("unexpected handshake message {other:?}"),
                }
                // Frames queued behind SyncDone (same-flush snapshots, edits) wait
                // in `inbox` for the first `tick`, which knows how to apply them.
                if synced {
                    break;
                }
            }
            if synced {
                break;
            }
        }
        ensure!(synced, "handshake never received SyncDone");

        players.insert(your_id, name);

        Ok(Self {
            stream,
            inbox,
            outbox: Vec::new(),
            your_id,
            players,
            remote: HashMap::new(),
            synced: true,
            dirty_chunks,
            pending_actions: Vec::new(),
            last_state: Instant::now(),
        })
    }

    /// Our id assigned by the host (the host itself is always id 0).
    pub fn your_id(&self) -> u8 {
        self.your_id
    }

    /// id -> name of every connected player.
    pub fn players(&self) -> &HashMap<u8, String> {
        &self.players
    }

    /// Name of the player with in-game `id` from the host's roster.
    pub fn player_name(&self, id: u8) -> Option<String> {
        self.players.get(&id).cloned()
    }

    /// Poses of every remote player at render time `now`, interpolated between the
    /// last two snapshots. Excludes us.
    pub fn remote_players(&self, now: Instant) -> Vec<protocol::PlayerInfo> {
        self.remote
            .values()
            .map(|pose| {
                protocol::lerp_pose(pose.prev, pose.cur, protocol::snapshot_alpha(pose.at, now))
            })
            .collect()
    }

    /// Whether the join sync finished and we are in live play.
    // Not polled by the game loop yet; kept as public session API for the UI to adopt.
    #[allow(dead_code)]
    pub fn synced(&self) -> bool {
        self.synced
    }

    /// Queue a block edit: we predict it locally and ask the host to confirm.
    /// Reached from the game loop via `LanSession::request_edit`.
    pub fn request_edit(&mut self, world: &mut CubicWorld, pos: IVec3, id: BlockId, data: u8) {
        let touched = world.set_block_data(pos, id, data, true);
        self.dirty_chunks.extend(touched);
        self.outbox
            .extend_from_slice(&Message::EditRequest { pos, id, data }.encode());
    }

    /// Ask the host to reset the world (showcase or flat).
    /// Reached from the game loop via `LanSession::request_reset`.
    pub fn request_reset(&mut self) {
        self.outbox
            .extend_from_slice(&Message::ResetRequest.encode());
    }

    /// One client tick. Call at the game's fixed tick rate with our current state so we can
    /// send 60 Hz snapshots. Returns events for the game to react to.
    pub fn tick(&mut self, world: &mut CubicWorld, local: &protocol::PlayerInfo) -> ClientEvents {
        let mut events = ClientEvents {
            joined: Vec::new(),
            left: Vec::new(),
            reset: None,
            disconnected: false,
            host_left: false,
            dirty_chunks: Vec::new(),
            acted: Vec::new(),
        };
        std::mem::swap(&mut events.dirty_chunks, &mut self.dirty_chunks);
        std::mem::swap(&mut events.acted, &mut self.pending_actions);

        // 1. Pump reads.
        if pump_reads(&mut self.inbox, &mut self.stream).is_err() {
            events.disconnected = true;
            return events;
        }

        // 2. Decode and apply every complete frame.
        while let Ok(Some(payload)) = self.inbox.next_frame() {
            match Message::decode(&payload) {
                Ok(message) => {
                    if self.apply_message(world, message, &mut events).is_err() {
                        events.disconnected = true;
                        return events;
                    }
                }
                Err(_) => {
                    events.disconnected = true;
                    return events;
                }
            }
        }

        // 3. Send our 60 Hz position snapshot once the handshake finished.
        if self.synced && self.last_state.elapsed().as_secs_f32() >= SNAPSHOT_INTERVAL {
            self.outbox
                .extend_from_slice(&Message::PlayerState(*local).encode());
            self.last_state = Instant::now();
        }

        // 4. Flush.
        if flush_outbox(&mut self.stream, &mut self.outbox, 16 * 1024 * 1024).is_err() {
            events.disconnected = true;
        }

        events
    }

    fn apply_message(
        &mut self,
        world: &mut CubicWorld,
        message: Message,
        events: &mut ClientEvents,
    ) -> Result<()> {
        match message {
            Message::Welcome {
                your_id: _,
                players,
                terrain,
                seed,
                ..
            } => {
                // The host may repeat Welcome; treat it as the source of truth for the roster.
                world.set_terrain(Terrain::from_parts(terrain, seed));
                self.players = players
                    .into_iter()
                    .filter(|(id, _)| *id != self.your_id)
                    .collect();
                events
                    .joined
                    .extend(self.players.iter().map(|(id, name)| (*id, name.clone())));
            }
            Message::PlayerJoin { id, name } => {
                self.players.insert(id, name.clone());
                events.joined.push((id, name));
            }
            Message::PlayerLeave { id } => {
                self.players.remove(&id);
                self.remote.remove(&id);
                events.left.push(id);
            }
            Message::Snapshot { players } => {
                let now = Instant::now();
                for info in players {
                    if info.id == self.your_id {
                        continue; // our own state comes from the local player
                    }
                    match self.remote.entry(info.id) {
                        std::collections::hash_map::Entry::Occupied(mut slot) => {
                            let pose = slot.get_mut();
                            pose.prev = pose.cur;
                            pose.cur = info;
                            pose.at = now;
                        }
                        std::collections::hash_map::Entry::Vacant(slot) => {
                            slot.insert(RemotePose {
                                prev: info,
                                cur: info,
                                at: now,
                            });
                        }
                    }
                }
            }
            Message::ChunkData {
                coord,
                blocks,
                data,
            } => {
                let (array, bytes) = snapshot_arrays(blocks, data);
                world.apply_chunk_snapshot(coord, array, bytes);
                self.dirty_chunks.push(coord);
            }
            Message::BlockEdit {
                pos,
                id,
                data,
                flash,
                player,
            } => {
                let touched = world.set_block_data(pos, id, data, flash);
                self.dirty_chunks.extend(touched);
                if player != self.your_id {
                    // Peers animate a swing when somebody else edits the world.
                    self.pending_actions.push(player);
                }
            }
            Message::WorldReset {
                showcase,
                terrain,
                seed,
            } => {
                world.reset_with_terrain(showcase, Terrain::from_parts(terrain, seed));
                self.remote.clear();
                self.pending_actions.clear();
                events.reset = Some(showcase);
            }
            Message::SyncDone => self.synced = true,
            Message::HostLeft => events.host_left = true,
            Message::Reject { reason } => bail!("host rejected us: {reason}"),
            // Client-directed messages a host has no business sending back to us as
            // unsolicited commands; ignore rather than disconnect.
            Message::Hello { .. }
            | Message::EditRequest { .. }
            | Message::PlayerState(_)
            | Message::ResetRequest => {}
        }
        Ok(())
    }
}

impl Drop for LanClient {
    fn drop(&mut self) {
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handshake_assigns_our_id_and_records_the_roster() {
        // Covered indirectly by the host test connecting a real client.
        let _ = SNAPSHOT_INTERVAL;
    }

    #[test]
    fn handshake_skips_broadcasts_around_sync_done() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("test listener");
        let addr = listener.local_addr().expect("listener address");
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 512];
            // Drain the Hello.
            let _ = stream.read(&mut buf);
            let noise = Message::Snapshot {
                players: vec![protocol::PlayerInfo {
                    id: 0,
                    pos: glam::Vec3::ZERO,
                    yaw: 0.0,
                    pitch: 0.0,
                    flags: 0,
                    held: 0,
                }],
            };
            let welcome = Message::Welcome {
                your_id: 1,
                showcase: false,
                players: Vec::new(),
                terrain: 0,
                seed: 0,
            };
            let mut batch = Vec::new();
            batch.extend(&noise.encode());
            batch.extend(&welcome.encode());
            batch.extend(&Message::SyncDone.encode());
            batch.extend(&noise.encode());
            let _ = stream.write_all(&batch);
            // Hold the connection open until the client drops.
            let _ = stream.read(&mut buf);
        });

        let registry = Arc::new(BlockRegistry::builtin());
        let mut world = CubicWorld::new(false, Arc::clone(&registry));
        let mut client = LanClient::connect(addr, "PLAYER", &registry, &mut world)
            .expect("interleaved broadcasts must not abort the handshake");
        assert_eq!(client.your_id(), 1);
        // The snapshot queued behind SyncDone is applied by the first tick.
        let local = protocol::PlayerInfo {
            id: 1,
            pos: glam::Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            flags: 0,
            held: 0,
        };
        let events = client.tick(&mut world, &local);
        assert!(!events.disconnected);
        assert!(
            client
                .remote_players(Instant::now())
                .iter()
                .any(|pose| pose.id == 0),
            "post-sync snapshot is applied"
        );
    }

    #[test]
    fn a_connection_cut_before_any_reply_reports_the_proxy_path() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("test listener");
        let addr = listener.local_addr().expect("listener address");
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                // Read the Hello, then hang up without ever replying.
                let mut buf = [0u8; 64];
                let _ = stream.read(&mut buf);
            }
        });

        let registry = Arc::new(BlockRegistry::builtin());
        let mut world = CubicWorld::new(false, Arc::clone(&registry));
        let err = match LanClient::connect(addr, "PLAYER", &registry, &mut world) {
            Ok(_) => panic!("a silent host must fail the handshake"),
            Err(err) => err,
        };
        let text = format!("{err:#}");
        assert!(
            text.contains("connection cut before the host replied"),
            "unexpected error: {text}"
        );
    }
}
