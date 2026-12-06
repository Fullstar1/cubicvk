//! LAN listen server: one game keeps ticking while paused, accepts players, serialises
//! the game's world (passed to `tick`), streams modified chunks to joiners, and
//! authoritative-ises every block edit.
//! Builds on `protocol` only — a headless dedicated binary can reuse it unchanged.

use std::collections::HashMap;
use std::io::Read;
use std::net::{TcpListener, TcpStream};
use std::time::Instant;

use anyhow::{bail, ensure, Result};
use glam::{IVec3, Vec3};

use super::flush_outbox;
use crate::net::protocol::{self, FrameBuffer, Message, MAX_PLAYERS};
use crate::world::block::BlockId;
use crate::world::gen::Terrain;
use crate::world::CubicWorld;

/// Everything the LAN server owns: its listening socket and connected peers. The
/// authoritative world is handed to `tick` each call, so it is always the game's own.
pub struct LanHost {
    listener: TcpListener,
    /// player id -> open connection
    peers: HashMap<u8, Peer>,
    next_player_id: u8,
    /// Peers to drop once this tick's flush has delivered their `Reject`.
    rejected: Vec<u8>,
    /// Local player (always id 0), refreshed by the game each tick.
    self_info: protocol::PlayerInfo,
    last_snapshot: Instant,
    showcase: bool,
    /// Player ids whose edits arrived since the last drain (arm-swing hooks).
    pending_actions: Vec<u8>,
}

struct Peer {
    stream: TcpStream,
    inbox: FrameBuffer,
    outbox: Vec<u8>,
    name: Option<String>,
    /// Latest `PlayerState` received from this peer.
    state: Option<protocol::PlayerInfo>,
    /// The `PlayerState` before `state`, for render-time interpolation.
    prev_state: Option<protocol::PlayerInfo>,
    /// When `state` arrived (interpolation clock).
    state_at: Instant,
}

impl LanHost {
    /// Listen on `address` (port 0 lets the OS pick one; read `local_addr()` for it).
    /// The caller's `CubicWorld` is handed to `tick`, so the listen server and the
    /// game always share one world instead of drifting apart.
    pub fn bind(address: &str) -> Result<Self> {
        let listener = TcpListener::bind(address)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            peers: HashMap::new(),
            next_player_id: 1,
            rejected: Vec::new(),
            self_info: protocol::PlayerInfo {
                id: 0,
                pos: Vec3::ZERO,
                yaw: 0.0,
                pitch: 0.0,
                flags: 0,
                held: 0,
            },
            last_snapshot: Instant::now(),
            showcase: false,
            pending_actions: Vec::new(),
        })
    }

    /// Address callers can hand joining players (port-filled by the OS if `:0`).
    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.listener.local_addr().expect("listener socket is open")
    }

    /// Refresh the host's own player state (position, look, moving flag) each game tick.
    pub fn set_host_state(&mut self, info: protocol::PlayerInfo) {
        self.self_info = info;
    }

    /// Poses of every connected peer, for rendering remote players. Each pose is
    /// interpolated from the previous snapshot to the latest one so 60 Hz updates
    /// render smoothly instead of stepping.
    pub fn remote_players(&self, now: Instant) -> Vec<protocol::PlayerInfo> {
        self.peers
            .values()
            .filter_map(|peer| {
                let cur = peer.state?;
                let prev = peer.prev_state.unwrap_or(cur);
                let alpha = protocol::snapshot_alpha(peer.state_at, now);
                Some(protocol::lerp_pose(prev, cur, alpha))
            })
            .collect()
    }

    /// Tell every peer the world was reset (the game applies it locally itself).
    /// `terrain` is the generator the local world reset into, so clients
    /// regenerate identical pristine chunks.
    pub fn broadcast_world_reset(&mut self, showcase: bool, terrain: Terrain) {
        self.showcase = showcase;
        let frame = Message::WorldReset {
            showcase,
            terrain: terrain.kind(),
            seed: terrain.seed_word(),
        }
        .encode();
        for peer in self.peers.values_mut() {
            peer.outbox.extend_from_slice(&frame);
        }
    }

    /// Player ids whose edits arrived since the last call: the game animates
    /// their arm swing when rendering their avatar.
    pub fn take_actions(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.pending_actions)
    }

    /// Names of every connected peer (newest insertion order is unspecified).
    pub fn player_names(&self) -> Vec<String> {
        self.peers
            .values()
            .filter_map(|peer| peer.name.clone())
            .collect()
    }

    /// Name of the player with in-game `id`, once their first `PlayerState` arrived.
    pub fn player_name(&self, id: u8) -> Option<String> {
        self.peers
            .values()
            .find(|peer| peer.state.map(|state| state.id) == Some(id))
            .and_then(|peer| peer.name.clone())
    }

    /// Apply an edit the host player made locally, then broadcast it to every peer.
    pub fn broadcast_local_edit(&mut self, pos: IVec3, id: BlockId, data: u8, flash: bool) {
        let frame = Message::BlockEdit {
            pos,
            id,
            data,
            flash,
            player: 0,
        }
        .encode();
        for peer in self.peers.values_mut() {
            peer.outbox.extend_from_slice(&frame);
        }
    }

    /// One listen-server tick. Call at the game's fixed tick rate with the game's
    /// own `world`: peer edits and resets land there, joiners stream from it.
    ///
    /// Returns ids of peers that disconnected, so the UI can show "left the game".
    pub fn tick(&mut self, world: &mut CubicWorld) -> Vec<u8> {
        let mut departed = Vec::new();

        // 1. Accept new connections.
        loop {
            match self.listener.accept() {
                Ok((stream, _addr)) => {
                    let _ = stream.set_nonblocking(true);
                    let _ = stream.set_nodelay(true);
                    if self.peers.len() >= MAX_PLAYERS {
                        // Too full to even shake hands; drop the socket.
                        drop(stream);
                        continue;
                    }
                    let id = self.next_player_id;
                    self.next_player_id = self.next_player_id.wrapping_add(1);
                    self.peers.insert(
                        id,
                        Peer {
                            stream,
                            inbox: FrameBuffer::default(),
                            outbox: Vec::new(),
                            name: None,
                            state: None,
                            prev_state: None,
                            state_at: Instant::now(),
                        },
                    );
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_err) => break,
            }
        }

        // 2. Pump reads, decode every complete frame, then run each message. The peer
        // borrow is dropped before we touch `self` again so the borrow checker stays happy.
        let ids: Vec<u8> = self.peers.keys().copied().collect();
        for id in ids {
            let mut dead_peer = false;
            let messages: Vec<Message> = {
                let Some(peer) = self.peers.get_mut(&id) else {
                    continue;
                };
                if pump_reads(peer).is_err() {
                    dead_peer = true;
                    Vec::new()
                } else {
                    let mut out = Vec::new();
                    while let Ok(Some(payload)) = peer.inbox.next_frame() {
                        match Message::decode(&payload) {
                            Ok(message) => out.push(message),
                            Err(_) => {
                                dead_peer = true;
                                break;
                            }
                        }
                    }
                    out
                }
            };
            if dead_peer {
                departed.push(id);
                continue;
            }
            for message in messages {
                // Only Hello is legitimate before the handshake completes; a peer we
                // just rejected (name still None) must not sneak in other messages.
                let welcomed = self.peers.get(&id).is_some_and(|peer| peer.name.is_some());
                if !welcomed && !matches!(message, Message::Hello { .. }) {
                    continue;
                }
                if self.handle_message(id, message, world).is_err() {
                    departed.push(id);
                    break;
                }
            }
        }
        for id in &departed {
            self.drop_peer(*id);
        }

        // 3. Broadcast a 60 Hz position snapshot including the host itself.
        if self.last_snapshot.elapsed().as_secs_f32() >= protocol::SNAPSHOT_INTERVAL {
            let mut players = Vec::with_capacity(self.peers.len() + 1);
            players.push(self.self_info);
            for peer in self.peers.values() {
                if let Some(state) = &peer.state {
                    players.push(*state);
                }
            }
            let frame = Message::Snapshot { players }.encode();
            for peer in self.peers.values_mut() {
                peer.outbox.extend_from_slice(&frame);
            }
            self.last_snapshot = Instant::now();
        }

        // 4. Flush every outbox; a peer we cannot write to goes away.
        let mut dead: Vec<u8> = Vec::new();
        for (id, peer) in &mut self.peers {
            if flush_outbox(&mut peer.stream, &mut peer.outbox, 16 * 1024 * 1024).is_err() {
                dead.push(*id);
            }
        }
        for id in dead {
            self.drop_peer(id);
        }

        // 5. Drop rejected peers only now, so step 4 flushed their `Reject` first.
        let rejected = std::mem::take(&mut self.rejected);
        for id in rejected {
            self.drop_peer(id);
        }

        departed
    }

    fn handle_message(&mut self, id: u8, message: Message, world: &mut CubicWorld) -> Result<()> {
        match message {
            Message::Hello {
                version,
                name,
                registry_hash,
            } => {
                // Validate before welcoming; failures answer with an explicit `Reject`
                // (dropped silently before, which the client could only report as a
                // closed connection) and the peer goes away after this tick's flush.
                let reason = if version != protocol::PROTOCOL_VERSION {
                    Some(format!(
                        "protocol version {version} != {}",
                        protocol::PROTOCOL_VERSION
                    ))
                } else if registry_hash != world.registry.content_hash() {
                    let hint = "block/mod registry mismatch - both sides need identical mods";
                    Some(hint.to_owned())
                } else {
                    None
                };
                if let Some(reason) = reason {
                    let frame = Message::Reject { reason }.encode();
                    if let Some(peer) = self.peers.get_mut(&id) {
                        peer.outbox.extend_from_slice(&frame);
                    }
                    if !self.rejected.contains(&id) {
                        self.rejected.push(id);
                    }
                    return Ok(());
                }
                let name = protocol::sanitize_name(&name);
                let players: Vec<(u8, String)> = self
                    .peers
                    .iter()
                    .filter_map(|(other, other_peer)| {
                        if *other != id {
                            other_peer.name.as_ref().map(|name| (*other, name.clone()))
                        } else {
                            None
                        }
                    })
                    .collect();
                let welcome = Message::Welcome {
                    your_id: id,
                    showcase: self.showcase,
                    players,
                    terrain: world.terrain.kind(),
                    seed: world.terrain.seed_word(),
                };
                {
                    let joining = self.peers.get_mut(&id).expect("the connecting peer");
                    joining.outbox.extend_from_slice(&welcome.encode());
                    for (coord, blocks, data) in world.modified_chunk_snapshots() {
                        joining.outbox.extend_from_slice(
                            &Message::ChunkData {
                                coord,
                                blocks,
                                data,
                            }
                            .encode(),
                        );
                    }
                    joining
                        .outbox
                        .extend_from_slice(&Message::SyncDone.encode());
                    joining.name = Some(name.clone());
                }
                // Tell everyone else about the newcomer; the joiner learns of the rest
                // through `Welcome.players`.
                let join = Message::PlayerJoin { id, name }.encode();
                for (other, other_peer) in &mut self.peers {
                    if *other != id {
                        other_peer.outbox.extend_from_slice(&join);
                    }
                }
            }
            Message::PlayerState(info) => {
                ensure!(info.id == id, "peer {id} impersonates player {}", info.id);
                let peer = self.peers.get_mut(&id).expect("the sending peer");
                if peer.state.is_some() {
                    peer.prev_state = peer.state;
                }
                peer.state = Some(info);
                peer.state_at = Instant::now();
            }
            Message::EditRequest {
                pos,
                id: block,
                data,
            } => {
                world.set_block_data(pos, block, data, true);
                let frame = Message::BlockEdit {
                    pos,
                    id: block,
                    data,
                    flash: true,
                    player: id,
                }
                .encode();
                for peer in self.peers.values_mut() {
                    peer.outbox.extend_from_slice(&frame);
                }
                self.pending_actions.push(id);
            }
            Message::ResetRequest => {
                world.reset(true);
                self.showcase = true;
                let terrain = world.terrain;
                let frame = Message::WorldReset {
                    showcase: true,
                    terrain: terrain.kind(),
                    seed: terrain.seed_word(),
                }
                .encode();
                for peer in self.peers.values_mut() {
                    peer.outbox.extend_from_slice(&frame);
                }
            }
            // Server-directed messages a client has no business sending.
            Message::Welcome { .. }
            | Message::Reject { .. }
            | Message::PlayerJoin { .. }
            | Message::PlayerLeave { .. }
            | Message::Snapshot { .. }
            | Message::BlockEdit { .. }
            | Message::ChunkData { .. }
            | Message::SyncDone
            | Message::WorldReset { .. }
            | Message::HostLeft => bail!("client sent server message"),
        }
        Ok(())
    }

    /// Queue `HostLeft` for every player and push it out immediately, so a
    /// host leaving the game kicks the clients before the sockets drop.
    pub fn announce_host_left(&mut self) {
        let frame = protocol::Message::HostLeft.encode();
        for peer in self.peers.values_mut() {
            peer.outbox.extend_from_slice(&frame);
            let _ = flush_outbox(&mut peer.stream, &mut peer.outbox, 16 * 1024 * 1024);
        }
    }

    fn drop_peer(&mut self, id: u8) {
        let announced = self
            .peers
            .remove(&id)
            .is_some_and(|peer| peer.name.is_some());
        if announced {
            let frame = Message::PlayerLeave { id }.encode();
            for peer in self.peers.values_mut() {
                peer.outbox.extend_from_slice(&frame);
            }
        }
    }
}

impl Drop for LanHost {
    fn drop(&mut self) {
        // Shut down every peer connection deterministically.
        for peer in self.peers.values_mut() {
            let _ = peer.stream.shutdown(std::net::Shutdown::Both);
        }
    }
}

fn pump_reads(peer: &mut Peer) -> Result<()> {
    let mut chunk = [0u8; 16 * 1024];
    loop {
        match peer.stream.read(&mut chunk) {
            Ok(0) => bail!("connection closed by the other side"),
            Ok(count) => peer.inbox.extend(&chunk[..count]),
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => return Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::Arc;
    use std::time::Duration;

    use crate::prototype::BlockRegistry;

    /// Reads exactly `need` bytes from `stream`, honouring its read timeout.
    fn read_exact(stream: &mut TcpStream, need: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(need);
        while out.len() < need {
            let mut chunk = [0u8; 4096];
            let take = need.min(chunk.len());
            match stream.read(&mut chunk[..take]) {
                Ok(0) => break,
                Ok(count) => out.extend_from_slice(&chunk[..count]),
                Err(_) => break,
            }
        }
        out
    }

    /// Reads one length-prefixed frame from `stream` and decodes it.
    fn read_frame(stream: &mut TcpStream) -> Option<protocol::Message> {
        let header = read_exact(stream, 4);
        if header.len() < 4 {
            return None;
        }
        let len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let payload = read_exact(stream, len);
        if payload.len() < len {
            return None;
        }
        protocol::Message::decode(&payload).ok()
    }

    fn connect_client(addr: std::net::SocketAddr) -> TcpStream {
        let stream = TcpStream::connect(addr).expect("client connects to loopback host");
        stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
        stream.set_write_timeout(Some(Duration::from_secs(2))).ok();
        stream
    }

    #[test]
    fn moving_flag_drives_the_walk_animation() {
        let info = protocol::PlayerInfo {
            id: 1,
            pos: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            flags: protocol::FLAG_MOVING,
            held: 0,
        };
        assert!(info.moving());
        let standing = protocol::PlayerInfo { flags: 0, ..info };
        assert!(!standing.moving());
    }

    #[test]
    fn valid_hello_gets_welcome_and_sync_done() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut host = LanHost::bind("127.0.0.1:0").expect("host binds");
        let addr = host.local_addr();
        let mut world = CubicWorld::new(false, Arc::clone(&registry));
        let mut client = connect_client(addr);
        client
            .write_all(
                &protocol::Message::Hello {
                    version: protocol::PROTOCOL_VERSION,
                    name: "alice".to_owned(),
                    registry_hash: registry.content_hash(),
                }
                .encode(),
            )
            .expect("client sends hello");
        // One tick accepts, reads, and replies.
        host.tick(&mut world);
        let welcome = read_frame(&mut client).expect("welcome arrives");
        match welcome {
            protocol::Message::Welcome {
                your_id, players, ..
            } => {
                assert_eq!(your_id, 1);
                assert!(players.is_empty());
            }
            other => panic!("expected Welcome, got {other:?}"),
        }
        let done = read_frame(&mut client).expect("sync done arrives");
        assert!(matches!(done, protocol::Message::SyncDone));
        // The host now knows the peer.
        assert_eq!(host.peers.len(), 1);
        let peer = host.peers.values().next().expect("peer present");
        assert_eq!(peer.name.as_deref(), Some("alice"));
    }

    #[test]
    fn mismatched_registry_hash_rejects_and_drops_the_peer() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut host = LanHost::bind("127.0.0.1:0").expect("host binds");
        let addr = host.local_addr();
        let mut world = CubicWorld::new(false, Arc::clone(&registry));
        let mut client = connect_client(addr);
        client
            .write_all(
                &protocol::Message::Hello {
                    version: protocol::PROTOCOL_VERSION,
                    name: "eve".to_owned(),
                    registry_hash: 0x1234_5678,
                }
                .encode(),
            )
            .expect("client sends hello");
        host.tick(&mut world);
        // The peer is told why before being dropped.
        let frame = read_frame(&mut client).expect("rejection arrives");
        match frame {
            protocol::Message::Reject { reason } => {
                assert!(reason.contains("registry"), "got reason: {reason}");
            }
            other => panic!("expected Reject, got {other:?}"),
        }
        // The peer was dropped on rejection.
        assert!(host.peers.is_empty());
    }

    #[test]
    fn wrong_protocol_version_is_rejected_with_a_reason() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut host = LanHost::bind("127.0.0.1:0").expect("host binds");
        let addr = host.local_addr();
        let mut world = CubicWorld::new(false, Arc::clone(&registry));
        let mut client = connect_client(addr);
        client
            .write_all(
                &protocol::Message::Hello {
                    version: protocol::PROTOCOL_VERSION + 1,
                    name: "old-build".to_owned(),
                    registry_hash: registry.content_hash(),
                }
                .encode(),
            )
            .expect("client sends hello");
        host.tick(&mut world);
        let frame = read_frame(&mut client).expect("rejection arrives");
        assert!(
            matches!(frame, protocol::Message::Reject { .. }),
            "expected Reject, got {frame:?}"
        );
        assert!(host.peers.is_empty());
    }

    #[test]
    fn edit_request_is_authoritative() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut host = LanHost::bind("127.0.0.1:0").expect("host binds");
        let addr = host.local_addr();
        let mut world = CubicWorld::new(false, Arc::clone(&registry));
        let mut client = connect_client(addr);
        client
            .write_all(
                &protocol::Message::Hello {
                    version: protocol::PROTOCOL_VERSION,
                    name: "bob".to_owned(),
                    registry_hash: registry.content_hash(),
                }
                .encode(),
            )
            .expect("client sends hello");
        host.tick(&mut world);
        read_frame(&mut client); // welcome
        read_frame(&mut client); // sync done

        client
            .write_all(
                &protocol::Message::EditRequest {
                    pos: IVec3::new(5, 4, -3),
                    id: BlockId(9),
                    data: 0,
                }
                .encode(),
            )
            .expect("client sends edit");
        host.tick(&mut world);
        assert_eq!(world.get_block(IVec3::new(5, 4, -3)), BlockId(9));
    }

    #[test]
    fn welcome_streams_edits_made_in_the_callers_world() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut host = LanHost::bind("127.0.0.1:0").expect("host binds");
        let addr = host.local_addr();
        // The host player edits the *game's* world; a joiner must still receive it.
        let mut world = CubicWorld::new(false, Arc::clone(&registry));
        world.set_block(IVec3::new(5, 4, -3), BlockId(9), false);
        let mut client = connect_client(addr);
        client.set_nonblocking(true).ok();
        client
            .write_all(
                &protocol::Message::Hello {
                    version: protocol::PROTOCOL_VERSION,
                    name: "carol".to_owned(),
                    registry_hash: registry.content_hash(),
                }
                .encode(),
            )
            .expect("client sends hello");
        // The join payload can span several ticks (flush writes only what the socket
        // accepts), and a read may stop mid-frame - accumulate like FrameBuffer does.
        let mut inbox: Vec<u8> = Vec::new();
        let mut chunks = 0;
        let mut synced = false;
        for _ in 0..2000 {
            host.tick(&mut world);
            let mut piece = [0u8; 32 * 1024];
            if let Ok(count) = client.read(&mut piece) {
                inbox.extend_from_slice(&piece[..count]);
            }
            loop {
                if inbox.len() < 4 {
                    break;
                }
                let len = u32::from_le_bytes([inbox[0], inbox[1], inbox[2], inbox[3]]) as usize;
                if inbox.len() < 4 + len {
                    break;
                }
                let payload: Vec<u8> = inbox[4..4 + len].to_vec();
                inbox.drain(..4 + len);
                let message = protocol::Message::decode(&payload).expect("frame decodes");
                match message {
                    protocol::Message::Welcome { .. } => {}
                    protocol::Message::ChunkData { .. } => chunks += 1,
                    protocol::Message::SyncDone => synced = true,
                    protocol::Message::Snapshot { .. } => {}
                    other => panic!("unexpected handshake frame {other:?}"),
                }
            }
            if synced {
                break;
            }
        }
        assert!(synced, "SyncDone arrives after the chunks");
        assert!(chunks > 0, "the game world's edits must stream to joiners");
    }
}
