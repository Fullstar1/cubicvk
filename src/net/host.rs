//! LAN listen server: one game keeps ticking while paused, accepts players, serialises its
//! world, streams modified chunks to joiners, and authoritative-ises every block edit.
//! Builds on `protocol` only — a headless dedicated binary can reuse it unchanged.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Result};
use glam::{IVec3, Vec3};

use super::flush_outbox;
use crate::net::protocol::{self, FrameBuffer, MAX_PLAYERS, Message};
use crate::prototype::BlockRegistry;
use crate::world::block::BlockId;
use crate::world::CubicWorld;

/// Everything the LAN server owns: its listening socket, connected peers, and the
/// authoritative world it drives forward.
pub struct LanHost {
    listener: TcpListener,
    world: CubicWorld,
    /// player id -> open connection
    peers: HashMap<u8, Peer>,
    next_player_id: u8,
    /// Local player (always id 0), refreshed by the game each tick.
    self_info: protocol::PlayerInfo,
    last_snapshot: Instant,
    showcase: bool,
}

struct Peer {
    stream: TcpStream,
    inbox: FrameBuffer,
    outbox: Vec<u8>,
    name: Option<String>,
    /// Last `PlayerState` received from this peer.
    state: Option<protocol::PlayerInfo>,
}

impl LanHost {
    /// Listen on `address` (port 0 lets the OS pick one; read `local_addr()` for it).
    pub fn bind(address: &str, registry: Arc<BlockRegistry>) -> Result<Self> {
        let listener = TcpListener::bind(address)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            world: CubicWorld::new(false, registry),
            peers: HashMap::new(),
            next_player_id: 1,
            self_info: protocol::PlayerInfo {
                id: 0,
                pos: Vec3::ZERO,
                yaw: 0.0,
                pitch: 0.0,
                flags: 0,
            },
            last_snapshot: Instant::now(),
            showcase: false,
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

    /// Poses of every connected peer, for rendering remote players.
    pub fn remote_players(&self) -> Vec<protocol::PlayerInfo> {
        self.peers.values().filter_map(|peer| peer.state).collect()
    }

    /// Names of every connected peer.
    pub fn player_names(&self) -> Vec<String> {
        self.peers.values().filter_map(|peer| peer.name.clone()).collect()
    }

    /// Tell every peer the world was reset (host applies it locally itself).
    pub fn broadcast_world_reset(&mut self, showcase: bool) {
        let frame = Message::WorldReset { showcase }.encode();
        for peer in self.peers.values_mut() {
            let _ = peer.outbox.extend_from_slice(&frame);
        }
    }

    /// Names of every connected peer (newest insertion order is unspecified).
    pub fn player_names(&self) -> Vec<String> {
        self.peers.values().filter_map(|peer| peer.name.clone()).collect()
    }

    /// Apply an edit the host player made locally, then broadcast it to every peer.
    pub fn broadcast_local_edit(&mut self, pos: IVec3, id: BlockId, flash: bool) {
        let frame = Message::BlockEdit { pos, id, flash }.encode();
        for peer in self.peers.values_mut() {
            let _ = peer.outbox.extend_from_slice(&frame);
        }
    }

    /// One listen-server tick. Call at the game's fixed tick rate.
    ///
    /// Returns ids of peers that disconnected, so the UI can show "left the game".
    pub fn tick(&mut self) -> Vec<u8> {
        let mut departed = Vec::new();

        // 1. Accept new connections.
        loop {
            match self.listener.accept() {
                Ok((stream, _addr)) => {
                    let _ = stream.set_nonblocking(true);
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
                let Some(peer) = self.peers.get_mut(&id) else { continue };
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
                if self.handle_message(id, message).is_err() {
                    departed.push(id);
                    break;
                }
            }
        }
        for id in &departed {
            self.drop_peer(*id);
        }

        // 3. Broadcast a 20 Hz position snapshot including the host itself.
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
                let _ = peer.outbox.extend_from_slice(&frame);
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

        departed
    }

    fn handle_message(&mut self, id: u8, message: Message) -> Result<()> {
        match message {
            Message::Hello {
                version,
                name,
                registry_hash,
            } => {
                ensure!(
                    version == protocol::PROTOCOL_VERSION,
                    "protocol version {version} != {}",
                    protocol::PROTOCOL_VERSION
                );
                ensure!(
                    registry_hash == self.world.registry.content_hash(),
                    "block/mod registry mismatch",
                );
                let name = protocol::sanitize_name(&name);
                let players: Vec<(u8, String)> = self
                    .peers
                    .iter()
                    .filter_map(|(other, other_peer)| {
                        if *other != id {
                            other_peer.name.as_ref().map(|name| (*other, name.clone()))
                        }
                    })
                    .collect();
                let welcome = Message::Welcome {
                    your_id: id,
                    showcase: self.showcase,
                    players,
                };
                {
                    let joining = self.peers.get_mut(&id).expect("the connecting peer");
                    joining.outbox.extend_from_slice(&welcome.encode());
                    for (coord, blocks) in self.world.modified_chunk_snapshots() {
                        joining.outbox.extend_from_slice(
                            &Message::ChunkData { coord, blocks }.encode(),
                        );
                    }
                    joining.outbox.extend_from_slice(&Message::SyncDone.encode());
                    joining.name = Some(name.clone());
                }
                // Tell everyone else about the newcomer; the joiner learns of the rest
                // through `Welcome.players`.
                let join = Message::PlayerJoin { id, name }.encode();
                for (other, other_peer) in &mut self.peers {
                    if *other != id {
                        let _ = other_peer.outbox.extend_from_slice(&join);
                    }
                }
            }
            Message::PlayerState(info) => {
                ensure!(info.id == id, "peer {id} impersonates player {}", info.id);
                let peer = self.peers.get_mut(&id).expect("the sending peer");
                peer.state = Some(info);
            }
            Message::EditRequest { pos, id: block } => {
                self.world.set_block(pos, block, true);
                let frame = Message::BlockEdit {
                    pos,
                    id: block,
                    flash: true,
                }
                .encode();
                for peer in self.peers.values_mut() {
                    let _ = peer.outbox.extend_from_slice(&frame);
                }
            }
            Message::ResetRequest => {
                self.world.reset(true);
                self.showcase = true;
                let frame = Message::WorldReset { showcase: true }.encode();
                for peer in self.peers.values_mut() {
                    let _ = peer.outbox.extend_from_slice(&frame);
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
            | Message::WorldReset { .. } => bail!("client sent server message"),
        }
        Ok(())
    }

    fn drop_peer(&mut self, id: u8) {
        let announced = self
            .peers
            .remove(&id)
            .and_then(|peer| peer.name.is_some());
        if announced {
            let frame = Message::PlayerLeave { id }.encode();
            for peer in self.peers.values_mut() {
                let _ = peer.outbox.extend_from_slice(&frame);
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

impl Default for LanHost {
    fn default() -> Self {
        Self::bind(
            "0.0.0.0:7777",
            Arc::new(BlockRegistry::builtin()),
        )
        .expect("LAN listen server binds 0.0.0.0:7777")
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

    /// Reads exactly `need` bytes from `stream`, honouring its read timeout.
    fn read_exact(stream: &mut TcpStream, need: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(need);
        while out.len() < need {
            let mut chunk = [0u8; 4096];
            match stream.read(&mut chunk[..need.min(chunk.len())]) {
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
        };
        assert!(info.moving());
        let standing = protocol::PlayerInfo {
            flags: 0,
            ..info
        };
        assert!(!standing.moving());
    }

    #[test]
    fn valid_hello_gets_welcome_and_sync_done() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut host =
            LanHost::bind("127.0.0.1:0", Arc::clone(&registry)).expect("host binds");
        let addr = host.local_addr();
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
        host.tick();
        let welcome = read_frame(&mut client).expect("welcome arrives");
        match welcome {
            protocol::Message::Welcome { your_id, players, .. } => {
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
        let mut host =
            LanHost::bind("127.0.0.1:0", registry).expect("host binds");
        let addr = host.local_addr();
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
        host.tick();
        // The peer was dropped on rejection.
        assert!(host.peers.is_empty());
    }

    #[test]
    fn edit_request_is_authoritative() {
        let registry = Arc::new(BlockRegistry::builtin());
        let mut host =
            LanHost::bind("127.0.0.1:0", Arc::clone(&registry)).expect("host binds");
        let addr = host.local_addr();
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
        host.tick();
        read_frame(&mut client); // welcome
        read_frame(&mut client); // sync done

        client
            .write_all(
                &protocol::Message::EditRequest {
                    pos: IVec3::new(5, 4, -3),
                    id: BlockId(9),
                }
                .encode(),
            )
            .expect("client sends edit");
        host.tick();
        assert_eq!(
            host.world.get_block(IVec3::new(5, 4, -3)),
            BlockId(9)
        );
    }
}
