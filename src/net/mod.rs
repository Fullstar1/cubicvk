//! LAN multiplayer transport: a dependency-free TCP protocol, a listen-server host, the
//! client side, and UDP broadcast discovery. Nothing here touches the window or Vulkan,
//! so a future headless dedicated server binary can reuse `host`, `client` and
//! `protocol` unchanged.

pub mod client;
pub mod discovery;
pub mod host;
pub mod protocol;

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Result};

use self::protocol::FrameBuffer;
use client::LanClient;
use discovery::{local_ipv4s, Discovery, ServerInfo};
use glam::{IVec3, Vec3};
use host::LanHost;

use crate::prototype::BlockRegistry;
use crate::world::block::BlockId;
use crate::world::gen::Terrain;
use crate::world::CubicWorld;

/// Reads whatever the non-blocking socket currently has into `inbox`. A clean EOF from the
/// peer is reported as an error so the caller drops the connection.
pub(crate) fn pump_reads(inbox: &mut FrameBuffer, stream: &mut TcpStream) -> Result<()> {
    let mut chunk = [0u8; 16 * 1024];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => bail!("connection closed by the other side"),
            Ok(count) => inbox.extend(&chunk[..count]),
            Err(err) if err.kind() == ErrorKind::WouldBlock => return Ok(()),
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(err.into()),
        }
    }
}

/// Writes as much of `outbox` as the socket accepts right now. A peer that stops reading
/// makes the outbox grow; past `limit` the connection is treated as stalled.
pub(crate) fn flush_outbox(
    stream: &mut TcpStream,
    outbox: &mut Vec<u8>,
    limit: usize,
) -> Result<()> {
    let mut written = 0;
    while written < outbox.len() {
        match stream.write(&outbox[written..]) {
            Ok(0) => break,
            Ok(count) => written += count,
            Err(err) if err.kind() == ErrorKind::WouldBlock => break,
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(err.into()),
        }
    }
    if written > 0 {
        outbox.drain(..written);
    }
    ensure!(outbox.len() <= limit, "peer is not draining its socket");
    Ok(())
}

/// The LAN session attached to one running game: not connected, hosting a listen server,
/// discovering/connecting, or connected as a client. The game owns one of these and drives
/// it every fixed tick.
pub struct LanSession {
    pub state: LanState,
    /// Human-readable status line for the UI.
    pub status: String,
}

pub enum LanState {
    None,
    /// The local game is the listen server. The local player keeps playing while the menu
    /// is open; the host ticks the world authoritatively.
    Hosting {
        host: LanHost,
        address: SocketAddr,
        beacon: Discovery,
        beacon_due: Instant,
    },
    /// Discovering / connecting to a host.
    Joining {
        discovery: Discovery,
        servers: Vec<ServerInfo>,
        selected: Option<usize>,
        manual_ip: String,
        error: Option<String>,
    },
    /// Connected to a host; the local world is a client replica.
    Playing {
        client: LanClient,
    },
}

impl LanSession {
    pub fn none() -> Self {
        Self {
            state: LanState::None,
            status: String::new(),
        }
    }

    /// Is the local game acting as the listen server?
    pub fn is_hosting(&self) -> bool {
        matches!(self.state, LanState::Hosting { .. })
    }

    /// Is the local game connected to a host as a client?
    pub fn is_connected(&self) -> bool {
        matches!(self.state, LanState::Playing { .. })
    }

    /// Start a listen server on port 7777 and begin advertising it on the LAN.
    pub fn start_host(&mut self) -> Result<SocketAddr> {
        let host = LanHost::bind("0.0.0.0:7777")?;
        let address = host.local_addr();
        let beacon = Discovery::bind(crate::net::protocol::DISCOVERY_PORT)?;
        let _ = beacon.beacon(address, "PLAYER");
        self.state = LanState::Hosting {
            beacon_due: Instant::now(),
            beacon,
            host,
            address,
        };
        // The listener sits on 0.0.0.0, so show the concrete addresses friends can
        // dial (Radmin VPN / Tailscale adapters included) instead of 0.0.0.0.
        let ips = local_ipv4s();
        self.status = if ips.is_empty() {
            format!("Port {}", address.port())
        } else {
            let list = ips
                .iter()
                .map(|ip| ip.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!("Port {} - {list}", address.port())
        };
        Ok(address)
    }

    /// Stop the listen server and drop every peer.
    pub fn stop_host(&mut self) {
        if let LanState::Hosting { host, .. } = &mut self.state {
            // Kick every client out of the world before the sockets drop.
            host.announce_host_left();
        }
        self.state = LanState::None;
        self.status = String::new();
    }

    /// Begin discovering hosts on the LAN. The client listens on the discovery port so it
    /// can hear beacons sent there; on a machine already hosting, discovery can't bind and
    /// the player enters an IP manually instead.
    pub fn start_join(&mut self) -> Result<()> {
        let discovery = Discovery::bind(crate::net::protocol::DISCOVERY_PORT)?;
        self.state = LanState::Joining {
            discovery,
            servers: Vec::new(),
            selected: None,
            manual_ip: String::new(),
            error: None,
        };
        self.status = "Scanning LAN…".to_owned();
        Ok(())
    }

    /// Send a discovery probe and collect beacons for a short window.
    pub fn scan(&mut self) -> Result<()> {
        let LanState::Joining {
            discovery, servers, ..
        } = &mut self.state
        else {
            bail!("not in the joining screen");
        };
        let found = discovery.scan(Duration::from_secs(2))?;
        for info in found {
            if !servers.iter().any(|existing| existing.addr == info.addr) {
                servers.push(info);
            }
        }
        self.status = format!("{} server(s) found", servers.len());
        Ok(())
    }

    /// Select a discovered server by index.
    pub fn select_server(&mut self, index: usize) {
        if let LanState::Joining { selected, .. } = &mut self.state {
            *selected = Some(index);
        }
    }

    /// Type one character into the manual IP field (digits, dot, colon, backspace, enter).
    pub fn type_ip_char(&mut self, ch: char) -> bool {
        let LanState::Joining {
            manual_ip, error, ..
        } = &mut self.state
        else {
            return false;
        };
        error.take();
        match ch {
            '\u{8}' => {
                manual_ip.pop();
                true
            }
            '\u{7f}' => {
                manual_ip.pop();
                true
            }
            '\n' | '\r' => false, // handled by connect_manual
            ch if ch.is_ascii_digit() || ch == '.' || ch == ':' => {
                if manual_ip.len() < 64 {
                    manual_ip.push(ch);
                }
                true
            }
            _ => false,
        }
    }

    pub fn manual_ip(&self) -> &str {
        if let LanState::Joining { manual_ip, .. } = &self.state {
            manual_ip
        } else {
            ""
        }
    }

    /// Resolve the manual IP field to a SocketAddr (default port 7777).
    pub fn manual_addr(&self) -> Result<SocketAddr> {
        let ip = self.manual_ip();
        ensure!(!ip.is_empty(), "enter an IP address");
        resolve_manual_addr(ip)
    }

    /// Connect to `addr` as a client, loading the join snapshot into `world`.
    pub fn connect(
        &mut self,
        name: &str,
        registry: &Arc<BlockRegistry>,
        addr: SocketAddr,
        world: &mut CubicWorld,
    ) -> Result<()> {
        let client = LanClient::connect(addr, name, registry, world)?;
        self.state = LanState::Playing { client };
        self.status = format!("Connected to {}", addr);
        Ok(())
    }

    /// Connect to the currently selected discovered server, falling back to the manual IP.
    pub fn connect_selected(
        &mut self,
        name: &str,
        registry: &Arc<BlockRegistry>,
        world: &mut CubicWorld,
    ) -> Result<()> {
        let chosen = match &self.state {
            LanState::Joining {
                servers, selected, ..
            } => selected.map(|index| servers[index].addr),
            _ => None,
        };
        let Some(addr) = chosen else {
            return self.connect_manual(name, registry, world);
        };
        self.connect(name, registry, addr, world)
    }

    fn connect_manual(
        &mut self,
        name: &str,
        registry: &Arc<BlockRegistry>,
        world: &mut CubicWorld,
    ) -> Result<()> {
        let addr = self.manual_addr()?;
        self.connect(name, registry, addr, world)
    }

    /// Disconnect and return to the menu.
    pub fn disconnect(&mut self) {
        self.state = LanState::None;
        self.status = String::new();
    }

    /// One listen-server tick against the game's `world`. Advertise on the LAN once per
    /// second. Returns peer ids that left since the last tick.
    pub fn tick_host(&mut self, world: &mut CubicWorld) -> Vec<u8> {
        let LanState::Hosting {
            host,
            address,
            beacon,
            beacon_due,
            ..
        } = &mut self.state
        else {
            return Vec::new();
        };
        if beacon_due.elapsed().as_secs_f32() >= 1.0 {
            let _ = beacon.beacon(*address, "PLAYER");
            *beacon_due = Instant::now();
        }
        host.tick(world)
    }

    /// Refresh the host's own pose each tick. `held` is the block id in hand.
    pub fn set_host_pose(&mut self, pos: Vec3, yaw: f32, pitch: f32, moving: bool, held: u16) {
        if let LanState::Hosting { host, .. } = &mut self.state {
            let flags = if moving { protocol::FLAG_MOVING } else { 0 };
            host.set_host_state(protocol::PlayerInfo {
                id: 0,
                pos,
                yaw,
                pitch,
                flags,
                held,
            });
        }
    }

    /// One client tick. Returns transport/disconnect events.
    pub fn tick_client(
        &mut self,
        world: &mut CubicWorld,
        local: &protocol::PlayerInfo,
    ) -> ClientEvents {
        if let LanState::Playing { client } = &mut self.state {
            client.tick(world, local)
        } else {
            ClientEvents {
                joined: Vec::new(),
                left: Vec::new(),
                reset: None,
                disconnected: false,
                host_left: false,
                dirty_chunks: Vec::new(),
                acted: Vec::new(),
            }
        }
    }

    /// Poses of every remote player, for rendering at `now`. The host sees its peers;
    /// a client sees everyone (including the host) from snapshots. Both sides
    /// interpolate between the last two 60 Hz updates so avatars glide.
    pub fn remote_players(&self, now: Instant) -> Vec<protocol::PlayerInfo> {
        match &self.state {
            LanState::Hosting { host, .. } => host.remote_players(now),
            LanState::Playing { client } => {
                let mut out = client.remote_players(now);
                out.sort_by_key(|info| info.id);
                out
            }
            _ => Vec::new(),
        }
    }

    /// Connected player names (host peer list, or the session roster while connected).
    pub fn player_names(&self) -> Vec<String> {
        match &self.state {
            LanState::Hosting { host, .. } => host.player_names(),
            LanState::Playing { client } => client.players().values().cloned().collect(),
            _ => Vec::new(),
        }
    }

    /// Name of a remote player by in-game id (host peer list or client roster).
    pub fn player_name(&self, id: u8) -> Option<String> {
        match &self.state {
            LanState::Hosting { host, .. } => host.player_name(id),
            LanState::Playing { client } => client.player_name(id),
            _ => None,
        }
    }

    /// Our own player id: 0 when hosting, the host-assigned id when connected as a client.
    pub fn your_id(&self) -> u8 {
        match &self.state {
            LanState::Playing { client } => client.your_id(),
            _ => 0,
        }
    }

    /// Broadcast a local block edit to every connected peer (host already applied it).
    pub fn broadcast_local_edit(&mut self, pos: IVec3, id: BlockId, data: u8, flash: bool) {
        if let LanState::Hosting { host, .. } = &mut self.state {
            host.broadcast_local_edit(pos, id, data, flash);
        }
    }

    /// Tell every connected peer the world was reset.
    pub fn broadcast_world_reset(&mut self, showcase: bool, terrain: Terrain) {
        if let LanState::Hosting { host, .. } = &mut self.state {
            host.broadcast_world_reset(showcase, terrain);
        }
    }

    /// Player ids whose block edits arrived while hosting (arm-swing hooks).
    pub fn drain_host_actions(&mut self) -> Vec<u8> {
        if let LanState::Hosting { host, .. } = &mut self.state {
            host.take_actions()
        } else {
            Vec::new()
        }
    }

    /// Ask the host to make a locally predicted edit authoritative while playing as a
    /// client. No-op unless connected.
    pub fn request_edit(&mut self, world: &mut CubicWorld, pos: IVec3, id: BlockId, data: u8) {
        if let LanState::Playing { client } = &mut self.state {
            client.request_edit(world, pos, id, data);
        }
    }

    /// Ask the host to reset the world while playing as a client. No-op unless connected.
    pub fn request_reset(&mut self) {
        if let LanState::Playing { client } = &mut self.state {
            client.request_reset();
        }
    }
}

impl Default for LanSession {
    fn default() -> Self {
        Self::none()
    }
}

/// Parse a typed address: bare IPv4 gets the default game port, `ip:port` keeps its port.
fn resolve_manual_addr(ip: &str) -> Result<SocketAddr> {
    if ip.contains(':') {
        return ip
            .parse::<SocketAddr>()
            .map_err(|_| anyhow::anyhow!("invalid address"));
    }
    format!("{ip}:{}", crate::net::protocol::DEFAULT_PORT)
        .parse::<SocketAddr>()
        .map_err(|_| anyhow::anyhow!("invalid address"))
}

// Re-exported for `main.rs` and `ui.rs`.
pub use client::ClientEvents;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_addr_defaults_to_the_game_port_and_honours_explicit_ports() {
        assert_eq!(
            resolve_manual_addr("192.168.1.5").unwrap(),
            "192.168.1.5:7777".parse::<SocketAddr>().unwrap()
        );
        assert_eq!(
            resolve_manual_addr("10.0.0.2:8000").unwrap(),
            "10.0.0.2:8000".parse::<SocketAddr>().unwrap()
        );
        assert!(resolve_manual_addr("").is_err());
        assert!(resolve_manual_addr("999.1.1.1").is_err());
        assert!(resolve_manual_addr("1.2.3.4:").is_err());
    }

    #[test]
    fn typing_accepts_dots_and_colons_for_ports() {
        let mut session = LanSession {
            state: LanState::Joining {
                discovery: Discovery::bind(0).expect("ephemeral discovery socket"),
                servers: Vec::new(),
                selected: None,
                manual_ip: String::new(),
                error: None,
            },
            status: String::new(),
        };
        for ch in "10.0.0.2:7777".chars() {
            assert!(session.type_ip_char(ch), "expected {ch:?} to be typed");
        }
        assert_eq!(session.manual_ip(), "10.0.0.2:7777");
        assert_eq!(
            session.manual_addr().unwrap(),
            "10.0.0.2:7777".parse::<SocketAddr>().unwrap()
        );
    }

    #[test]
    fn client_mode_forwards_edits_and_resets_to_the_host() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("test listener");
        let addr = listener.local_addr().expect("listener address");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 512];
            let _ = stream.read(&mut buf); // Hello
            let welcome = protocol::Message::Welcome {
                your_id: 1,
                showcase: false,
                players: Vec::new(),
                terrain: 0,
                seed: 0,
            };
            let _ = stream.write_all(&welcome.encode());
            let _ = stream.write_all(&protocol::Message::SyncDone.encode());
            // The two frames the session must have queued after our edits.
            for _ in 0..2 {
                let mut header = [0u8; 4];
                if stream.read_exact(&mut header).is_err() {
                    return;
                }
                let len = u32::from_le_bytes(header) as usize;
                let mut payload = vec![0u8; len];
                if stream.read_exact(&mut payload).is_err() {
                    return;
                }
                let _ = tx.send(payload[0]);
            }
        });

        let registry = Arc::new(BlockRegistry::builtin());
        let mut world = CubicWorld::new(false, Arc::clone(&registry));
        let mut session = LanSession::none();
        session
            .connect("PLAYER", &registry, addr, &mut world)
            .expect("handshake against the scripted host");
        assert!(session.is_connected());
        let local = protocol::PlayerInfo {
            id: 1,
            pos: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            flags: 0,
            held: 0,
        };

        session.request_edit(&mut world, IVec3::new(1, 2, 3), BlockId(7), 0);
        session.request_reset();
        let _ = session.tick_client(&mut world, &local);

        let first = rx.recv_timeout(Duration::from_secs(2)).expect("edit");
        let second = rx.recv_timeout(Duration::from_secs(2)).expect("reset");
        assert_eq!(first, protocol::MessageKind::EditRequest as u8);
        assert_eq!(second, protocol::MessageKind::ResetRequest as u8);
    }
}
