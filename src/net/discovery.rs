//! UDP LAN discovery: hosts broadcast a beacon every second; clients scan the LAN and
//! present a list of discoverable servers. One `UdpSocket` does both jobs — the host binds
//! the well-known port, the client binds an ephemeral one.

use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};

use super::protocol::DISCOVERY_PORT;

/// A server advertising itself on the LAN.
pub struct ServerInfo {
    /// Game TCP listen address (the port is carried in the beacon payload).
    pub addr: SocketAddr,
    /// Host-chosen server name.
    pub name: String,
}

const MAGIC: &[u8; 4] = b"CVKD";
const TYPE_BEACON: u8 = 0x01;

fn ensure_name_len(bytes: &[u8]) -> Result<()> {
    if bytes.len() > u8::MAX as usize {
        bail!("server name is {} bytes, max {}", bytes.len(), u8::MAX);
    }
    Ok(())
}

/// A discovery socket. `port` is 7778 for a host (it listens for probes/replies) or 0 for
/// a client (ephemeral port; it only needs to receive beacons).
pub struct Discovery {
    socket: UdpSocket,
}

impl Discovery {
    pub fn bind(port: u16) -> Result<Self> {
        let socket = UdpSocket::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), port))?;
        socket.set_nonblocking(true)?;
        socket.set_broadcast(true)?;
        Ok(Self { socket })
    }

    /// Broadcast one beacon advertising `listen_addr` (our game TCP listen address).
    pub fn beacon(&self, listen_addr: SocketAddr, name: &str) -> Result<()> {
        let mut payload = Vec::with_capacity(8 + name.len());
        payload.extend_from_slice(MAGIC);
        payload.push(TYPE_BEACON);
        payload.extend_from_slice(&listen_addr.port().to_le_bytes());
        let name_bytes = name.as_bytes();
        ensure_name_len(name_bytes)?;
        payload.push(u8::try_from(name_bytes.len()).expect("name length is <= u8::MAX"));
        payload.extend_from_slice(name_bytes);
        let dest = SocketAddr::new(
            IpAddr::V4(Ipv4Addr::new(255, 255, 255, 255)),
            DISCOVERY_PORT,
        );
        self.socket.send_to(&payload, dest)?;
        Ok(())
    }

    /// Receive one beacon if one is waiting right now.
    pub fn poll(&self) -> Result<Option<ServerInfo>> {
        let mut buf = [0u8; 1024];
        match self.socket.recv_from(&mut buf) {
            Ok((len, src)) => {
                let bytes = &buf[..len];
                if bytes.len() < 8 || &bytes[..4] != MAGIC || bytes[4] != TYPE_BEACON {
                    return Ok(None);
                }
                let port = u16::from_le_bytes([bytes[5], bytes[6]]);
                let name_len = bytes[7] as usize;
                if bytes.len() < 8 + name_len {
                    return Ok(None);
                }
                let name = String::from_utf8_lossy(&bytes[8..8 + name_len]).into_owned();
                let addr = SocketAddr::new(src.ip(), port);
                Ok(Some(ServerInfo { addr, name }))
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => Ok(None),
            Err(err) => Err(err.into()),
        }
    }

    /// Send a probe and collect beacons for `duration`. De-duplicates by address.
    pub fn scan(&self, duration: Duration) -> Result<Vec<ServerInfo>> {
        let deadline = Instant::now() + duration;
        let mut found: Vec<ServerInfo> = Vec::new();
        // Re-probe once halfway through in case a host starts mid-scan.
        let halfway = deadline - duration / 2;
        while Instant::now() < deadline {
            if Instant::now() >= halfway {
                let _ = self.probe();
            }
            std::thread::sleep(Duration::from_millis(40));
            while let Ok(Some(info)) = self.poll() {
                if !found.iter().any(|existing| existing.addr == info.addr) {
                    found.push(info);
                }
            }
        }
        Ok(found)
    }

    /// Send a probe broadcast asking hosts to announce themselves (optional; hosts beacon
    /// on their own, but a probe speeds discovery on quiet networks).
    pub fn probe(&self) -> Result<()> {
        let mut payload = Vec::with_capacity(8);
        payload.extend_from_slice(MAGIC);
        payload.push(0x02); // probe
        payload.extend_from_slice(&(0u16).to_le_bytes());
        payload.push(0);
        let dest = SocketAddr::new(
            IpAddr::V4(Ipv4Addr::new(255, 255, 255, 255)),
            DISCOVERY_PORT,
        );
        self.socket.send_to(&payload, dest)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beacon_payload_parses_back_to_the_same_info() {
        let mut payload = Vec::new();
        payload.extend_from_slice(b"CVKD");
        payload.push(0x01);
        payload.extend_from_slice(&7777u16.to_le_bytes());
        let name = b"test-host";
        payload.push(u8::try_from(name.len()).expect("name length fits in u8"));
        payload.extend_from_slice(name);

        let client = Discovery::bind(DISCOVERY_PORT).unwrap();
        let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
        sender.send_to(&payload, "127.0.0.1:7778").unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let mut found = None;
        for _ in 0..20 {
            if let Ok(Some(info)) = client.poll() {
                found = Some(info);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let info = found.expect("beacon should be received");
        assert_eq!(
            info.addr,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), 7777)
        );
        assert_eq!(info.name, "test-host");
    }
}
