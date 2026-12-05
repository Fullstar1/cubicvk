//! UDP LAN discovery: hosts broadcast a beacon every second; clients scan the LAN and
//! present a list of discoverable servers. One `UdpSocket` does both jobs — the host binds
//! the well-known port, the client binds an ephemeral one.

use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use if_addrs::IfAddr;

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

/// All non-loopback IPv4 addresses currently assigned to this host, sorted and
/// deduplicated. Shown in the hosting status so players know which address to share.
pub fn local_ipv4s() -> Vec<Ipv4Addr> {
    let Ok(interfaces) = if_addrs::get_if_addrs() else {
        return Vec::new();
    };
    let mut ips: Vec<Ipv4Addr> = interfaces
        .into_iter()
        .filter_map(|iface| match iface.addr {
            IfAddr::V4(v4) if !v4.ip.is_loopback() => Some(v4.ip),
            _ => None,
        })
        .collect();
    ips.sort();
    ips.dedup();
    ips
}

/// Broadcast address of the subnet containing `ip` (`192.168.1.42/24` -> `192.168.1.255`).
fn subnet_broadcast(ip: Ipv4Addr, netmask: Ipv4Addr) -> Ipv4Addr {
    Ipv4Addr::from(u32::from(ip) | !u32::from(netmask))
}

/// Every destination discovery traffic must reach: the limited broadcast plus each
/// non-loopback interface's subnet broadcast. `255.255.255.255` only rides the default
/// route's interface, so VPN adapters (Radmin VPN, Tailscale, ...) never hear beacons
/// unless their own subnet is addressed directly.
fn broadcast_targets() -> Vec<IpAddr> {
    let mut targets = vec![IpAddr::V4(Ipv4Addr::BROADCAST)];
    let Ok(interfaces) = if_addrs::get_if_addrs() else {
        return targets;
    };
    for iface in interfaces {
        if let IfAddr::V4(v4) = iface.addr {
            if v4.ip.is_loopback() {
                continue;
            }
            let broadcast = IpAddr::V4(subnet_broadcast(v4.ip, v4.netmask));
            if !targets.contains(&broadcast) {
                targets.push(broadcast);
            }
        }
    }
    targets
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
        self.broadcast(&payload)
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
        self.broadcast(&payload)
    }

    /// Send `payload` to every broadcast target; succeeds when at least one send did.
    fn broadcast(&self, payload: &[u8]) -> Result<()> {
        let mut any_sent = false;
        let mut last_err = None;
        for target in broadcast_targets() {
            let dest = SocketAddr::new(target, DISCOVERY_PORT);
            match self.socket.send_to(payload, dest) {
                Ok(_) => any_sent = true,
                Err(err) => last_err = Some(err),
            }
        }
        if any_sent {
            Ok(())
        } else {
            match last_err {
                Some(err) => Err(err.into()),
                None => Ok(()),
            }
        }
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

    #[test]
    fn subnet_broadcast_expands_the_host_bits() {
        let ip = Ipv4Addr::new(192, 168, 1, 42);
        let mask = Ipv4Addr::new(255, 255, 255, 0);
        let expect = Ipv4Addr::new(192, 168, 1, 255);
        assert_eq!(subnet_broadcast(ip, mask), expect);

        let ip = Ipv4Addr::new(10, 20, 30, 40);
        let mask = Ipv4Addr::new(255, 255, 0, 0);
        let expect = Ipv4Addr::new(10, 20, 255, 255);
        assert_eq!(subnet_broadcast(ip, mask), expect);
    }

    #[test]
    fn broadcast_targets_always_reach_the_limited_broadcast() {
        let targets = broadcast_targets();
        assert!(targets.contains(&IpAddr::V4(Ipv4Addr::BROADCAST)));
        let loopback_cast = IpAddr::V4(Ipv4Addr::new(127, 255, 255, 255));
        assert!(!targets.contains(&loopback_cast));
    }
}
