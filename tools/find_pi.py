"""Find the Raspberry Pi on the local network by looking for its SSH port.

Why not just use the hostname
-----------------------------
``raspberrypi.local`` is resolved by mDNS, and Windows' mDNS resolver is unreliable:
it commonly returns only the IPv6 record, so ``ping -4 raspberrypi.local`` fails
while the Pi is perfectly reachable on IPv4.  It also fails outright when the two
machines are on different subnets, which is easy to end up with on a laptop that has
both Wi-Fi and Ethernet plugged in.

So this scans for the thing that actually matters - a host with port 22 open - and
then identifies which one is the Pi from its MAC address.

How it scans
------------
A TCP connect scan on one port, not an ICMP sweep.  ICMP needs raw sockets and
administrator rights on Windows, and would tell us the host is up but not whether
SSH is listening.  A connect scan needs neither and answers both questions at once.

Reaching a closed port returns immediately with a refusal, so the scan is fast; only
firewalled hosts cost the full timeout.  Even a /22 finishes in a few seconds.

Usage::

    python tools/find_pi.py                          # auto-detect the subnet
    python tools/find_pi.py --subnet 192.168.48.0/22
    python tools/find_pi.py --subnet 192.168.48.0/24 --port 22
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ipaddress
import re
import socket
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

# Raspberry Pi OUI prefixes, lower-case with no separators.
PI_OUI = {
    "2ccf67": "Raspberry Pi 5",
    "d83add": "Raspberry Pi 4 / Zero 2 W",
    "dca632": "Raspberry Pi 4",
    "e45f01": "Raspberry Pi 4",
    "b827eb": "Raspberry Pi 3 / older",
    "28cdc1": "Raspberry Pi (older)",
    "88a29e": "Raspberry Pi (older)",
}


def local_ipv4_addresses() -> List[Tuple[str, str]]:
    """Addresses and prefixes of this machine, from the OS.

    Uses ``ipconfig`` rather than a socket trick, because a socket trick only ever
    reveals the route to one destination and this machine may have several active
    adapters on different subnets - which is exactly the situation that makes the
    Pi hard to find in the first place.
    """
    found: List[Tuple[str, str]] = []
    try:
        if sys.platform == "win32":
            output = subprocess.run(["ipconfig"], capture_output=True, text=True,
                                    timeout=10).stdout
        else:
            output = subprocess.run(["ip", "-4", "addr"], capture_output=True,
                                    text=True, timeout=10).stdout
    except Exception:
        return found

    if sys.platform == "win32":
        current = None
        for line in output.splitlines():
            if "adapter" in line and line.rstrip().endswith(":"):
                current = None
            match = re.search(r"IPv4 Address[^:]*:\s*([\d.]+)", line)
            if match:
                current = match.group(1)
            mask = re.search(r"Subnet Mask[^:]*:\s*([\d.]+)", line)
            if mask and current:
                try:
                    network = ipaddress.IPv4Network(
                        f"{current}/{mask.group(1)}", strict=False)
                    found.append((current, str(network)))
                except ValueError:
                    pass
                current = None
    else:
        for match in re.finditer(r"inet ([\d.]+/\d+)", output):
            try:
                interface = ipaddress.IPv4Interface(match.group(1))
                found.append((str(interface.ip), str(interface.network)))
            except ValueError:
                pass
    return found


def arp_table() -> Dict[str, str]:
    """IP -> MAC, from the ARP cache, to identify a Raspberry Pi by vendor."""
    table: Dict[str, str] = {}
    try:
        output = subprocess.run(["arp", "-a"], capture_output=True, text=True,
                                timeout=10).stdout
    except Exception:
        return table
    for match in re.finditer(
            r"([\d.]+)\s+([0-9a-fA-F]{2}[-:][0-9a-fA-F]{2}[-:][0-9a-fA-F]{2}"
            r"[-:][0-9a-fA-F]{2}[-:][0-9a-fA-F]{2}[-:][0-9a-fA-F]{2})", output):
        table[match.group(1)] = match.group(2).lower().replace("-", ":").replace(":", "")
    return table


def probe(host: str, port: int, timeout: float) -> bool:
    """True if a TCP connection to ``host:port`` is accepted."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            return sock.connect_ex((host, port)) == 0
    except OSError:
        return False


def reverse_name(host: str) -> str:
    try:
        return socket.gethostbyaddr(host)[0]
    except Exception:
        return ""


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--subnet", action="append", default=None,
                        help="subnet to scan, e.g. 192.168.48.0/22. Repeatable. "
                             "Defaults to every subnet this machine is on.")
    parser.add_argument("--port", type=int, default=22, help="port to look for")
    parser.add_argument("--timeout", type=float, default=0.35,
                        help="per-host connect timeout in seconds")
    parser.add_argument("--workers", type=int, default=256)
    parser.add_argument("--all-open", action="store_true",
                        help="list every host with the port open, not just likely Pis")
    args = parser.parse_args(argv)

    if args.subnet:
        subnets = list(args.subnet)
    else:
        subnets = [network for _ip, network in local_ipv4_addresses()]
        if not subnets:
            print("Could not determine any local subnet. Pass --subnet explicitly,")
            print("for example:  python tools/find_pi.py --subnet 192.168.48.0/22")
            return 1
        print("This machine is on:")
        for address, network in local_ipv4_addresses():
            print(f"  {address}  in  {network}")

    hosts: List[str] = []
    for text in subnets:
        try:
            network = ipaddress.IPv4Network(text, strict=False)
        except ValueError as exc:
            print(f"ignoring bad subnet {text!r}: {exc}")
            continue
        hosts.extend(str(host) for host in network.hosts())

    if not hosts:
        print("nothing to scan")
        return 1

    print()
    print(f"Scanning {len(hosts)} address(es) for an open port {args.port} ...")
    if len(hosts) > 4096:
        print(f"  (that is a large range; {len(hosts)} probes at "
              f"{args.timeout}s worst case)")

    open_hosts: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(probe, host, args.port, args.timeout): host
                   for host in hosts}
        for future in concurrent.futures.as_completed(futures):
            host = futures[future]
            try:
                if future.result():
                    open_hosts.append(host)
                    print(f"  {host} has port {args.port} open")
            except Exception:
                pass

    if not open_hosts:
        print()
        print(f"No host on the scanned range accepts TCP {args.port}.")
        print("Likely causes, most common first:")
        print(f"  - SSH is not enabled on the Pi. In Raspberry Pi Imager, SSH must be")
        print(f"    ticked in the gear icon BEFORE writing the card; there is no")
        print(f"    default password on Bookworm and no default user either.")
        print(f"  - The Pi is on a different subnet from this machine (check ipconfig).")
        print(f"  - The Pi is still booting, or did not boot (32-bit image on a Pi 5")
        print(f"    will not boot).")
        return 1

    table = arp_table()
    print()
    print("Identification")
    pis: List[str] = []
    for host in sorted(open_hosts, key=lambda h: tuple(int(p) for p in h.split("."))):
        mac = table.get(host, "")
        vendor = PI_OUI.get(mac[:6], "") if mac else ""
        name = reverse_name(host)
        if vendor:
            pis.append(host)
        label = vendor or ("MAC " + mac if mac else "MAC unknown")
        suffix = f"  ({name})" if name else ""
        print(f"  {host:<16} {label}{suffix}")

    print()
    if pis:
        print(f"Found {len(pis)} Raspberry Pi: {', '.join(pis)}")
        print()
        print("Connect with:")
        for host in pis:
            print(f"    ssh YOURUSER@{host}")
    elif not args.all_open:
        print("No Raspberry Pi MAC was seen among them. If the ARP cache is cold the")
        print("MACs may be blank - run the scan again, or check the router's list of")
        print("connected devices. The hosts above are still the candidates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
