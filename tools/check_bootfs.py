"""Validate the cloud-init files in bootfs/ before the card is flashed.

Why this exists
---------------
A mistake in one of these files does not produce a visible error.  cloud-init logs
it and carries on, so the Pi boots with no user, no SSH and no Wi-Fi - which looks
exactly like the original problem, and sends you looking at the network instead of
at the file.  Checking the syntax here costs a second and removes that whole class
of silent failure.

It also checks the thing that is easiest to miss: ``meta-data``'s ``instance_id``.
cloud-init records completion against that id and skips ``user-data`` entirely if it
has seen the id before.  Editing ``user-data`` without changing ``instance_id``
therefore does nothing at all on a card that has already booted once.
"""

from __future__ import annotations

import pathlib
import sys

try:
    import yaml
except ImportError:
    print("PyYAML is required:  python -m pip install pyyaml")
    raise SystemExit(2)

BOOTFS = pathlib.Path(__file__).resolve().parent.parent / "bootfs"
PLACEHOLDERS = ("YOUR_WIFI_NAME", "YOUR_WIFI_PASSWORD", "CHANGEME", "YOUR_COUNTRY")
#: The stock Raspberry Pi OS identifier.  Seeing this means cloud-init treats the
#: card as already configured and skips user-data.
STOCK_INSTANCE_ID = "rpios-image"

problems: list[str] = []


def load(name: str):
    """Parse a cloud-init file, ignoring the comment preamble."""
    path = BOOTFS / name
    if not path.exists():
        problems.append(f"{name} is missing")
        return None
    text = path.read_text(encoding="utf-8")
    if "\t" in text:
        problems.append(f"{name} contains a TAB character; YAML forbids tabs")
    body = "\n".join(line for line in text.splitlines()
                     if not line.lstrip().startswith("#"))
    try:
        document = yaml.safe_load(body)
    except Exception as exc:
        problems.append(f"{name} does not parse: {exc}")
        return None
    print(f"  {name:16s} parses OK")
    # Search the comment-stripped body, not the raw text: a placeholder named in an
    # explanatory comment is harmless, and flagging it would be a false positive
    # that trains the reader to ignore this check.
    leftover = [token for token in PLACEHOLDERS if token in body]
    if leftover:
        problems.append(f"{name} still has placeholder(s): {', '.join(leftover)}")
    return document


print("=" * 70)
print(f"Checking {BOOTFS}")
print("=" * 70)

user_data = load("user-data")
network = load("network-config")
meta = load("meta-data")

# -- user-data --------------------------------------------------------------- #
if user_data:
    users = user_data.get("users") or []
    print()
    print("  will create:")
    if not users:
        problems.append("user-data defines no users; the Pi would be unreachable")
    for user in users:
        groups = user.get("groups") or []
        print(f"    user        : {user.get('name')}")
        print(f"    groups      : {', '.join(groups)}")
        print(f"    lock_passwd : {user.get('lock_passwd')}")
        if user.get("lock_passwd") is not False:
            problems.append("lock_passwd must be false or the account cannot log in")
        if "sudo" not in groups:
            problems.append("the user is not in the sudo group")
        if "audio" not in groups:
            problems.append("the user is not in the audio group; headphones may not "
                            "be usable")
    print(f"    ssh_pwauth  : {user_data.get('ssh_pwauth')}")
    if user_data.get("ssh_pwauth") is not True:
        problems.append("ssh_pwauth must be true to log in with a password")
    print(f"    hostname    : {user_data.get('hostname')}")
    if not user_data.get("hostname"):
        problems.append("no hostname set")

    # Check the parsed VALUE, not merely that the key exists.  YAML treats an
    # unquoted '#' as the start of a comment, so "password: #secret" parses to
    # None, the account is created with an empty password, and the failure looks
    # like SSH being broken rather than like a quoting mistake.
    accounts = (user_data.get("chpasswd") or {}).get("users") or []
    if not accounts:
        problems.append("no password set; SSH login would fail")
        print("    password    : NOT SET")
    for account in accounts:
        secret = account.get("password")
        if not secret:
            problems.append(
                f"the password for {account.get('name')!r} parsed as EMPTY. If it "
                f"begins with '#', it must be quoted:  password: \"#...\"")
            print("    password    : EMPTY - check quoting")
        else:
            print(f"    password    : set, {len(str(secret))} characters")

    commands = user_data.get("runcmd") or []
    enables_ssh = any("ssh" in str(command) for command in commands)
    print(f"    starts ssh  : {enables_ssh}")
    if not enables_ssh:
        problems.append("runcmd does not enable ssh; the daemon may never start")

# -- network-config ---------------------------------------------------------- #
if network:
    wifi = (network.get("wifis") or {}).get("wlan0") or {}
    ethernet = (network.get("ethernets") or {}).get("eth0") or {}
    print()
    print("  network:")
    print(f"    eth0 dhcp4      : {ethernet.get('dhcp4')}")
    print(f"    wlan0 dhcp4     : {wifi.get('dhcp4')}")
    print(f"    regulatory      : {wifi.get('regulatory-domain')}")
    access_points = list(wifi.get("access-points") or {})
    print(f"    access points   : {access_points}")
    if not access_points:
        problems.append("no Wi-Fi access point configured; the Pi would have no "
                        "internet and no address on this cable")
    domain = wifi.get("regulatory-domain")
    if not domain:
        problems.append("no regulatory-domain; the Wi-Fi radio may stay disabled")
    elif not (isinstance(domain, str) and len(domain) == 2 and domain.isupper()
              and domain.isalpha()):
        problems.append(f"regulatory-domain {domain!r} is not a two-letter "
                        f"uppercase country code (e.g. GB, US, DE)")

    # Check the access point's actual values. An empty SSID or password produces a
    # Wi-Fi that never associates, with no error anywhere the user would see.
    for ssid, settings in (wifi.get("access-points") or {}).items():
        if not ssid or str(ssid).startswith("YOUR"):
            problems.append(f"SSID {ssid!r} still looks like a placeholder")
            continue
        if isinstance(settings, dict):
            secret = settings.get("password")
            if not secret:
                problems.append(f"no password set for SSID {ssid!r}")
            else:
                print(f"    wifi secret     : set, {len(str(secret))} characters")
        else:
            problems.append(f"SSID {ssid!r} has no password entry")

# -- meta-data --------------------------------------------------------------- #
if meta:
    instance = meta.get("instance_id") or meta.get("instance-id")
    print()
    print(f"  instance_id: {instance}")
    if instance == STOCK_INSTANCE_ID:
        problems.append(
            "instance_id is still the stock value. cloud-init has already run on "
            "this card and WILL SKIP user-data; change it (e.g. "
            "soundvision-setup-2) to force first-boot setup to run again")
    elif not instance:
        problems.append("meta-data has no instance_id")

# -- verdict ----------------------------------------------------------------- #
print()
print("=" * 70)
if problems:
    print(f"{len(problems)} problem(s) - do NOT copy these to the card:")
    for item in problems:
        print(f"  - {item}")
    sys.exit(1)
print("All checks passed. Copy the three files to the card, then boot.")
sys.exit(0)
