"""A button panel for driving the Pi over SSH.

The Pi is headless, so a window on the Pi would need X forwarding and would be
slower than the shell it replaced. This runs on the PC: every button is one ssh
command, and the output streams into the pane below.

    .venv\\Scripts\\python.exe tools\\pi_console.py

Appearance
----------
Styled to a reference: a warm, low-contrast light theme with a muted plum accent,
card surfaces on a beige page, and a sidebar-plus-content layout. The palette is
sampled from the reference rather than eyeballed, and lives in the constants below
so it can be retuned in one place.

The one thing tkinter will not do is rounded corners on widgets. Cards are square
with a hairline border instead; the softness comes from the palette, the generous
padding and the flat borders. Faking radius would mean drawing every control on a
Canvas, which costs far more than it returns here.

Output pane
-----------
Carriage returns are handled properly, so the live status line - written with "\\r"
to overwrite itself in place - shows as one line that changes rather than a wall of
near-identical ones.

One-time setup
--------------
Three buttons, each of which opens a real terminal because they need a password:

    Set up SSH key       so the buttons never prompt (without it they appear to hang)
    Grant realtime       setcap, so chrt needs no sudo
    Allow power control  narrow sudoers rule for chrt/reboot/poweroff
"""

from __future__ import annotations

import json
import queue
import re
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

SETTINGS = Path.home() / ".pi_console.json"
REMOTE_DIR = "~/soundvision"
DEFAULT_HOST = "braille@192.168.137.156"
DEFAULT_CONFIG = "config/stereo-single-pi.json"

# -- palette, sampled from the reference ------------------------------------ #
BG = "#e0d9d1"            # the page
CARD = "#f3f1ea"          # card surface
TINT = "#ece8e3"          # inner tint, secondary buttons
BORDER = "#d8d0c8"
TEXT = "#352e32"          # body
HEADING = "#221d21"       # titles
MUTED = "#847180"         # secondary text, section labels
ACCENT = "#69556d"        # muted plum, primary buttons
ACCENT_HOVER = "#7d6682"
ROSE = "#ae8787"          # dusty rose, destructive
ROSE_HOVER = "#c09a9a"
OLIVE = "#7d8f6d"         # status ok, fits the palette
SUNKEN = "#e7e2dc"        # the log surface

FONT = "Segoe UI"
MONO = "Cascadia Mono"

#: (label, remote fragment after "run.py ", kind)
RUN_BUTTONS = [
    ("Live - no audio", "live --config {config}{no_show} --no-audio", "primary"),
    ("Live - with audio", "live --config {config}{no_show}{device}", "primary"),
    ("Noise test", "noise{duration}{device}", "secondary"),
    ("Audio devices", "devices", "secondary"),
    ("HRTF check", "check-hrtf", "secondary"),
    ("Grab frames", "tools/grab_frames.py --config {config} --out ~/frames",
     "secondary"),
    ("Benchmark", "benchmark --config {config} --fps-target 20", "secondary"),
    ("Validate calibration", "validate-calibration --config {config}",
     "secondary"),
]

#: (label, shell command)
SYSTEM_BUTTONS = [
    ("Status", "uname -m; vcgencmd measure_temp; uptime; df -h / | tail -1"),
    ("Running", "pgrep -af 'run.py' || echo 'nothing running'"),
    ("Temperature", "vcgencmd measure_temp; vcgencmd get_throttled"),
    ("Disk", "df -h / ; du -sh ~/soundvision ~/pi_wheels ~/frames 2>/dev/null"),
]

MAC_RE = re.compile(r"Device\s+([0-9A-Fa-f:]{17})\s*(.*)")


# -- small styled widgets ---------------------------------------------------- #
def make_button(parent, text, command, kind="secondary", **kwargs):
    fills = {
        "primary": (ACCENT, "#f6f3f0", ACCENT_HOVER),
        "danger": (ROSE, "#fdfbf8", ROSE_HOVER),
        "ghost": (CARD, MUTED, TINT),
        "secondary": (TINT, TEXT, "#e2dcd5"),
    }
    bg, fg, active = fills.get(kind, fills["secondary"])
    return tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                     activebackground=active, activeforeground=fg,
                     relief="flat", bd=0, highlightthickness=0, cursor="hand2",
                     font=(FONT, 9), padx=12, pady=6, **kwargs)


def make_card(parent, title=None):
    """A card: hairline border, card surface, optional small caps heading."""
    shell = tk.Frame(parent, bg=BORDER, highlightthickness=0)
    inner = tk.Frame(shell, bg=CARD)
    inner.pack(fill="both", expand=True, padx=1, pady=1)
    if title:
        tk.Label(inner, text=title.upper(), bg=CARD, fg=MUTED,
                 font=(FONT, 8, "bold"), anchor="w").pack(
            fill="x", padx=16, pady=(13, 2))
    body = tk.Frame(inner, bg=CARD)
    body.pack(fill="both", expand=True, padx=16, pady=(6, 14))
    return shell, body


class PiConsole(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Sound Vision - Pi console")
        self.geometry("1140x940")
        self.minsize(900, 640)
        self.configure(bg=BG)

        self._process: subprocess.Popen | None = None
        self._queue: queue.Queue[str] = queue.Queue()
        self._pending = ""
        self._capture_cb = None
        self._capture_buf = ""
        self._bt_devices: list[tuple[str, str]] = []

        self.host = tk.StringVar(value=DEFAULT_HOST)
        self.config_name = tk.StringVar(value=DEFAULT_CONFIG)
        self.device = tk.StringVar(value="")
        self.duration = tk.StringVar(value="")
        self.realtime = tk.BooleanVar(value=True)
        self.no_show = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="idle")

        self._load_settings()
        self._build()
        self.after(60, self._drain)

    # -- layout ------------------------------------------------------------- #
    def _build(self) -> None:
        root = tk.Frame(self, bg=BG)
        root.pack(fill="both", expand=True, padx=16, pady=14)

        self._build_header(root)

        columns = tk.Frame(root, bg=BG)
        columns.pack(fill="both", expand=True, pady=(12, 0))
        columns.columnconfigure(0, weight=0, minsize=340)
        columns.columnconfigure(1, weight=1)

        left = tk.Frame(columns, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = tk.Frame(columns, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")

        self._build_connection(left)
        self._build_options(left)
        self._build_bluetooth(left)
        self._build_run(right)
        self._build_system(right)
        self._build_output(root)

    def _build_header(self, parent) -> None:
        bar = tk.Frame(parent, bg=BG)
        bar.pack(fill="x")
        titles = tk.Frame(bar, bg=BG)
        titles.pack(side="left")
        tk.Label(titles, text="Sound Vision", bg=BG, fg=HEADING,
                 font=(FONT, 17, "bold"), anchor="w").pack(anchor="w")
        tk.Label(titles, text="Raspberry Pi console", bg=BG, fg=MUTED,
                 font=(FONT, 9), anchor="w").pack(anchor="w")

        conn = tk.Frame(bar, bg=BG)
        conn.pack(side="right")
        tk.Label(conn, text="Host", bg=BG, fg=MUTED, font=(FONT, 9)).grid(
            row=0, column=0, sticky="e", padx=(0, 6))
        tk.Entry(conn, textvariable=self.host, font=(FONT, 9), bd=0,
                 relief="flat", bg=CARD, fg=TEXT, insertbackground=TEXT,
                 highlightthickness=1, highlightbackground=BORDER,
                 highlightcolor=ACCENT, width=27).grid(row=0, column=1)
        make_button(conn, "Test", self._test_connection, "ghost").grid(
            row=0, column=2, padx=(6, 0))

    def _build_connection(self, parent) -> None:
        shell, body = make_card(parent, "Setup (one time)")
        shell.pack(fill="x", pady=(0, 10))
        for text, cmd in (("Set up SSH key", self._setup_key),
                          ("Grant realtime scheduling", self._setup_realtime),
                          ("Allow power control", self._setup_sudo)):
            make_button(body, text, cmd, "secondary", anchor="w").pack(
                fill="x", pady=2)

    def _build_options(self, parent) -> None:
        shell, body = make_card(parent, "Options")
        shell.pack(fill="x", pady=(0, 10))
        body.columnconfigure(1, weight=1)
        for row, (label, var) in enumerate((("Config", self.config_name),
                                            ("Audio device", self.device),
                                            ("Duration", self.duration))):
            tk.Label(body, text=label, bg=CARD, fg=MUTED, font=(FONT, 9)).grid(
                row=row, column=0, sticky="w", pady=3)
            tk.Entry(body, textvariable=var, font=(FONT, 9), bd=0, relief="flat",
                     bg=TINT, fg=TEXT, insertbackground=TEXT,
                     highlightthickness=1, highlightbackground=BORDER,
                     highlightcolor=ACCENT).grid(row=row, column=1, sticky="ew",
                                                 padx=(10, 0), pady=3)
        flags = tk.Frame(body, bg=CARD)
        flags.grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))
        for text, var in (("realtime", self.realtime), ("--no-show", self.no_show)):
            tk.Checkbutton(flags, text=text, variable=var, bg=CARD, fg=TEXT,
                           activebackground=CARD, activeforeground=TEXT,
                           selectcolor=TINT, font=(FONT, 9), bd=0,
                           highlightthickness=0).pack(side="left", padx=(0, 12))

    def _build_bluetooth(self, parent) -> None:
        shell, body = make_card(parent, "Bluetooth audio")
        shell.pack(fill="both", expand=True, pady=(0, 10))
        row = tk.Frame(body, bg=CARD)
        row.pack(fill="x")
        for text, cmd in (("Scan", self._bt_scan),
                          ("Pair + connect", self._bt_pair),
                          ("Connect", self._bt_connect),
                          ("Disconnect", self._bt_disconnect)):
            make_button(row, text, cmd, "secondary").pack(side="left",
                                                          padx=(0, 4))
        tk.Label(body, text="In the case, lid open, hold the button until the "
                            "light flashes white.", bg=CARD, fg=MUTED,
                 font=(FONT, 8), wraplength=290, justify="left").pack(
            anchor="w", pady=(10, 4))
        self.bt_list = tk.Listbox(body, height=5, bg=TINT, fg=TEXT,
                                  selectbackground=ACCENT, selectforeground="#f6f3f0",
                                  font=(FONT, 9), bd=0, relief="flat",
                                  highlightthickness=1, highlightbackground=BORDER,
                                  activestyle="none")
        self.bt_list.pack(fill="both", expand=True)
        make_button(body, "Audio sinks", self._bt_sinks, "ghost",
                    anchor="w").pack(fill="x", pady=(6, 0))

    def _build_run(self, parent) -> None:
        shell, body = make_card(parent, "Run")
        shell.pack(fill="x", pady=(0, 10))
        for column in range(4):
            body.columnconfigure(column, weight=1)
        for index, (label, _, kind) in enumerate(RUN_BUTTONS):
            make_button(body, label, lambda lb=label: self._run_button(lb), kind
                        ).grid(row=index // 4, column=index % 4, sticky="ew",
                               padx=3, pady=3)
        make_button(body, "Pull frames to PC", self._pull_frames, "ghost").grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=3, pady=(8, 2))
        make_button(body, "Stop", self._stop, "danger").grid(
            row=2, column=2, columnspan=2, sticky="ew", padx=3, pady=(8, 2))

    def _build_system(self, parent) -> None:
        shell, body = make_card(parent, "System")
        shell.pack(fill="x", pady=(0, 10))
        for column in range(4):
            body.columnconfigure(column, weight=1)
        for index, (label, cmd) in enumerate(SYSTEM_BUTTONS):
            make_button(body, label, lambda c=cmd, lb=label: self._spawn(
                self._ssh_raw(c), lb), "secondary").grid(
                row=0, column=index, sticky="ew", padx=3)
        danger = tk.Frame(body, bg=CARD)
        danger.grid(row=1, column=0, columnspan=4, sticky="w", pady=(10, 0))
        make_button(danger, "Reboot", lambda: self._power("reboot"),
                    "danger").pack(side="left")
        make_button(danger, "Shutdown", lambda: self._power("poweroff"),
                    "danger").pack(side="left", padx=6)
        make_button(danger, "Clear log", self._clear, "ghost").pack(side="left",
                                                                    padx=6)

    def _build_output(self, parent) -> None:
        bar = tk.Frame(parent, bg=BG)
        bar.pack(fill="x", pady=(12, 4))
        self._dot = tk.Label(bar, text="\u25cf", bg=BG, fg=MUTED,
                             font=(FONT, 10))
        self._dot.pack(side="left")
        tk.Label(bar, textvariable=self.status, bg=BG, fg=TEXT,
                 font=(FONT, 9)).pack(side="left", padx=(6, 0))

        shell = tk.Frame(parent, bg=BORDER)
        shell.pack(fill="both", expand=True)
        inner = tk.Frame(shell, bg=SUNKEN)
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        self.output = tk.Text(inner, wrap="none", height=13, bg=SUNKEN, fg=TEXT,
                              insertbackground=TEXT, font=(MONO, 9), bd=0,
                              relief="flat", padx=12, pady=10)
        scroll = tk.Scrollbar(inner, command=self.output.yview, bd=0,
                              relief="flat", bg=TINT, troughcolor=TINT,
                              activebackground=BORDER, width=12)
        self.output.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.output.pack(fill="both", expand=True)

    # -- settings ----------------------------------------------------------- #
    def _load_settings(self) -> None:
        try:
            saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
            self.host.set(saved.get("host", DEFAULT_HOST))
            self.config_name.set(saved.get("config", DEFAULT_CONFIG))
            self.device.set(saved.get("device", ""))
        except Exception:
            pass

    def _save_settings(self) -> None:
        try:
            SETTINGS.write_text(json.dumps({
                "host": self.host.get(),
                "config": self.config_name.get(),
                "device": self.device.get(),
            }, indent=2), encoding="utf-8")
        except Exception:
            pass

    # -- command construction ------------------------------------------------ #
    def _inner(self, label: str) -> str:
        spec = next(s for lb, s, _ in RUN_BUTTONS if lb == label)
        device = self.device.get().strip()
        duration = self.duration.get().strip()
        return spec.format(
            config=self.config_name.get().strip() or DEFAULT_CONFIG,
            device=f' --device "{device}"' if device else "",
            duration=f" --duration {duration}" if duration else "",
            no_show=" --no-show" if (self.no_show.get() and "live" in spec) else "",
        )

    def _python(self) -> str:
        return ("sudo chrt -f 80 .venv/bin/python" if self.realtime.get()
                else ".venv/bin/python")

    def _ssh(self, inner: str) -> list[str]:
        return self._ssh_raw(f"cd {REMOTE_DIR} && {self._python()} run.py {inner}")

    def _ssh_raw(self, remote: str) -> list[str]:
        return ["ssh", "-t", self.host.get(), remote]

    # -- running ------------------------------------------------------------- #
    def _run_button(self, label: str) -> None:
        inner = self._inner(label)
        if inner.startswith("tools/"):
            self._spawn(self._ssh_raw(
                f"cd {REMOTE_DIR} && .venv/bin/python {inner}"), label)
        else:
            self._spawn(self._ssh(inner), label)

    def _spawn(self, argv: list[str], label: str) -> None:
        if self._process is not None:
            self._note("a command is already running - press Stop first\n")
            return
        self._save_settings()
        self._note(f"\n$ {' '.join(argv)}\n")
        self._set_status(f"running: {label}", ACCENT)
        try:
            self._process = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, bufsize=0)
        except FileNotFoundError:
            self._note("ssh not found on PATH\n")
            self._process = None
            self._set_status("idle", MUTED)
            return
        threading.Thread(target=self._reader, args=(self._process, False),
                         daemon=True).start()

    def _capture(self, argv: list[str], callback) -> None:
        """Run a command and hand its whole output to a callback."""
        if self._process is not None:
            self._note("a command is already running - press Stop first\n")
            return
        self._capture_cb = callback
        self._capture_buf = ""
        self._set_status("scanning", ACCENT)
        try:
            self._process = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, bufsize=0)
        except FileNotFoundError:
            self._note("ssh not found on PATH\n")
            self._process = None
            self._set_status("idle", MUTED)
            return
        threading.Thread(target=self._reader, args=(self._process, True),
                         daemon=True).start()

    def _set_status(self, text: str, colour: str) -> None:
        self.status.set(text)
        self._dot.configure(fg=colour)

    def _reader(self, process: subprocess.Popen, capture: bool) -> None:
        try:
            while True:
                chunk = process.stdout.read(256)
                if not chunk:
                    break
                text = chunk.decode("utf-8", "replace")
                if capture:
                    self._capture_buf += text
                self._queue.put(text)
        except Exception as exc:                       # pragma: no cover
            self._queue.put(f"\n[read error: {exc}]\n")
        finally:
            code = process.wait()
            self._queue.put(f"\n[exited with {code}]\n")
            self._process = None

    def _drain(self) -> None:
        dirty = False
        try:
            while True:
                self._feed(self._queue.get_nowait())
                dirty = True
        except queue.Empty:
            pass
        if dirty and self._process is None:
            self._set_status("idle", OLIVE)
            if self._capture_cb is not None:
                callback, self._capture_cb = self._capture_cb, None
                try:
                    callback(self._capture_buf)
                except Exception as exc:               # pragma: no cover
                    self._note(f"[callback error: {exc}]\n")
        self.after(60, self._drain)

    def _feed(self, text: str) -> None:
        """Insert text, treating \\r as 'overwrite the line being written'.

        The live status line is written that way, and without this it would appear
        as one near-identical line per second rather than one changing line.
        """
        for char in text:
            if char == "\r":
                self._pending = ""
            elif char == "\n":
                self._note(self._pending + "\n")
                self._pending = ""
            else:
                self._pending += char

    def _note(self, text: str) -> None:
        self.output.insert("end", text)
        self.output.see("end")

    def _clear(self) -> None:
        self.output.delete("1.0", "end")
        self._pending = ""

    def _stop(self) -> None:
        process = self._process
        if process is None:
            return
        self._note("\n[stopping]\n")
        try:
            process.terminate()
        except Exception:
            pass
        self._process = None
        self._set_status("idle", MUTED)

    # -- bluetooth ----------------------------------------------------------- #
    def _bt_scan(self) -> None:
        self.bt_list.delete(0, "end")
        self._note("\nScanning for Bluetooth devices (about 10 s)...\n")
        # scan with a timeout, then list; already-paired devices appear too.
        self._capture(self._ssh_raw(
            "bluetoothctl --timeout 10 scan on >/dev/null 2>&1; "
            "bluetoothctl devices"), self._bt_fill)

    def _bt_fill(self, output: str) -> None:
        self._bt_devices = []
        for line in output.splitlines():
            match = MAC_RE.search(line)
            if match:
                self._bt_devices.append((match.group(1),
                                         match.group(2).strip() or "(no name)"))
        self.bt_list.delete(0, "end")
        for mac, name in self._bt_devices:
            self.bt_list.insert("end", f"  {name}   {mac}")
        self._note(f"  found {len(self._bt_devices)} device(s)\n")
        if not self._bt_devices:
            self._note("  none found. The AirPods must be in pairing mode: in the "
                       "case, lid open,\n  hold the button until the light flashes "
                       "white. Also check bluetooth is up:\n"
                       "      sudo systemctl enable --now bluetooth\n")

    def _selected_mac(self) -> str | None:
        selection = self.bt_list.curselection()
        if not selection:
            if len(self._bt_devices) == 1:
                return self._bt_devices[0][0]
            self._note("  select a device in the list first\n")
            return None
        return self._bt_devices[selection[0]][0]

    def _bt_pair(self) -> None:
        mac = self._selected_mac()
        if not mac:
            return
        self._spawn(self._ssh_raw(
            f"bluetoothctl pair {mac}; bluetoothctl trust {mac}; "
            f"bluetoothctl connect {mac}; sleep 2; "
            f"bluetoothctl info {mac} | head -8"), f"pair {mac}")

    def _bt_connect(self) -> None:
        mac = self._selected_mac()
        if mac:
            self._spawn(self._ssh_raw(
                f"bluetoothctl connect {mac}; sleep 2; pactl list short sinks"),
                f"connect {mac}")

    def _bt_disconnect(self) -> None:
        mac = self._selected_mac()
        if mac:
            self._spawn(self._ssh_raw(f"bluetoothctl disconnect {mac}"),
                        f"disconnect {mac}")

    def _bt_sinks(self) -> None:
        self._spawn(self._ssh_raw(
            "pactl list short sinks; echo; cd ~/soundvision && "
            ".venv/bin/python -c \"import sounddevice as sd; "
            "print(sd.query_devices())\""), "audio sinks")

    # -- system -------------------------------------------------------------- #
    def _power(self, action: str) -> None:
        verb = "Reboot" if action == "reboot" else "Shut down"
        if not messagebox.askyesno(
                verb, f"{verb} the Pi now?\n\nThis ends the SSH session and takes "
                      f"the Pi offline until it is started again."):
            return
        self._note(f"\n{verb}ing - the connection will drop.\n")
        self._spawn(self._ssh_raw(f"sudo {action}"), action)

    # -- one-time setup ------------------------------------------------------ #
    def _terminal(self, remote: str) -> None:
        """Run a command in a real terminal, so a password can be typed."""
        subprocess.Popen(f'start cmd /k ssh {self.host.get()} "{remote}"',
                         shell=True)

    def _test_connection(self) -> None:
        self._spawn(["ssh", self.host.get(), "uname -a; hostname"],
                    "test connection")

    def _setup_key(self) -> None:
        key = Path.home() / ".ssh" / "id_ed25519.pub"
        self._note("\nSetting up a passwordless key. A terminal will open and ask "
                   "for the Pi's password once.\n")
        if not key.exists():
            self._note(f"  generating {key}...\n")
            subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "",
                            "-f", str(key.with_suffix(""))], capture_output=True)
        try:
            pub = key.read_text(encoding="utf-8").strip()
        except Exception as exc:
            self._note(f"  could not read {key}: {exc}\n")
            return
        self._terminal(
            f'mkdir -p ~/.ssh && chmod 700 ~/.ssh && '
            f'echo "{pub}" >> ~/.ssh/authorized_keys && '
            f'chmod 600 ~/.ssh/authorized_keys && echo DONE')

    def _setup_realtime(self) -> None:
        self._note("\nGranting realtime scheduling to the venv python, so chrt "
                   "needs no sudo.\n")
        self._terminal(f'cd {REMOTE_DIR} && sudo setcap cap_sys_nice+ep '
                       f'$(readlink -f .venv/bin/python3) && echo DONE')

    def _setup_sudo(self) -> None:
        self._note(
            "\nThis adds a narrow sudoers rule: passwordless sudo for chrt, "
            "reboot and\npoweroff, and nothing else. It is what makes Reboot and "
            "Shutdown one click.\nA terminal will open for your password.\n"
            "\nSkip it if you prefer - those buttons still work, they just cannot\n"
            "prompt for a password from here.\n")
        rule = ("braille ALL=(ALL) NOPASSWD: /usr/bin/chrt, /usr/sbin/reboot, "
                "/usr/sbin/poweroff")
        self._terminal(
            f'F=/etc/sudoers.d/soundvision-gui; '
            f'echo "{rule}" | sudo tee $F >/dev/null && sudo chmod 440 $F && '
            f'sudo visudo -cf $F && echo "OK - power control enabled"')

    def _pull_frames(self) -> None:
        self._spawn(["scp", "-r", f"{self.host.get()}:frames",
                     str(Path.home() / "frames_pi")], "pull frames")

    def on_close(self) -> None:
        self._stop()
        self.destroy()


def main() -> int:
    app = PiConsole()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
