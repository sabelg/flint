#!/usr/bin/python3
"""Run a command in a temporary, verified single-monitor GNOME display mode."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import time

from gi.repository import Gio, GLib

SERVICE = "org.gnome.Mutter.DisplayConfig"


def call(method, args=None):
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    return bus.call_sync(SERVICE, "/" + SERVICE.replace(".", "/"), SERVICE,
                         method, args, None, Gio.DBusCallFlags.NONE, 5000, None).unpack()


def state():
    serial, monitors, logical, props = call("GetCurrentState")
    if len(monitors) != 1 or len(logical) != 1 or len(logical[0][5]) != 1:
        raise RuntimeError("Only a single active display is supported")
    spec, modes, _ = monitors[0]
    current, = (m for m in modes if m[-1].get("is-current"))
    result = dict(connector=spec[0], mode=current[0], hz=current[3],
                  logical=logical[0][:5], layout=props.get("layout-mode"))
    return serial, result, modes


def switch(original, mode, verify=False):
    serial, now, _ = state()
    if now["connector"] != original["connector"]:
        raise RuntimeError("Display has changed")
    properties = {}
    # Omit layout-mode. Mutter rejects even its current value on sessions
    # where dynamic layout changes are disabled.
    group = (*original["logical"], [(original["connector"], mode, {})])
    # Mutter method 0 verifies, 1 applies temporarily. Never persist a mode.
    call("ApplyMonitorsConfig", GLib.Variant("(uua(iiduba(ssa{sv}))a{sv})",
         (serial, 0 if verify else 1, [group], properties)))
    if not verify:
        for _ in range(40):
            time.sleep(.1)
            current = state()[1]
            if current["mode"] == mode and current["logical"] == original["logical"]:
                return current
        raise RuntimeError("Could not confirm display mode " + mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True)
    parser.add_argument("--hz", type=float, default=60)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--check", action="store_true", help="verify without switching")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.check and not command:
        parser.error("provide --check or a command after --")
    _, original, modes = state()
    options = [m for m in modes if f"{m[1]}x{m[2]}" == args.size
               and abs(m[3]-args.hz) < .5 and original["logical"][2] in m[5]]
    if not options:
        parser.error("requested mode is unavailable at the current scale")
    mode = min(options, key=lambda m: abs(m[3]-args.hz))[0]
    record = {}

    def save(phase, value):
        record[phase] = value
        print(phase, value, flush=True)
        if args.log:
            args.log.write_text(json.dumps(record, indent=2) + "\n")

    def stop(*_):
        raise KeyboardInterrupt

    save("initial", original)
    switch(original, mode, verify=True)
    save("verified", mode)
    if args.check:
        return 0
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        save("active", switch(original, mode))
        time.sleep(2)
        return subprocess.run(command, timeout=args.timeout).returncode
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        restored = switch(original, original["mode"])
        save("restored", restored)
        if restored != original:
            raise RuntimeError("Original display configuration was not restored")


if __name__ == "__main__":
    raise SystemExit(main())
