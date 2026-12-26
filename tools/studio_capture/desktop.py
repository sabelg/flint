"""Isolated, on-demand X11 desktop. No listener outside the private SSH socket."""

import asyncio
import ctypes
import os
import re
import subprocess
import tempfile
from pathlib import Path

from jobs import HERE, PROJECT, RUNTIME, lock


def align(env, width, height, scale):
    # This helper acts as the window manager only for our isolated TigerVNC screen.
    def output(*args, data=None):
        return subprocess.check_output(args, input=data, env=env, timeout=3, text=True)

    tree = output("xwininfo", "-root", "-tree")
    match = re.search(r'(0x[0-9a-f]+) "FLINT STUDIO', tree, re.IGNORECASE)
    if not match:
        raise RuntimeError("Waiting for the native window")
    modes = output("xrandr")
    name = f"studio-{width}x{height}"
    if f"current {width} x {height}," not in modes:
        if name not in modes:
            output(
                "xrandr",
                "--newmode",
                name,
                "100",
                *[str(v + i) for v in (width, height) for i in (0, 2, 4, 8)],
            )
            output("xrandr", "--addmode", "VNC-0", name)
        output("xrandr", "--output", "VNC-0", "--mode", name)
        for other in re.findall(r"^\s+(studio-\d+x\d+)\s", modes, re.MULTILINE):
            if other != name:
                output("xrandr", "--delmode", "VNC-0", other)
                output("xrandr", "--rmmode", other)
    output("xrdb", "-nocpp", "-merge", data=f"Xft.dpi: {round(96 * scale)}\n")
    x = ctypes.CDLL("libX11.so.6")
    ptr = ctypes.c_void_p
    x.XOpenDisplay.restype = ptr
    x.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x.XMoveResizeWindow.argtypes = [
        ptr,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
    ]
    x.XCloseDisplay.argtypes = [ptr]
    display = x.XOpenDisplay(env["DISPLAY"].encode())
    if not display:
        raise RuntimeError("Cannot open the private display")
    try:
        x.XMoveResizeWindow(display, int(match[1], 16), 0, 0, width, height)
    finally:
        x.XCloseDisplay(display)


class Desktop:
    def __init__(self):
        self.mutex = asyncio.Lock()
        self.processes = []
        self.session = self.lease = self.log = None
        self.rfb = None

    async def stop(self):
        for proc in reversed(self.processes):
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 6)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
        self.processes.clear()
        if self.log:
            self.log.close()
        if self.session:
            self.session.cleanup()
        if self.lease:
            self.lease.close()
        self.session = self.lease = self.log = self.rfb = None

    async def fit(self, width, height, scale):
        async with self.mutex:
            if self.processes and any(p.returncode is not None for p in self.processes):
                await self.stop()
            if not self.processes:
                self.lease = lock(RUNTIME / "run.lock")
                if not self.lease:
                    raise ValueError(
                        "Another native session is open. Save and close that SSH session before launching native Studio. Web editing remains available."
                    )
                self.session = tempfile.TemporaryDirectory(
                    dir=RUNTIME, prefix="workspace-"
                )
                session = Path(self.session.name)
                self.rfb = session / "rfb"
                self.log = (RUNTIME / "workspace-desktop.log").open("w")
                # Only this bridge process uses this isolated display.
                display = ":97"
                auth = session / "auth"
                auth.touch()
                os.environ["XAUTHORITY"] = str(auth)
                self.env = dict(
                    os.environ, DISPLAY=display, FLINT_BACKEND="x11", FLINT_WINDOWED="1"
                )
                self.env.pop("WAYLAND_DISPLAY", None)
                self.env.setdefault("FLINT_STUDIO_QUALITY", "high")

                async def launch(*args):
                    self.processes.append(
                        await asyncio.create_subprocess_exec(
                            *args,
                            env=self.env,
                            cwd=HERE.parents[1],
                            stdout=self.log,
                            stderr=self.log,
                            start_new_session=True,
                        )
                    )

                try:
                    await asyncio.to_thread(
                        subprocess.run,
                        [
                            "xauth",
                            "-f",
                            auth,
                            "add",
                            display,
                            ".",
                            os.urandom(16).hex(),
                        ],
                        check=True,
                    )
                    await launch(
                        RUNTIME / "deps/usr/bin/Xtigervnc",
                        display,
                        "-auth",
                        auth,
                        "-geometry",
                        f"{width}x{height}",
                        "-depth",
                        "24",
                        "-nolisten",
                        "tcp",
                        "-localhost",
                        "yes",
                        "-rfbport",
                        "-1",
                        "-rfbunixpath",
                        self.rfb,
                        "-SecurityTypes",
                        "None",
                        "-NeverShared",
                        "-DisconnectClients",
                        "-AcceptSetDesktopSize=0",
                        "-FrameRate",
                        "30",
                    )
                    for _ in range(100):
                        if self.rfb.is_socket():
                            break
                        if self.processes[0].returncode is not None:
                            raise RuntimeError("Private display failed")
                        await asyncio.sleep(0.05)
                    else:
                        raise RuntimeError("Display startup timed out")
                    await launch(
                        Path(
                            os.getenv(
                                "FLINT_STUDIO_BIN",
                                HERE.parents[1] / "build/flint-studio",
                            )
                        ),
                        "--project",
                        PROJECT,
                        "--panel",
                        "assets",
                    )
                    for _ in range(120):
                        if self.processes[-1].returncode is not None:
                            raise RuntimeError("Studio failed to start")
                        try:
                            await asyncio.to_thread(
                                align, self.env, width, height, scale
                            )
                            return
                        except RuntimeError:
                            await asyncio.sleep(0.1)
                    raise RuntimeError("Studio window startup timed out")
                except BaseException:
                    await self.stop()
                    raise
            await asyncio.to_thread(align, self.env, width, height, scale)
