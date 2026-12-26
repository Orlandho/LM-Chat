"""Uses the prototype in a real terminal: a pty on Linux and macOS, ConPTY on Windows. Prints what happened."""
from __future__ import annotations

import os
import re
import sys
import threading
import time
from pathlib import Path

import pyte

HERE = Path(__file__).resolve().parent
WIN = sys.platform == "win32"
W, H = 100, 30
START, END = "\x1b[200~", "\x1b[201~"


class Term:
    def __init__(self, argv, env=None, prefix=()):
        environ = {**os.environ, "TERM": "xterm-256color", "PYTHONUTF8": "1", "LMCHAT_PIECE_S": "0.01", **(env or {})}
        environ.pop("NO_COLOR", None) if not env or "NO_COLOR" not in env else None
        if WIN:
            from winpty import PtyProcess
            self.p = PtyProcess.spawn(list(argv), dimensions=(H, W), env=environ, cwd=str(HERE))
        else:
            from ptyprocess import PtyProcess
            self.p = PtyProcess.spawn(list(argv), dimensions=(H, W), env=environ, cwd=str(HERE))
        self.screen = pyte.Screen(W, H)
        self.stream = pyte.Stream(self.screen)
        self.raw, self.lock, self.closed = "", threading.Lock(), False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        import codecs
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        while True:
            try:
                got = self.p.read(65536)
            except (EOFError, OSError, ConnectionAbortedError):
                self.closed = True
                return
            text = got if isinstance(got, str) else dec.decode(got)
            with self.lock:
                self.raw += text
                # pyte does not know these private sequences
                self.stream.feed(re.sub(r"\x1b\[[<>=?][0-9;]*[a-zA-Z$]+[a-z]?|\x1b\][^\x07]*\x07", "", text))

    def send(self, text):
        self.p.write(text if WIN else text.encode())

    def text(self):
        with self.lock:
            return "\n".join(self.screen.display)

    def wait(self, what, limit=20.0, gone=False):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            if (what in self.text()) != gone:
                return True
            time.sleep(0.03)
        return False

    def ended(self, limit=10.0):
        end = time.monotonic() + limit
        while time.monotonic() < end and self.p.isalive():
            time.sleep(0.05)
        return not self.p.isalive()


results = []


def check(name, ok, note=""):
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + str(note) if note else ''}", flush=True)


def demo(**env):
    argv = [sys.executable, str(HERE / "demo.py")]
    if ssh := os.environ.get("PROBE_SSH"):
        names = "LMCHAT_PIECE_S NO_COLOR PYTHONUTF8"
        argv = ["ssh", "-tt", "-q", "-p", "2222", "-i", f"{ssh}/key", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                "-o", f"SendEnv={names}", "root@127.0.0.1", " ".join(argv)]
    term = Term(argv, env)
    check("starts", term.wait("Ready", 30), term.text().strip()[:200] if not term.wait("Ready", 0.1) else "")
    return term


def main():
    print(sys.platform, sys.version.split()[0])
    t = demo()
    begin = time.monotonic()
    t.send("¿Qué hay en la escena?"); time.sleep(0.2); t.send("\r")
    check("streams an answer with a table", t.wait("avancen.", 30) and t.wait("Ready"), f"{time.monotonic() - begin:.1f} s")
    check("accents and drawing characters", "Luces" in t.text() and "│" in t.text())
    frames = t.raw.count("\x1b[?2026h")
    print(f"     bytes so far {len(t.raw)}, synchronized frames {frames}")

    # A long paste, with the marks that a terminal puts around it
    big = "\n".join(f"línea {n}: " + "x" * 60 for n in range(2000))
    begin = time.monotonic()
    t.send(START + big.replace("\n", "\r") + END)
    check("a paste of 2,000 lines is one piece", t.wait("[Pasted text 1: 2000 lines]", 30), f"{time.monotonic() - begin:.2f} s")
    t.send("\r")
    check("and arrives whole", t.wait(f"Recibí {len(big)} caracteres en 2000 líneas", 30))
    t.wait("Ready")

    # The same without the marks, as a terminal that does not have them
    t.send("uno\rdos\rtres")
    time.sleep(0.8)
    shown = t.text()
    check("a paste without marks does not send its first line", "Recibí 3 caracteres" not in shown and "tres" in shown)
    t.send("\x03"); time.sleep(0.4)
    check("Ctrl-C with text empties the box", t.wait("Ask about the stage", 3))

    # A question: what was typed before it does not answer it
    t.send("Mueve la carga azul"); time.sleep(0.2); t.send("\r")
    for _ in range(60):  # somebody goes on typing while the question comes up
        t.send("y"); time.sleep(0.02)
    check("keys typed while the question comes up do not answer", t.wait("Approve 3 changes?", 5) and "nothing to save" in t.text())
    t.send(START + "y\ry\ra\r" + END); time.sleep(0.15)
    check("nor does a paste", "Approve 3 changes?" in t.text() and "nothing to save" in t.text())
    time.sleep(0.8); t.send("y")
    check("a y after a pause does", t.wait("changes not saved", 10))
    t.wait("Ready")

    # Ctrl-C in a turn
    t.send("Un texto largo"); time.sleep(0.2); t.send("\r"); t.wait("Writing", 10); time.sleep(0.5)
    begin = time.monotonic(); t.send("\x03")
    check("Ctrl-C stops an answer", t.wait("Stopped.", 5), f"{time.monotonic() - begin:.2f} s")
    t.wait("Ready")

    # Code that never ends
    t.send("Un bucle sin fin"); time.sleep(0.2); t.send("\r"); t.wait("Run this Python code?", 10); time.sleep(0.8); t.send("y")
    time.sleep(1.5)
    begin = time.monotonic(); t.send("\x03")
    check("Ctrl-C stops Python code that never ends", t.wait("Ready", 8) or t.wait("Stopped.", 1), f"{time.monotonic() - begin:.2f} s")
    check("what USD writes on stderr stays off the screen", "noise of USD" not in t.text())

    # Another size
    t.p.setwinsize(20, 60)
    with t.lock:
        t.screen.resize(20, 60)
    time.sleep(1)
    check("follows the size of the terminal", "Ready" in t.text())
    t.p.setwinsize(H, W)
    with t.lock:
        t.screen.resize(H, W)
    time.sleep(0.5)

    # The end
    t.send("\x03"); check("Ctrl-C asks before it leaves", t.wait("Press Ctrl+C again", 3))
    t.send("\x03"); check("and then leaves", t.ended(15))
    time.sleep(0.5)
    tail = t.raw[t.raw.rfind("\x1b[?1049l"):]
    check("the terminal comes back, with the conversation", "\x1b[?1049l" in t.raw and "\x1b[?25h" in tail and "avancen." in tail and "left with 130" in tail)

    t = demo(NO_COLOR="1")
    colors = re.findall(r"\x1b\[[0-9;]*[34]8;[25];[0-9;]*m", t.raw)
    grey = all(len(set(m[m.index("8;2;") + 4:].rstrip("m").split(";")[:3])) == 1 for m in colors if "8;2;" in m)
    check("NO_COLOR has no colors", grey, f"{len(colors)} color codes")
    t.send("\x03"); time.sleep(0.2); t.send("\x03"); t.ended()
    print(f"{sum(results)} of {len(results)} ok")
    sys.exit(0 if all(results) else 1)


main()
