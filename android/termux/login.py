"""Signs Claude Code in with the browser of the user's phone, for a TV or another device without a browser.

`claude setup-token` is made for devices without a browser: it shows an address, waits for the code that Claude's page gives after the
sign-in, and then shows a token that is good for a year. This puts the address and a field for the code on a page for the phone, and
keeps the token. setup.sh runs it, with the app's key and port filled in.
"""
import fcntl
import html
import os
import pty
import re
import secrets
import select
import signal
import socket
import struct
import termios
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import pyte
import segno

SIZE = 40, 1000  # so wide that neither the address nor the token is broken
ADDRESS = r"(https://\S+/oauth/authorize\?\S+)[\s\S]*Paste code here"
TOKEN = r"valid for [^)]*\):\s+(\S+)[\s\S]*Store this token"  # the text after it says that it is all there
TEXTS = {
    "ko": ("Claude Code 연결", "Claude 로그인 페이지를 열고 승인하세요.", "로그인 페이지 열기", "그 페이지에 나온 코드를 복사해 여기에 붙여넣으세요.", "연결",
           "Claude가 이 코드를 받아들이지 않았습니다. 1번부터 다시 해 주세요.", "연결했습니다. TV를 보세요."),
    "zh": ("连接 Claude Code", "打开 Claude 登录页面并授权。", "打开登录页面", "复制该页面显示的代码，粘贴到这里。", "连接",
           "Claude 没有接受此代码。请从第 1 步重新开始。", "已连接。请看电视。"),
    "en": ("Connect Claude Code", "Open Claude's sign-in page and approve.", "Open the sign-in page", "Copy the code that the page shows and paste it here.",
           "Connect", "Claude did not accept this code. Please start again from step 1.", "Connected. Look at the TV."),
}
STYLE = (":root{color-scheme:light dark}body{font:18px/1.5 sans-serif;max-width:30em;margin:2em auto;padding:0 1em;word-break:keep-all}"
         "a,button{display:block;width:100%;box-sizing:border-box;padding:.8em;border:0;border-radius:.6em;background:#c15f3c;color:#fff;"
         "font:inherit;text-align:center;text-decoration:none}input{width:100%;box-sizing:border-box;padding:.8em;margin:0 0 .8em;font:inherit}")


class SetupToken:
    """The command in a terminal of its own, which it insists on."""

    def __init__(self) -> None:
        self.screen = pyte.Screen(SIZE[1], SIZE[0])  # it only prints what has changed, so the bare output holds no whole token
        self.stream = pyte.ByteStream(self.screen)
        self.pid, self.fd = pty.fork()
        if not self.pid:
            fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("4H", *SIZE, 0, 0))
            os.environ["BROWSER"] = "true"  # the program, which does nothing
            os.execvp("claude", ["claude", "setup-token"])
        self.address = self.wait(ADDRESS, 60)

    def wait(self, pattern: str, seconds: float) -> str:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            time.sleep(0.3)
            try:
                while select.select([self.fd], [], [], 0)[0]:
                    self.stream.feed(os.read(self.fd, 65536))
            except OSError:  # it has ended
                return ""
            if found := re.search(pattern + "|(?=OAuth error|Invalid code)", "\n".join(self.screen.display)):
                return found[1] or ""
        return ""

    def token(self, code: str) -> str:
        os.write(self.fd, code.encode())
        time.sleep(0.5)  # else Enter counts as part of what was pasted
        os.write(self.fd, b"\r")
        return self.wait(TOKEN, 60)

    def close(self) -> None:
        os.kill(self.pid, signal.SIGKILL)
        os.waitpid(self.pid, 0)
        os.close(self.fd)


class Page(BaseHTTPRequestHandler):
    path_wanted = "/" + secrets.token_urlsafe(6)  # so that nobody else in the network finds it
    claude: SetupToken
    done = False
    busy = threading.Lock()
    told = threading.Event()

    def do_GET(self) -> None:
        self.answer()

    def do_POST(self) -> None:
        body = self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4096)).decode(errors="replace")
        code = parse_qs(body).get("code", [""])[0].strip()
        if self.path != self.path_wanted:
            return self.answer()
        with self.busy:  # the button may be tapped twice
            if not Page.done:
                token = Page.claude.token(code) if re.fullmatch(r"[\w.~#-]{8,1000}", code, re.ASCII) else ""
                if token:
                    file = Path(__file__).parent / "token"
                    file.touch(0o600)
                    file.write_text(token)
                    Page.done = True
                else:
                    Page.claude.close()
                    Page.claude = SetupToken()
        self.answer(wrong=not Page.done)
        if Page.done:
            self.told.set()

    def answer(self, wrong: bool = False) -> None:
        if self.path != self.path_wanted:
            return self.send_error(404)
        wanted = self.headers.get("Accept-Language", "")[:2]
        title, first, link, second, button, refused, done = TEXTS.get(wanted, TEXTS["en"])
        text = f"<h1>{title}</h1>"
        if Page.done:
            text += f"<p>{done}</p>"
        else:
            text += f"<p><b>{refused}</b></p>" * wrong
            text += f"<p>1. {first}</p><a href='{html.escape(Page.claude.address)}' target=_blank rel=noreferrer>{link}</a>"
            text += f"<form method=post><p>2. {second}</p><input name=code required autocomplete=off autocapitalize=off><button>{button}</button></form>"
        page = f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>{title}</title><style>{STYLE}</style>{text}"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page.encode())))
        self.end_headers()
        self.wfile.write(page.encode())

    def log_message(self, *_: object) -> None:
        pass


def own_address() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))  # sends nothing, but chooses the network
        return s.getsockname()[0]


def main() -> None:
    Page.claude = SetupToken()
    if not Page.claude.address:
        raise SystemExit(1)
    server = ThreadingHTTPServer(("0.0.0.0", 0), Page)  # a browser may hold a second connection open
    address = f"http://{own_address()}:{server.server_port}{Page.path_wanted}"
    rows = "/".join("".join(str(int(dark)) for dark in row) for row in segno.make_qr(address, error="l").matrix)
    print(address)
    with socket.create_connection(("127.0.0.1", int("@PORT@"))) as app:
        app.sendall(f"@KEY@ scan {address} {rows}".encode())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Page.told.wait()


if __name__ == "__main__":
    main()
