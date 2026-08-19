"""Minimal RFC 6455 WebSocket *client* built on stdlib socket/ssl.

Enough for the Upstox market feed (and similar JSON/binary streams): TLS
handshake with the Sec-WebSocket-Key upgrade, masked client frames, frame
fragmentation, ping/pong keep-alive and a clean close. No third-party
packages.

Usage:
    ws = WebSocketClient("wss://host/path", headers={"Authorization": "Bearer x"})
    ws.connect(timeout=15)
    ws.send_binary(b"payload")
    for opcode, payload in ws:
        if opcode == WebSocketClient.BINARY:
            ...
    ws.close()
"""

from __future__ import annotations

import base64
import os
import socket
import ssl
import struct
import urllib.parse


class WebSocketError(Exception):
    pass


class WebSocketClient:
    TEXT = 0x1
    BINARY = 0x2
    CLOSE = 0x8
    PING = 0x9
    PONG = 0xA

    def __init__(self, url: str, headers: dict | None = None,
                 timeout: float = 20.0) -> None:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("ws", "wss"):
            raise WebSocketError(f"unsupported scheme {parsed.scheme!r}")
        self.host = parsed.hostname or ""
        self.port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        self.path = parsed.path or "/"
        if parsed.query:
            self.path += "?" + parsed.query
        self.secure = parsed.scheme == "wss"
        self.headers = headers or {}
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._ssl: ssl.SSLSocket | None = None
        # Bytes read past the HTTP handshake (same TCP segment as the 101
        # response) that are already WebSocket frames - never discard them.
        self._pending = b""

    # ------------------------------------------------------------ connect --
    def connect(self, timeout: float | None = None) -> None:
        t = timeout or self.timeout
        raw = socket.create_connection((self.host, self.port), timeout=t)
        raw.settimeout(t)
        if self.secure:
            ctx = ssl.create_default_context()
            self._ssl = ctx.wrap_socket(raw, server_hostname=self.host)
            self._sock = self._ssl
        else:
            self._sock = raw
        self._handshake(t)

    def _handshake(self, timeout: float) -> None:
        key = base64.b64encode(os.urandom(16)).decode()
        lines = [
            f"GET {self.path} HTTP/1.1",
            f"Host: {self.host}:{self.port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        for k, v in self.headers.items():
            lines.append(f"{k}: {v}")
        lines.append("")
        lines.append("")
        req = ("\r\n".join(lines)).encode("latin-1")
        self._sendall(req)
        # read the HTTP response head (until \r\n\r\n)
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise WebSocketError("connection closed during handshake")
            buf += chunk
            if len(buf) > 16384:
                raise WebSocketError("handshake response too large")
        head, _, _rest = buf.partition(b"\r\n\r\n")
        status = head.split(b"\r\n", 1)[0].decode("latin-1", "replace")
        if " 101 " not in status:
            # Grab whatever error body the server sent (bounded) for the message.
            body = _rest
            try:
                self._sock.settimeout(3)
                while len(body) < 300:
                    chunk = self._sock.recv(1024)
                    if not chunk:
                        break
                    body += chunk
            except (socket.timeout, OSError):
                pass
            detail = body.decode("latin-1", "replace").strip()[:200]
            raise WebSocketError(f"handshake rejected: {status}"
                                 + (f" - {detail}" if detail else ""))
        self._pending = _rest  # any early frames already received

    # --------------------------------------------------------------- send --
    def send(self, payload: bytes, opcode: int = BINARY) -> None:
        self._send_frame(opcode, payload)

    def send_text(self, text: str) -> None:
        self.send(text.encode("utf-8"), opcode=self.TEXT)

    def send_binary(self, payload: bytes) -> None:
        self.send(payload, opcode=self.BINARY)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        header = bytearray([0x80 | opcode])  # FIN + opcode
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)          # MASK + len
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._sendall(bytes(header) + mask + masked)

    # --------------------------------------------------------------- recv --
    def recv(self, timeout: float | None = None) -> tuple[int, bytes]:
        """Read one full message (handles fragmentation + ping/pong). Returns
        (opcode, payload); CLOSE raises WebSocketError after replying."""
        if timeout is not None:
            self._sock.settimeout(timeout)
        chunks: list[bytes] = []
        msg_opcode = None
        while True:
            opcode, payload, fin = self._recv_frame()
            if opcode == self.PING:
                self._send_frame(self.PONG, payload)
                continue
            if opcode == self.PONG:
                continue
            if opcode == self.CLOSE:
                self._send_frame(self.CLOSE, payload[:2])
                raise WebSocketError("server closed the connection")
            if opcode in (self.TEXT, self.BINARY):
                msg_opcode = opcode
            if payload:
                chunks.append(payload)
            if fin:
                return msg_opcode or 0, b"".join(chunks)

    def __iter__(self):
        while True:
            try:
                yield self.recv()
            except (WebSocketError, socket.timeout, OSError):
                return  # connection dead/closed - caller should reconnect

    def _recv_frame(self) -> tuple[int, bytes, bool]:
        b1, b2 = self._recv_exact(2)
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        n = b2 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._recv_exact(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._recv_exact(8))[0]
        if masked:
            mask = self._recv_exact(4)
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(self._recv_exact(n)))
        else:
            payload = self._recv_exact(n)
        return opcode, payload, fin

    # ------------------------------------------------------------ helpers --
    def _recv_exact(self, n: int, timeout: float | None = None) -> bytes:
        if timeout is not None:
            self._sock.settimeout(timeout)
        out = b""
        # Drain anything already buffered past the handshake first.
        if self._pending:
            take = min(n, len(self._pending))
            out, self._pending = self._pending[:take], self._pending[take:]
        while len(out) < n:
            chunk = self._sock.recv(n - len(out))
            if not chunk:
                raise WebSocketError("connection closed")
            out += chunk
        return out

    def _sendall(self, data: bytes) -> None:
        if self._sock is None:
            raise WebSocketError("not connected")
        self._sock.sendall(data)

    def close(self) -> None:
        try:
            self._send_frame(self.CLOSE, b"\x03\xe8")
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._sock:
                self._sock.close()
        finally:
            self._sock = None
            self._ssl = None
