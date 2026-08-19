"""Tests for the Upstox V3 market feed — no network, no tokens."""

from __future__ import annotations

import struct
import threading
import time
import unittest

from trading_bot.core.models import OptionChain, OptionLeg, OptionStrike
from trading_bot.core.upstox_client import UpstoxClient
from trading_bot.core.upstox_feed import FeedStore, decode_feed_response
from trading_bot.core.ws_client import WebSocketClient, WebSocketError


# ---------------------------------------------------------------------------
# Tiny protobuf encoder (test-only) to build FeedResponse bytes
# ---------------------------------------------------------------------------
def _varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _tag(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _bytes_field(field: int, payload: bytes) -> bytes:
    return _tag(field, 2) + _varint(len(payload)) + payload


def _double_field(field: int, v: float) -> bytes:
    # protobuf double (fixed64) is little-endian on the wire
    return _tag(field, 1) + struct.pack("<d", v)


def _varint_field(field: int, v: int) -> bytes:
    return _tag(field, 0) + _varint(v)


def _ltpc(ltp: float, ltt: int, ltq: int, cp: float) -> bytes:
    return (_double_field(1, ltp) + _varint_field(2, ltt) +
            _varint_field(3, ltq) + _double_field(4, cp))


def _flg(ltp: float, oi: float, iv: float, vtt: int) -> bytes:
    return (_bytes_field(1, _ltpc(ltp, 100, 5, 90.0)) +
            _varint_field(4, vtt) + _double_field(5, oi) + _double_field(6, iv))


def _feed_entry(key: str, feed: bytes) -> bytes:
    return _bytes_field(1, key.encode()) + _bytes_field(2, feed)


def _live_feed_payload(feed_key: str, feed: bytes) -> bytes:
    """FeedResponse{type=1, feeds{key: Feed}, currentTs}."""
    return (_varint_field(1, 1) +
            _bytes_field(2, _feed_entry(feed_key, feed)) +
            _varint_field(3, 1780000000000))


class TestFeedDecode(unittest.TestCase):
    def test_decodes_live_feed_with_flg(self):
        buf = _live_feed_payload("NSE_FO|12345", _bytes_field(3, _flg(215.5, 300000, 0.132, 7000)))
        out = decode_feed_response(buf)
        self.assertEqual(out["type"], 1)
        self.assertEqual(out["currentTs"], 1780000000000)
        feed = out["feeds"]["NSE_FO|12345"]
        self.assertAlmostEqual(feed["ltp"], 215.5, places=3)
        self.assertAlmostEqual(feed["oi"], 300000, places=0)
        self.assertAlmostEqual(feed["iv"], 0.132, places=4)
        self.assertEqual(feed["vtt"], 7000)

    def test_decodes_full_feed_market_ff(self):
        # Feed{ fullFeed{ marketFF{ ltpc, vtt, oi, iv } } }
        mff = (_bytes_field(1, _ltpc(220.0, 1, 2, 90.0)) +
               _varint_field(6, 12345) + _double_field(7, 99999.0) + _double_field(8, 0.14))
        full = _bytes_field(1, mff)          # FullFeed field 1 = marketFF
        buf = _live_feed_payload("NSE_FO|999", _bytes_field(2, full))  # Feed field 2 = fullFeed
        out = decode_feed_response(buf)
        feed = out["feeds"]["NSE_FO|999"]
        self.assertAlmostEqual(feed["ltp"], 220.0, places=3)
        self.assertAlmostEqual(feed["oi"], 99999.0, places=0)
        self.assertAlmostEqual(feed["iv"], 0.14, places=4)

    def test_unknown_fields_are_skipped(self):
        # ltpc + an unknown varint/double field before oi
        flg = (_bytes_field(1, _ltpc(1.0, 1, 1, 1.0)) +
               _varint_field(9, 42) + _double_field(10, 3.3) +
               _double_field(5, 500.0))
        out = decode_feed_response(_live_feed_payload("k", _bytes_field(3, flg)))
        self.assertAlmostEqual(out["feeds"]["k"]["oi"], 500.0, places=0)


class TestFeedStore(unittest.TestCase):
    def _payload(self):
        return {
            "status": "success",
            "data": [
                {"strike_price": 24500.0, "underlying_spot_price": 24450.0,
                 "call_options": {"instrument_key": "NSE_FO|111",
                                  "market_data": {"oi": 200000}},
                 "put_options": {"instrument_key": "NSE_FO|222",
                                 "market_data": {"oi": 100000}}},
            ],
        }

    def _chain(self):
        return OptionChain(
            symbol="NIFTY", spot=24450.0, timestamp=__import__("datetime").datetime.now(),
            source="upstox", expiries=["2026-08-20"], expiry="2026-08-20",
            strikes=[OptionStrike(24500.0,
                                  ce=OptionLeg(24500.0, "CE", oi=200000, cioi=0, ltp=150.0, iv=0.13),
                                  pe=OptionLeg(24500.0, "PE", oi=100000, cioi=0, ltp=140.0, iv=0.13))])

    def test_overlay_updates_oi_ltp_iv_and_cioi(self):
        store = FeedStore()
        store.build_instrument_map("NIFTY", self._payload())   # baseline oi: CE 200k, PE 100k
        store.on_tick({"NSE_FO|111": {"oi": 230000.0, "ltp": 165.0, "iv": 0.135, "vtt": 5000},
                       "NSE_FO|222": {"oi": 95000.0, "ltp": 130.0, "iv": 0.14, "vtt": 3000}})
        chain = self._chain()
        changed, info = store.apply(chain)
        self.assertTrue(changed)
        self.assertTrue(info["live"])
        ce = chain.strikes[0].ce
        self.assertEqual(ce.oi, 230000)
        self.assertEqual(ce.cioi, 30000)          # 230k - 200k baseline
        self.assertEqual(ce.ltp, 165.0)
        self.assertAlmostEqual(ce.iv, 0.135, places=4)
        self.assertEqual(chain.strikes[0].pe.cioi, -5000)

    def test_no_ticks_means_no_change(self):
        store = FeedStore()
        chain = self._chain()
        changed, info = store.apply(chain)
        self.assertFalse(changed)
        self.assertFalse(info["live"])


class TestWsClient(unittest.TestCase):
    class _FakeSock:
        def __init__(self, rx: bytes = b""):
            self.rx = bytearray(rx)
            self.sent = bytearray()

        def sendall(self, data: bytes):
            self.sent += data

        def recv(self, n: int):
            out = bytes(self.rx[:n])
            del self.rx[:n]
            return out

        def settimeout(self, t):  # noqa: ARG002
            pass

        def close(self):
            pass

    def test_client_frame_is_masked_and_round_trips(self):
        sock = self._FakeSock()
        ws = WebSocketClient("wss://x/y")
        ws._sock = sock
        ws._send_frame(0x2, b"hello")
        frame = bytes(sock.sent)
        self.assertEqual(frame[0] & 0x80, 0x80)          # FIN
        self.assertEqual(frame[0] & 0x0F, 0x2)           # binary
        self.assertTrue(frame[1] & 0x80)                 # masked
        self.assertEqual(frame[1] & 0x7F, 5)
        mask = frame[2:6]
        payload = bytes(b ^ mask[i % 4] for i, b in enumerate(frame[6:]))
        self.assertEqual(payload, b"hello")

    def test_server_frame_unmasked_decodes(self):
        # server frames are NOT masked; build one manually
        payload = b"\x08\x01\x10\x64"                    # some protobuf-ish bytes
        server_frame = bytes([0x82, len(payload)]) + payload
        ws = WebSocketClient("wss://x/y")
        ws._sock = self._FakeSock(server_frame)
        opcode, data = ws.recv()
        self.assertEqual(opcode, 0x2)
        self.assertEqual(data, payload)

    def test_ping_answered_with_pong(self):
        sock = self._FakeSock(bytes([0x89, 0x02, 0xab, 0xcd]))  # ping frame
        ws = WebSocketClient("wss://x/y")
        ws._sock = sock
        with self.assertRaises(WebSocketError):
            ws.recv()  # loop continues on ping -> blocks; fake returns empty -> close error
        # the pong reply should have been sent before the socket dried up
        sent = bytes(sock.sent)
        self.assertEqual(sent[0] & 0x0F, 0xA)             # pong opcode


class TestServerNoToken(unittest.TestCase):
    def test_feed_loop_disables_without_token(self):
        # Hermetic: ignore the developer's .env / token file.
        from unittest import mock
        from trading_bot import config as cfg
        with mock.patch.object(cfg, "UPSTOX_ACCESS_TOKEN", ""), \
                mock.patch.object(cfg, "UPSTOX_REFRESH_TOKEN", ""), \
                mock.patch.object(cfg, "UPSTOX_CLIENT_ID", ""), \
                mock.patch.object(cfg, "UPSTOX_CLIENT_SECRET", ""), \
                mock.patch.object(cfg, "UPSTOX_TOKEN_FILE", ""):
            from trading_bot.server import _feed_loop
            store = FeedStore()
            stop = threading.Event()
            t = threading.Thread(target=_feed_loop, args=(store, stop), daemon=True)
            t.start()
            t.join(timeout=3)
        self.assertFalse(store.connected)
        self.assertIn("no Upstox token", store.error or "")
        self.assertFalse(t.is_alive())


if __name__ == "__main__":
    unittest.main()
