"""Upstox Market Data Feed V3 — real-time OI / LTP / IV streaming.

The V3 feed is a WebSocket endpoint that streams protobuf-encoded
`FeedResponse` messages (schema in the Upstox SDK's MarketDataFeedV3.proto).
This module contains:

  * `decode_feed_response` — a schema-aware wire-format decoder (no protobuf
    library needed) that turns a binary frame into a plain dict:
        {"type": int, "currentTs": int, "feeds": {instrument_key: {...}}}
    where each feed carries ltp/ltt/ltq/cp plus (in "full" mode) oi, iv, vtt
    and greeks.
  * `UpstoxFeed` — authorize -> connect (stdlib WebSocket client) -> subscribe
    -> stream; reconnects are handled by the caller loop.
  * `FeedStore` — keeps the latest tick per (symbol, strike, side) and can
    overlay them onto a full `OptionChain`, so the UI shows near-real-time OI
    while IV/greeks stay anchored to the REST snapshot.

Subscription wire format (from the official SDK): a JSON object
{"guid", "method": "sub", "data": {"mode": "full", "instrumentKeys": [...]}}
sent as a BINARY WebSocket frame.
"""

from __future__ import annotations

import json
import math
import struct
import threading
import time
import uuid

from trading_bot import config as cfg
from trading_bot.core.ws_client import WebSocketClient

# FeedResponse fields (MarketDataFeedV3.proto)
_FR_TYPE = 1          # Type (varint enum)
_FR_FEEDS = 2         # map<string, Feed>
_FR_CURRENT_TS = 3    # int64
# Feed fields
_F_LTPC = 1           # LTPC
_F_FULL = 2           # FullFeed
_F_FLWG = 3           # FirstLevelWithGreeks
# LTPC fields
_LTP = 1              # double
_LTT = 2              # int64
_LTQ = 3              # int64
_CP = 4               # double
# FirstLevelWithGreeks fields
_FLG_LTPC = 1
_FLG_VTT = 4          # int64
_FLG_OI = 5           # double
_FLG_IV = 6           # double
# FullFeed -> MarketFullFeed (oneof field 1)
_MFF = 1
# MarketFullFeed fields
_MFF_LTPC = 1
_MFF_VTT = 6          # int64
_MFF_OI = 7           # double
_MFF_IV = 8           # double
_MFF_ATP = 5          # double


# ---------------------------------------------------------------------------
# Protobuf wire helpers
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated varint")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def _skip_field(buf: bytes, pos: int, wire: int) -> int:
    if wire == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire == 1:
        return pos + 8
    if wire == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire == 5:
        return pos + 4
    raise ValueError(f"unsupported wire type {wire}")


# ---------------------------------------------------------------------------
# Feed decode (schema-aware)
# ---------------------------------------------------------------------------
def decode_feed_response(buf: bytes) -> dict:
    """Decode one protobuf FeedResponse into a plain dict (see module doc)."""
    out: dict = {"type": 0, "currentTs": 0, "feeds": {}, "marketInfo": None}
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 0x07
        if field == _FR_TYPE and wire == 0:
            out["type"], pos = _read_varint(buf, pos)
        elif field == _FR_CURRENT_TS and wire == 0:
            out["currentTs"], pos = _read_varint(buf, pos)
        elif field == _FR_FEEDS and wire == 2:
            length, pos = _read_varint(buf, pos)
            entry = buf[pos:pos + length]
            pos += length
            key, feed_dict = _decode_map_entry(entry)
            if key:
                out["feeds"][key] = feed_dict
        else:
            pos = _skip_field(buf, pos, wire)
    return out


def _decode_map_entry(buf: bytes) -> tuple[str, dict]:
    """map<string, Feed> entry: field 1 = key (string), field 2 = Feed msg."""
    key = ""
    feed_bytes = b""
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 0x07
        if wire == 2:
            length, pos = _read_varint(buf, pos)
            chunk = buf[pos:pos + length]
            pos += length
            if field == 1:
                key = chunk.decode("utf-8", "replace")
            elif field == 2:
                feed_bytes = chunk
        else:
            pos = _skip_field(buf, pos, wire)
    return key, _decode_feed(feed_bytes) if feed_bytes else {}


def _decode_feed(buf: bytes) -> dict:
    """Feed message -> {"ltp", "ltt", "ltq", "cp", "oi", "iv", "vtt"}."""
    out: dict = {}
    pos = 0
    ltpc = {}
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 0x07
        if field == _F_LTPC and wire == 2:
            length, pos = _read_varint(buf, pos)
            ltpc = _decode_ltpc(buf[pos:pos + length])
            pos += length
        elif field == _F_FLWG and wire == 2:
            length, pos = _read_varint(buf, pos)
            flg = _decode_flg(buf[pos:pos + length])
            out.update(flg)
            pos += length
        elif field == _F_FULL and wire == 2:
            length, pos = _read_varint(buf, pos)
            mff = _decode_full(buf[pos:pos + length])
            out.update(mff)
            pos += length
        else:
            pos = _skip_field(buf, pos, wire)
    out.update(ltpc)
    return out


def _decode_ltpc(buf: bytes) -> dict:
    out: dict = {}
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 0x07
        if field == _LTP and wire == 1:
            out["ltp"] = struct.unpack("<d", buf[pos:pos + 8])[0]
            pos += 8
        elif field == _LTT and wire == 0:
            out["ltt"], pos = _read_varint(buf, pos)
        elif field == _LTQ and wire == 0:
            out["ltq"], pos = _read_varint(buf, pos)
        elif field == _CP and wire == 1:
            out["cp"] = struct.unpack("<d", buf[pos:pos + 8])[0]
            pos += 8
        else:
            pos = _skip_field(buf, pos, wire)
    return out


def _decode_flg(buf: bytes) -> dict:
    """FirstLevelWithGreeks -> {ltp, ltt, ltq, cp, oi, iv, vtt}."""
    out: dict = {}
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 0x07
        if field == _FLG_LTPC and wire == 2:
            length, pos = _read_varint(buf, pos)
            out.update(_decode_ltpc(buf[pos:pos + length]))
            pos += length
        elif field == _FLG_OI and wire == 1:
            out["oi"] = struct.unpack("<d", buf[pos:pos + 8])[0]
            pos += 8
        elif field == _FLG_IV and wire == 1:
            out["iv"] = struct.unpack("<d", buf[pos:pos + 8])[0]
            pos += 8
        elif field == _FLG_VTT and wire == 0:
            out["vtt"], pos = _read_varint(buf, pos)
        else:
            pos = _skip_field(buf, pos, wire)
    return out


def _decode_full(buf: bytes) -> dict:
    """FullFeed -> MarketFullFeed -> {oi, iv, vtt, atp} (ltpc merged by caller)."""
    out: dict = {}
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 0x07
        if field == _MFF and wire == 2:
            length, pos = _read_varint(buf, pos)
            out.update(_decode_market_full(buf[pos:pos + length]))
            pos += length
        else:
            pos = _skip_field(buf, pos, wire)
    return out


def _decode_market_full(buf: bytes) -> dict:
    out: dict = {}
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field, wire = tag >> 3, tag & 0x07
        if field == _MFF_LTPC and wire == 2:
            length, pos = _read_varint(buf, pos)
            out.update(_decode_ltpc(buf[pos:pos + length]))
            pos += length
        elif field == _MFF_OI and wire == 1:
            out["oi"] = struct.unpack("<d", buf[pos:pos + 8])[0]
            pos += 8
        elif field == _MFF_IV and wire == 1:
            out["iv"] = struct.unpack("<d", buf[pos:pos + 8])[0]
            pos += 8
        elif field == _MFF_VTT and wire == 0:
            out["vtt"], pos = _read_varint(buf, pos)
        elif field == _MFF_ATP and wire == 1:
            out["atp"] = struct.unpack("<d", buf[pos:pos + 8])[0]
            pos += 8
        else:
            pos = _skip_field(buf, pos, wire)
    return out


# ---------------------------------------------------------------------------
# Feed client
# ---------------------------------------------------------------------------
class UpstoxFeed:
    """Connects to the V3 feed and yields decoded ticks.

    Usage:
        feed = UpstoxFeed(client)
        ws = feed.connect(instruments=["NSE_FO|...", ...], mode="full")
        for opcode, payload in ws:
            if opcode == WebSocketClient.BINARY:
                tick = decode_feed_response(payload)
                ...
    """

    def __init__(self, client) -> None:
        self.client = client

    def authorize(self) -> str:
        """wss:// URL for this session (single-use)."""
        data = self.client._request_json("GET", "/v3/feed/market-data-feed/authorize")
        return ((data.get("data") or {}).get("authorized_redirect_uri") or "").strip()

    def connect(self, instruments: list[str], mode: str = "full") -> WebSocketClient:
        if not instruments:
            raise ValueError("no instruments to subscribe")
        url = self.authorize()
        if not url.startswith("wss://"):
            # fallback: direct connect with the bearer header (SDK does this)
            url = "wss://api.upstox.com/v3/feed/market-data-feed"
        ws = WebSocketClient(url, headers={"Authorization": f"Bearer {self.client.access_token}"})
        ws.connect(timeout=cfg.HTTP_TIMEOUT)
        sub = json.dumps({
            "guid": str(uuid.uuid4()),
            "method": "sub",
            "data": {"mode": mode, "instrumentKeys": instruments},
        }).encode("utf-8")
        ws.send_binary(sub)
        return ws


# ---------------------------------------------------------------------------
# Live OI store + chain overlay
# ---------------------------------------------------------------------------
class FeedStore:
    """Latest feed tick per (symbol, strike, side), plus a baseline OI so the
    change-in-OI column stays meaningful intraday."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[tuple, dict] = {}   # (symbol, strike, side) -> tick
        self._baseline: dict[tuple, float] = {}
        self._instrument_map: dict[str, tuple] = {}  # key -> (symbol, strike, side)
        self.last_ts: float = 0.0
        self.connected: bool = False
        self.error: str | None = None
        self.instruments: int = 0

    # ------------------------------------------------------------ updates --
    def build_instrument_map(self, symbol: str, payload: dict) -> None:
        """Register every leg of a parsed option chain (instrument key -> (symbol,
        strike, side)) so incoming ticks can be routed. Also seeds the OI
        baseline from the REST snapshot."""
        import re
        for item in payload.get("data") or []:
            strike = float(item.get("strike_price") or 0)
            for side, key_name in (("CE", "call_options"), ("PE", "put_options")):
                leg = item.get(key_name)
                if not leg:
                    continue
                ikey = (leg.get("instrument_key") or "").strip()
                if not ikey:
                    continue
                self._instrument_map[ikey] = (symbol, strike, side)
                oi = float(((leg.get("market_data") or {}).get("oi")) or 0)
                self._baseline[(symbol, strike, side)] = oi

    def on_tick(self, feeds: dict[str, dict]) -> None:
        with self._lock:
            self.last_ts = time.time()
            for ikey, data in feeds.items():
                loc = self._instrument_map.get(ikey)
                if loc is None:
                    continue
                symbol, strike, side = loc
                oi = data.get("oi")
                # NaN / infinity / absurdly tiny values are decoder garbage,
                # never real OI — ignore them instead of poisoning the chain.
                if oi is None or not math.isfinite(float(oi)) or float(oi) <= 0:
                    continue
                base = self._baseline.get((symbol, strike, side), oi)
                ltp = data.get("ltp")
                iv = data.get("iv")
                self._rows[(symbol, strike, side)] = {
                    "oi": float(oi),
                    "cioi": float(oi) - float(base),
                    "ltp": ltp if ltp is None or math.isfinite(float(ltp)) else None,
                    "iv": iv if iv is None or math.isfinite(float(iv)) else None,
                    "volume": data.get("vtt"),
                    "ts": self.last_ts,
                }

    # ---------------------------------------------------------------- read --
    def snapshot(self, symbol: str, expiry: str) -> dict:
        """Rows for one symbol: {strike: {"ce": {...}, "pe": {...}}}."""
        out: dict = {}
        with self._lock:
            for (sym, strike, side), row in self._rows.items():
                if sym != symbol:
                    continue
                out.setdefault(strike, {})[side] = dict(row)
        return out

    def age_seconds(self) -> float | None:
        if not self.last_ts:
            return None
        return time.time() - self.last_ts

    def status(self) -> dict:
        return {
            "connected": self.connected,
            "error": self.error,
            "instruments": self.instruments,
            "age_seconds": self.age_seconds(),
        }

    # ------------------------------------------------------------ overlay --
    def apply(self, chain) -> tuple[bool, dict]:
        """Overlay live ticks onto an OptionChain. Returns (changed, info)."""
        rows = self.snapshot(chain.symbol, chain.expiry)
        if not rows:
            return False, {"live": False, "age_seconds": self.age_seconds()}
        changed = False
        for st in chain.strikes:
            live = rows.get(st.strike)
            if not live:
                continue
            for side, leg in (("CE", st.ce), ("PE", st.pe)):
                tick = live.get(side)
                if tick is None or leg is None:
                    continue
                if (tick.get("oi") is not None and math.isfinite(float(tick["oi"]))
                        and tick["oi"] > 0):
                    leg.oi = tick["oi"]
                    leg.cioi = tick.get("cioi", leg.cioi)
                    changed = True
                if (tick.get("ltp") is not None and math.isfinite(float(tick["ltp"]))):
                    leg.ltp = tick["ltp"]
                if (tick.get("iv") is not None and math.isfinite(float(tick["iv"]))):
                    leg.iv = tick["iv"]
                if (tick.get("volume") is not None and math.isfinite(float(tick["volume"]))):
                    leg.volume = tick["volume"]
        info = {"live": changed, "age_seconds": self.age_seconds()}
        return changed, info
