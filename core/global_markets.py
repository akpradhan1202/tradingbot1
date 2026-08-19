"""Global-markets agent: turns US/global indicators into a NIFTY dashboard.

Reads the big five variables that drive Indian-market opening bias:

    🇺🇸 S&P 500     ^GSPC   — overnight US signal -> GIFT NIFTY -> opening bias
    🇺🇸 Nasdaq       ^IXIC   — tech-weighted US signal
    💵 USD/INR      INR=X   — rupee strength/weakness -> FII flow -> NIFTY
    🛢️ Brent        BZ=F    — India imports ~90% of crude: inflation/rupee/CAD
    🇺🇸 US 10Y       ^TNX    — yield -> USD -> EM liquidity/FII allocation

Each indicator is classified 🟢/🟡/🔴 for *NIFTY impact*, then combined into a
weighted verdict plus the causal chain the user described (crude up -> rupee
down -> FII selling -> NIFTY down).

Data comes from Yahoo's public chart API (no key needed). A fetcher can be
injected for tests. Everything is best-effort — a network failure degrades to
a NEUTRAL dashboard instead of breaking the UI.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone

from trading_bot import config as cfg

# India market hours (UTC+5:30)
IST = timezone(timedelta(hours=5, minutes=30))

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# Indicator catalogue
# ---------------------------------------------------------------------------
# Each entry: Yahoo symbol, display name, weight for the final verdict, and a
# short "why this matters for NIFTY" note.
INDICATORS = {
    "sp500": {
        "symbol": "^GSPC",
        "label": "🇺🇸 S&P 500",
        "weight": 1.0,
        "why": "US futures → Asian markets → GIFT NIFTY → Indian opening bias",
    },
    "nasdaq": {
        "symbol": "^IXIC",
        "label": "🇺🇸 Nasdaq",
        "weight": 0.5,
        "why": "tech-weighted US signal (overnight sentiment for growth names)",
    },
    "usd_inr": {
        "symbol": "INR=X",
        "label": "💵 USD/INR",
        "weight": 1.5,
        "why": "rupee ↓ → FII returns less attractive → selling pressure on NIFTY",
    },
    "brent": {
        "symbol": "BZ=F",
        "label": "🛢️ Brent Crude",
        "weight": 1.5,
        "why": "India imports ~90% of crude — hits inflation, rupee, OMCs, airlines",
    },
    "us10y": {
        "symbol": "^TNX",
        "label": "🇺🇸 US 10Y Yield",
        "weight": 1.0,
        "why": "yield ↑ → USD ↑ → FII money attracted to US assets → EM pressure",
    },
}

# Keys in display order (NIFTY row is appended by the server).
_ORDER = ["sp500", "nasdaq", "usd_inr", "brent", "us10y"]


# ---------------------------------------------------------------------------
# Fetching (Yahoo chart API, stdlib only)
# ---------------------------------------------------------------------------
def fetch_yahoo_series(symbol: str, range_days: str = "1mo") -> dict:
    """Return {price, prev_close, week_ago, day_chg_pct, week_chg_pct}.

    Raises on network/parse failure so callers can degrade gracefully.
    """
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           f"?interval=1d&range={range_days}")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=cfg.GLOBAL_MARKETS_TIMEOUT_SECONDS) as resp:  # noqa: E501
        data = json.load(resp)
    result = data["chart"]["result"][0]
    meta = result.get("meta", {})
    ts = result.get("timestamp") or []
    closes_raw = (result.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
    closes = [c for c in closes_raw if c is not None]
    if not closes:
        raise ValueError(f"no close series for {symbol}")
    price = float(closes[-1])
    prev_close = float(closes[-2]) if len(closes) >= 2 else None
    week_ago = float(closes[-6]) if len(closes) >= 6 else None
    day_chg = (price / prev_close - 1.0) * 100 if prev_close else None
    week_chg = (price / week_ago - 1.0) * 100 if week_ago else None
    # the session the last close belongs to, as a date in IST — for US
    # markets this is always the PREVIOUS day's session (US closes ~3:30 AM
    # IST, hours after the Indian close), so the UI can label it honestly.
    session = None
    if ts:
        # find the timestamp of the last bar whose close was not None
        for i in range(len(closes_raw) - 1, -1, -1):
            if i < len(ts) and closes_raw[i] is not None:
                try:
                    session = datetime.fromtimestamp(ts[i], IST).strftime("%Y-%m-%d")
                except (TypeError, OSError, ValueError):
                    session = None
                break
    return {
        "symbol": symbol,
        "name": meta.get("shortName") or symbol,
        "price": price,
        "prev_close": prev_close,
        "week_ago": week_ago,
        "day_chg_pct": day_chg,
        "week_chg_pct": week_chg,
        "session": session,
    }


# ---------------------------------------------------------------------------
# Classification — each returns (bias, impact_text) for NIFTY
# ---------------------------------------------------------------------------
def _cls_us_equity(q: dict, name: str) -> tuple:
    """Shared logic for S&P / Nasdaq: daily move drives the bias, the weekly
    trend adds nuance (user: 'weekly trend remains positive'). Every read is
    plain English about what it means FOR NIFTY."""
    day = q.get("day_chg_pct") or 0.0
    week = q.get("week_chg_pct") or 0.0
    if day >= 0.5:
        return ("🟢", f"Positive for NIFTY — {name} closed up {day:.1f}% overnight, "
                      f"so expect a firm opening for Indian markets")
    if day <= -0.5:
        if week >= 0.5:
            return ("🟡", f"Only mildly negative for NIFTY — {name} fell {day:.1f}% "
                          f"Friday, but the weekly trend is still positive, so expect "
                          f"a soft, not weak, open")
        return ("🔴", f"Negative for NIFTY — {name} closed down {day:.1f}% overnight, "
                      f"so expect a weak opening for Indian markets")
    if week >= 0.5:
        return ("🟡", f"Neutral for NIFTY — {name} was flat Friday inside a positive "
                      f"week, so no strong push either way at the open")
    return ("🟡", f"Neutral for NIFTY — {name} flat overnight, no US trigger "
                  f"either way")


def _cls_usd_inr(q: dict) -> tuple:
    price = q.get("price") or 0.0
    day = q.get("day_chg_pct") or 0.0
    if price >= cfg.GLOBAL_USDINR_DANGER:
        return ("🔴", f"Negative for NIFTY — the rupee at ₹{price:.2f} is above the "
                      f"₹{cfg.GLOBAL_USDINR_DANGER:.2f} danger line; a weaker rupee makes "
                      f"foreign money leave, pulling NIFTY down")
    if day >= 0.15:
        return ("🟡", f"Caution for NIFTY — the rupee is weakening (+{day:.2f}%). If it "
                      f"breaks ₹{cfg.GLOBAL_USDINR_DANGER:.2f}, expect FII selling pressure "
                      f"on NIFTY")
    if day <= -0.1:
        return ("🟢", f"Positive for NIFTY — the rupee is strengthening, so foreign "
                      f"investors are more willing to buy, supporting NIFTY")
    return ("🟡", f"Neutral for NIFTY — the rupee is steady at ₹{price:.2f}; watch "
                  f"₹{cfg.GLOBAL_USDINR_DANGER:.2f} — above it turns negative")


def _cls_brent(q: dict) -> tuple:
    price = q.get("price") or 0.0
    week = q.get("week_chg_pct") or 0.0
    if price >= cfg.GLOBAL_BRENT_HIGH:
        return ("🔴", f"Negative for NIFTY — crude at ${price:.2f} raises inflation, "
                      f"weakens the rupee, and hits oil-marketing, airline and "
                      f"chemical stocks")
    if week >= cfg.GLOBAL_BRENT_WEEK_RISE:
        return ("🔴", f"Negative for NIFTY — crude jumped {week:.1f}% this week, the "
                      f"biggest current headwind for Indian markets")
    if week <= -cfg.GLOBAL_BRENT_WEEK_RISE:
        return ("🟢", f"Positive for NIFTY — crude fell {week:.1f}% this week, easing "
                      f"inflation and rupee pressure")
    return ("🟡", f"Neutral for NIFTY — crude steady at ${price:.2f}, not pushing "
                  f"either way")


def _cls_us10y(q: dict) -> tuple:
    price = q.get("price") or 0.0
    day = q.get("day_chg_pct") or 0.0
    if price >= cfg.GLOBAL_YIELD_HIGH:
        return ("🔴", f"Negative for NIFTY — US 10Y at {price:.2f}% pulls foreign money "
                      f"to US assets instead of India, weakening emerging markets")
    if price <= cfg.GLOBAL_YIELD_LOW:
        return ("🟢", f"Positive for NIFTY — US 10Y at {price:.2f}% means cheap global "
                      f"money, and emerging markets like India benefit")
    if day >= 0.3:
        return ("🟡", f"Caution for NIFTY — yields are climbing (+{day:.2f}%) toward "
                      f"{cfg.GLOBAL_YIELD_HIGH:.1f}%; if they break it, expect money to "
                      f"leave Indian markets")
    return ("🟡", f"Neutral for NIFTY — yields at {price:.2f}% are elevated but steady, "
                  f"not adding pressure")


_CLASSIFIERS = {
    "sp500": lambda q: _cls_us_equity(q, "S&P 500"),
    "nasdaq": lambda q: _cls_us_equity(q, "Nasdaq"),
    "usd_inr": _cls_usd_inr,
    "brent": _cls_brent,
    "us10y": _cls_us10y,
}


# ---------------------------------------------------------------------------
# Dashboard build
# ---------------------------------------------------------------------------
def _fmt(q: dict) -> str:
    """Human-friendly current value."""
    price = q.get("price")
    if price is None:
        return "—"
    return f"{price:,.2f}"


def build_dashboard(fetcher=None, fetched_at: str | None = None) -> dict:
    """Fetch every indicator, classify it for NIFTY, and emit the dashboard.

    `fetcher` is injected for tests (defaults to fetch_yahoo_series). If a
    fetch fails, that row is kept with bias 🟡 and a note — the dashboard must
    never hard-fail because one feed is down.
    """
    fetcher = fetcher or fetch_yahoo_series
    rows: dict[str, dict] = {}
    failures: list[str] = []
    for key in _ORDER:
        info = INDICATORS[key]
        try:
            q = fetcher(info["symbol"])
            bias, impact = _CLASSIFIERS[key](q)
        except Exception as e:  # noqa: BLE001 — best-effort dashboard
            failures.append(info["label"])
            rows[key] = {
                "key": key, "label": info["label"], "symbol": info["symbol"],
                "price": None, "day_chg_pct": None, "week_chg_pct": None,
                "session": None,
                "bias": "🟡", "impact": f"feed unavailable ({type(e).__name__})",
                "why": info["why"], "weight": info["weight"],
            }
            continue
        rows[key] = {
            "key": key, "label": info["label"], "symbol": info["symbol"],
            "price": q.get("price"), "day_chg_pct": q.get("day_chg_pct"),
            "week_chg_pct": q.get("week_chg_pct"),
            "session": q.get("session"),
            "bias": bias, "impact": impact,
            "why": info["why"], "weight": info["weight"],
        }

    # Weighted verdict across the rows we actually have.
    score = 0.0
    max_pos = 0.0
    for key, row in rows.items():
        if row.get("price") is None:
            continue
        w = row.get("weight", 1.0)
        if row["bias"] == "🟢":
            score += w
        elif row["bias"] == "🔴":
            score -= w
        max_pos += w
    if max_pos <= 0:
        verdict = ("🟡", "Neutral", "Global feeds are unavailable right now, so no "
                                    "clear read on NIFTY's open.")
    else:
        ratio = score / max_pos  # -1..1
        if ratio >= 0.25:
            verdict = ("🟢", "Bullish", "Bottom line for NIFTY: expect a firm opening "
                                       "tomorrow — the US tape is supportive, the rupee "
                                       "is steady, and crude and yields are not pushing "
                                       "back.")
        elif ratio <= -0.25:
            verdict = ("🔴", "Cautious", "Bottom line for NIFTY: expect a cautious, "
                                        "flat-to-lower opening tomorrow. The US close "
                                        "was soft and crude is elevated, so the crude "
                                        "up → rupee down → FII-selling chain is the risk "
                                        "to watch.")
        else:
            verdict = ("🟡", "Neutral", "Bottom line for NIFTY: a mixed global tape "
                                       "means a near-flat open, with direction coming "
                                       "from domestic flows. Watch crude and the "
                                       "₹95.50 rupee level for the first move.")

    ordered = [rows[k] for k in _ORDER if k in rows]

    return {
        "ok": True,
        "fetched_at": fetched_at or datetime.now(IST).isoformat(timespec="seconds"),
        "verdict": {"bias": verdict[0], "label": verdict[1], "summary": verdict[2]},
        "rows": ordered,
        "chain": _narrative_chain(rows),
        "note": ("global indicators via Yahoo public chart API — US sessions "
                 "close after India, so the 🇺🇸/💵/🛢️ rows are ALWAYS the "
                 "previous day's session close (each row shows its session "
                 "date)") + (
                    f"; feeds down: {', '.join(failures)}" if failures else ""),
    }


def _narrative_chain(rows: dict) -> list[str]:
    """The causal chains from the user's playbook — but only the links the
    data actually shows. Each chain is stated as live only when every step is
    visible in today's numbers, otherwise it is framed as a watch item."""
    lines: list[str] = []
    brent = rows.get("brent", {})
    fx = rows.get("usd_inr", {})
    yld = rows.get("us10y", {})
    sp = rows.get("sp500", {})
    nq = rows.get("nasdaq", {})

    crude_red = brent.get("bias") == "🔴"
    fx_rising = fx.get("bias") == "🔴" or (
        fx.get("bias") == "🟡" and (fx.get("day_chg_pct") or 0.0) >= 0.15)
    fx_falling = fx.get("bias") == "🟢"
    yld_red = yld.get("bias") == "🔴"
    us_green = sp.get("bias") == "🟢" or nq.get("bias") == "🟢"

    if crude_red and fx_rising:
        # every link of the user's chain is visible in the numbers right now
        lines.append("🛢️ The crude → rupee → FII chain is LIVE: crude at "
                     f"${brent.get('price'):.2f} is pushing the rupee down "
                     f"(₹{fx.get('price'):.2f}), so FII selling pressure is "
                     "the real risk to NIFTY")
    elif crude_red and not fx_falling:
        # crude is up but the rupee has NOT moved yet — the chain is armed,
        # not fired; stating it as fact would be wrong
        brent_px = brent.get("price") or 0.0
        fx_px = fx.get("price") or 0.0
        lines.append(f"🛢️ Crude is elevated (${brent_px:.2f}) but the rupee "
                     f"is holding at ₹{fx_px:.2f} — the crude → rupee → FII "
                     "chain has NOT triggered yet; watch ₹95.50")
    elif crude_red:
        # rupee strengthening against elevated crude — the chain is broken
        lines.append("🛢️ Crude is up but the rupee is strengthening — the "
                     "crude → rupee → FII chain is broken for now, which "
                     "cushions NIFTY")
    if yld_red:
        lines.append("🇺🇸 US 10Y at {:.2f}% is pulling foreign money to US "
                     "assets — emerging-market pressure".format(
                         yld.get("price") or 0.0))
    if fx_falling:
        lines.append("💵 The rupee is strengthening — foreign investors more "
                     "willing to buy, supporting NIFTY")
    if us_green and not fx_rising:
        lines.append("🇺🇸 US futures ↑ → Asian markets ↑ → GIFT NIFTY ↑ → "
                     "positive opening bias")
    if not lines:
        lines.append("No single chain is dominant right now — the dashboard "
                     "reads as a balanced global tape.")
    return lines


class GlobalMarketsAgent:
    """Dashboard with a short TTL cache (best-effort)."""

    def __init__(self, ttl: int | None = None, fetcher=None) -> None:
        self._ttl = ttl if ttl is not None else cfg.GLOBAL_MARKETS_TTL_SECONDS
        self._fetcher = fetcher or fetch_yahoo_series
        self._cache: dict = {}
        self._lock = threading.Lock()

    def analyze(self) -> dict:
        with self._lock:
            now = time.time()
            hit = self._cache.get("global")
            if hit and now - hit[0] < self._ttl:
                return hit[1]
            try:
                out = build_dashboard(self._fetcher)
            except Exception as e:  # noqa: BLE001 — never break the UI
                out = {
                    "ok": False,
                    "fetched_at": datetime.now(IST).isoformat(timespec="seconds"),
                    "verdict": {"bias": "🟡", "label": "Neutral",
                                "summary": "global feeds unavailable"},
                    "rows": [], "chain": [],
                    "note": f"global markets feed unavailable right now ({type(e).__name__})",
                }
            self._cache["global"] = (now, out)
            return out


__all__ = ["GlobalMarketsAgent", "INDICATORS", "build_dashboard",
           "fetch_yahoo_series"]
