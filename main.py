#!/usr/bin/env python3
"""Option Signal Bot — CLI entry point.

Examples:
    python trading_bot/main.py                          # NIFTY, live (upstox)
    python trading_bot/main.py --symbol BANKNIFTY
    python trading_bot/main.py --symbol SENSEX
    python trading_bot/main.py --provider upstox        # live Upstox broker data
    python trading_bot/main.py --watch 300              # re-run every 5 min
    python trading_bot/main.py --json                   # machine-readable output

Run from the repository root:  python -m trading_bot.main   (same thing)
"""

from __future__ import annotations

import argparse
import json
import sys
import time

# Make `python trading_bot/main.py` work without installing the package.
if __package__ in (None, ""):
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading_bot import config as cfg
from trading_bot.core.models import Candle, OptionChain, OptionLeg, OptionStrike
from trading_bot.engine.signal_engine import SignalEngine, format_signal, LiveProvider, UpstoxProvider


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="option-signal-bot",
        description="Multi-agent option BUY signal generator for NIFTY / BANKNIFTY / SENSEX.",
    )
    p.add_argument("--symbol", default=cfg.DEFAULT_SYMBOL, type=str.upper,
                   help=f"Index symbol: {', '.join(cfg.SYMBOLS)} (default {cfg.DEFAULT_SYMBOL})")
    p.add_argument("--provider", choices=["upstox"], default="upstox",
                   help="Data source (Upstox broker API - set UPSTOX_ACCESS_TOKEN)")
    p.add_argument("--upstox-auth", action="store_true",
                   help="One-time Upstox OAuth setup: prints the login URL and exchanges "
                        "the returned code for tokens (needs UPSTOX_CLIENT_ID/SECRET)")
    p.add_argument("--save-upstox-token", metavar="TOKEN", default="",
                   help="Save an Upstox access token (from the developer console "
                        "'Generate' button) to the token file so restarts pick it up")
    p.add_argument("--save-upstox-refresh-token", metavar="TOKEN", default="",
                   help="Also store a refresh token alongside --save-upstox-token")
    p.add_argument("--upstox-token-file", metavar="PATH", default=None,
                   help="Where Upstox tokens are saved/loaded "
                        "(default ~/.option-signal-bot/upstox_tokens.json)")
    p.add_argument("--watch", type=int, default=0, metavar="SECONDS",
                   help="Re-run every N seconds until Ctrl+C (e.g. 300 = 5 min)")
    p.add_argument("--json", action="store_true", help="Emit JSON instead of the text report")
    p.add_argument("--quiet", action="store_true", help="Suppress warnings banner")
    p.add_argument("--deepseek", action="store_true",
                   help="Use DeepSeek LLM for option-chain analysis "
                        "(default: auto-enable when DEEPSEEK_API_KEY is set)")
    p.add_argument("--no-confidence-gate", action="store_true",
                   help="Emit BUY signals even below the minimum confidence - "
                        "for backtests/experiments")
    p.add_argument("--learning", action="store_true",
                   help="Also print the self-learning stats (prediction journal)")
    p.add_argument("--learning-file", metavar="PATH", default=None,
                   help="Prediction journal file (default ~/.option-signal-bot/learning.json; "
                        "empty disables learning)")
    p.add_argument("--self-test", action="store_true",
                   help="Walk-forward self-test: replay recent candles through the candle + "
                        "technical agents, score each prediction, and feed the outcomes "
                        "into the learning journal")
    p.add_argument("--intraday", action="store_true",
                   help="Self-test on intraday candles with same-day entry/exit "
                        "(default interval: " + cfg.INTRADAY_INTERVAL + ")")
    p.add_argument("--intraday-watch", type=int, default=0, metavar="SECONDS",
                   help="Auto-scan mode: re-analyse intraday candles every N seconds "
                        "(default 300 = 5 min) and print any trade with targets + "
                        "analysis. Requires Upstox. Combine with --interval to pick "
                        "the candle timeframe (e.g. 5minute).")
    p.add_argument("--target-points", type=float, default=None,
                   help="Intraday target in index points off entry "
                        "(default " + str(cfg.INTRADAY_TARGET_POINTS) + ")")
    p.add_argument("--stop-points", type=float, default=None,
                   help="Intraday stop in index points off entry "
                        "(default " + str(cfg.INTRADAY_STOP_POINTS) + ")")
    p.add_argument("--interval", metavar="KEY", default=None,
                   help="Candle interval for --intraday (e.g. 5minute, 15minute, "
                        "30minute). Default: " + cfg.INTRADAY_INTERVAL)
    return p.parse_args(argv)


def _journal(args: argparse.Namespace):
    from trading_bot.core.learning import PredictionJournal
    path = args.learning_file if args.learning_file is not None else cfg.LEARNING_FILE
    return PredictionJournal(path=path)


def _print_learning_stats(journal, symbol: str) -> None:
    s = journal.stats()
    if not s["enabled"]:
        print("\n  LEARNING: disabled (LEARNING_FILE empty)")
        return
    print("\n" + "=" * 62)
    print("  SELF-LEARNING (" + symbol + " journal)")
    print("=" * 62)
    wr = s["outcome_win_rate"]
    dr = s["direction_win_rate"]
    print(f"  Predictions: {s['total']}   resolved: {s['resolved']}")
    print(f"  Target/stop win rate: {wr*100:.0f}%  "
          f"({s['outcomes']['win']}W/{s['outcomes']['loss']}L/{s['outcomes']['expired']}X)")
    print(f"  Direction win rate:   {dr*100:.0f}%  ({s['direction_evaluated']} evaluated)")
    if s["agents"]:
        print("  Per-agent (directional):")
        for agent, d in s["agents"].items():
            print(f"    {agent:<24} {d['wins']}/{d['n']}  ({d['rate']*100:.0f}%)")
    if s["weights_active"]:
        print("  Learned agent weights: ACTIVE")
    if s["calibration_active"]:
        print("  Confidence calibration: ACTIVE")
    if not s["weights_active"] and not s["calibration_active"]:
        print("  Still learning - more resolved predictions needed.")


def _print_self_test(res: dict) -> None:
    print("\n" + "=" * 62)
    print("  SELF-TEST (walk-forward on historical candles)")
    print("=" * 62)
    if not res.get("ok"):
        print(f"  {res.get('reason', 'self-test failed')}")
        return
    print(f"  Candles: {res['candles']}   Predictions: {res['predictions']}"
          f"   Skipped (no edge): {res['skipped']}")
    wr = res.get("win_rate")
    dr = res.get("direction_win_rate")
    print(f"  Target/stop: {res['wins']}W {res['losses']}L {res['expired']}X"
          + (f"   win rate {wr*100:.0f}%" if wr is not None else ""))
    print(f"  Direction:   " + (f"win rate {dr*100:.0f}%" if dr is not None else "n/a"))
    cd = res.get("chain_days") or 0
    cp = res.get("chain_predictions") or 0
    if cd:
        print(f"  Option-chain replay: {cd} days, {cp} predictions with the "
              "full 4-agent ensemble (candles + technical + chain + sellers)")
    else:
        print("  Note: candle-only replay (candle pattern + TA agents); "
              "no historical option-chain OI available for this provider.")
    print(f"  Backfilled into journal: {res['backfilled']} predictions"
          + ("   -> learned weights ACTIVE" if res.get("weights_active") else ""))


def _run_intraday_self_test(args: argparse.Namespace, journal) -> None:
    """Fetch intraday candles and run the same-day walk-forward backtest."""
    from trading_bot.core.self_test import run_intraday_self_test
    from trading_bot.core.upstox_client import UpstoxClient, parse_candles
    from trading_bot.engine.signal_engine import UpstoxProvider

    interval = args.interval or cfg.INTRADAY_INTERVAL
    symbol = args.symbol.upper()
    client = UpstoxClient()
    # intraday history is limited (1 month for <=15-min, 1 quarter for >15-min),
    # so try progressively smaller date ranges until the API accepts one
    rows = None
    last_err = None
    for days in (60, 45, 30, 20, 12, 8, 4):
        try:
            rows = client.candles(symbol, days=days, interval=interval)
            if rows:
                break
        except Exception as e:  # noqa: BLE001
            last_err = e
            rows = None
    if not rows:
        print(f"error: could not fetch {interval} candles for {symbol}: {last_err}")
        return
    parsed = parse_candles(rows, days=1000)
    from trading_bot.core.models import Candle
    candles = [Candle(date=c["date"], open=c["open"], high=c["high"],
                      low=c["low"], close=c["close"], volume=c["volume"])
               for c in parsed]

    res = run_intraday_self_test(candles, symbol, journal, min_history=3,
                                 entry_candle=cfg.INTRADAY_MAX_ENTRY_CANDLE)

    print("\n" + "=" * 62)
    print(f"  INTRADAY SELF-TEST ({interval} candles, same-day entry/exit)")
    print("=" * 62)
    if not res.get("ok"):
        print(f"  {res.get('reason', 'intraday self-test failed')}")
        return
    print(f"  Days: {res['days']}   Predictions: {res['predictions']}"
          f"   Skipped: {res['skipped']}")
    wr = res.get("win_rate")
    dr = res.get("direction_win_rate")
    print(f"  Target/stop: {res['wins']}W {res['losses']}L {res['expired']}X"
          + (f"   win rate {wr*100:.0f}%" if wr is not None else ""))
    print(f"  Direction:   " + (f"win rate {dr*100:.0f}%" if dr is not None else "n/a"))
    print(f"  Withheld (confidence): {res['withheld_confidence']}   "
          f"(no edge): {res['withheld_no_edge']}")
    print(f"  Backfilled into journal: {res['backfilled']} predictions"
          + ("   -> learned weights ACTIVE" if res.get("weights_active") else ""))
    if args.learning:
        _print_learning_stats(journal, symbol)
    if res.get("calibration_active"):
        print("  -> confidence calibration ACTIVE")


def _fetch_intraday_candles(client, symbol: str, interval: str) -> list:
    """Fetch the longest intraday candle series the API will serve (newest last)."""
    from trading_bot.core.upstox_client import parse_candles
    rows = None
    last_err = None
    for days in (60, 45, 30, 20, 12, 8, 4):
        try:
            rows = client.candles(symbol, days=days, interval=interval)
            if rows:
                break
        except Exception as e:  # noqa: BLE001
            last_err = e
            rows = None
    if not rows:
        raise RuntimeError(f"could not fetch {interval} candles for {symbol}: {last_err}")
    parsed = parse_candles(rows, days=1000)
    return [Candle(date=c["date"], open=c["open"], high=c["high"],
                   low=c["low"], close=c["close"], volume=c["volume"])
            for c in parsed]


def _print_intraday_scan(scan: dict, symbol: str, interval: str, symbol_meta: dict) -> None:
    width = 72
    print("=" * width)
    print(f"  {symbol} - INTRADAY SCAN  ({interval} candles)  |  {scan.get('time', '')}")
    print("=" * width)
    print(f"  Spot: {scan.get('spot', 0):,.2f}   Score: {scan.get('score', 0):+.3f}"
          f"   Confidence: {scan.get('confidence', 0) * 100:.0f}%")
    print("-" * width)
    direction = scan.get("direction", "NO TRADE")
    print(f"  DIRECTION : {direction}")
    if direction == "NO TRADE":
        print(f"  NOTE      : {scan.get('withheld_reason', 'no signal')}")
    else:
        print(f"  STRIKE    : {scan.get('strike', 0):,.0f} (ATM)")
        print(f"  ENTRY     : {scan.get('entry', 0):,.2f}")
        print(f"  TARGET    : {scan.get('target', 0):,.2f}"
              f"   (+{scan.get('target_points', 0):.0f} pts)")
        print(f"  STOP      : {scan.get('stop', 0):,.2f}"
              f"   (-{scan.get('stop_points', 0):.0f} pts)")
        rr = scan.get('target_points', 0) / max(1.0, scan.get('stop_points', 1))
        print(f"  REWARD/RISK: {rr:.2f}")
    print("-" * width)
    for a in scan.get("analysis", []):
        print(f"  {a['agent']:<22} {a['bias']:<10} score {a['score']:+.3f}  {a['summary']}")
    meta = symbol_meta or {}
    if meta.get("lot_size"):
        pts = scan.get("target_points", 0)
        print(f"  Lot: {meta['lot_size']}  |  est. index move {pts:.0f} pts "
              f"= ~{pts * meta['lot_size'] / 100:,.0f} rs/point per lot")
    print()


def run_intraday_watch(args: argparse.Namespace) -> None:
    """Auto-scan mode: every N seconds re-analyse intraday candles and print
    any trade recommendation with targets + analysis. Requires Upstox."""
    from trading_bot.core.self_test import scan_intraday
    from trading_bot.core.upstox_client import UpstoxClient

    interval = args.interval or cfg.INTRADAY_INTERVAL
    symbol = args.symbol.upper()
    poll = args.intraday_watch if args.intraday_watch > 0 else cfg.POLL_DEFAULT_SECONDS
    client = UpstoxClient()
    meta = cfg.SYMBOLS.get(symbol, {})
    last_direction = None

    print(f"Intraday auto-scan started: {symbol} on {interval} candles, "
          f"every {poll}s. Press Ctrl+C to stop.\n")
    while True:
        try:
            candles = _fetch_intraday_candles(client, symbol, interval)
            if not candles:
                print(f"[{time.strftime('%H:%M:%S')}] no intraday candles available")
            else:
                scan = scan_intraday(candles, symbol,
                                     target_points=args.target_points,
                                     stop_points=args.stop_points)
                if scan.get("ok"):
                    _print_intraday_scan(scan, symbol, interval, meta)
                    last_direction = scan.get("direction")
                else:
                    print(f"[{time.strftime('%H:%M:%S')}] scan failed: "
                          f"{scan.get('reason', 'unknown')}")
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001 — keep polling on transient errors
            print(f"[{time.strftime('%H:%M:%S')}] error: {type(e).__name__}: {e}")
        print(f"\n--- next scan in {poll}s (Ctrl+C to stop) ---")
        time.sleep(poll)


# ---------------------------------------------------------------------------
# Previous chain persistence for --watch mode (enables trade rules premium/volume checks)
# ---------------------------------------------------------------------------
def _prev_chain_path(symbol: str) -> str:
    import os
    base = os.path.join(os.path.expanduser("~"), ".option-signal-bot", "prev_chains")
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, f"{symbol.lower()}_prev_chain.json")


def _save_prev_chain(chain: OptionChain) -> None:
    import json
    data = {
        "symbol": chain.symbol,
        "spot": chain.spot,
        "timestamp": chain.timestamp.isoformat(),
        "source": chain.source,
        "expiry": chain.expiry,
        "expiries": chain.expiries,
        "underlying_name": chain.underlying_name,
        "strikes": [
            {
                "strike": s.strike,
                "ce": {
                    "strike": s.ce.strike,
                    "side": s.ce.side,
                    "oi": s.ce.oi,
                    "cioi": s.ce.cioi,
                    "volume": s.ce.volume,
                    "ltp": s.ce.ltp,
                    "iv": s.ce.iv,
                    "bid": s.ce.bid,
                    "ask": s.ce.ask,
                } if s.ce else None,
                "pe": {
                    "strike": s.pe.strike,
                    "side": s.pe.side,
                    "oi": s.pe.oi,
                    "cioi": s.pe.cioi,
                    "volume": s.pe.volume,
                    "ltp": s.pe.ltp,
                    "iv": s.pe.iv,
                    "bid": s.pe.bid,
                    "ask": s.pe.ask,
                } if s.pe else None,
            }
            for s in chain.strikes
        ],
    }
    path = _prev_chain_path(chain.symbol)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except OSError:
        pass


def _load_prev_chain(symbol: str) -> OptionChain | None:
    import json
    path = _prev_chain_path(symbol)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        strikes = []
        for sd in data["strikes"]:
            ce = OptionLeg(**sd["ce"]) if sd.get("ce") else None
            pe = OptionLeg(**sd["pe"]) if sd.get("pe") else None
            strikes.append(OptionStrike(strike=sd["strike"], ce=ce, pe=pe))
        from datetime import datetime
        return OptionChain(
            symbol=data["symbol"],
            spot=data["spot"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            source=data["source"],
            expiries=data["expiries"],
            expiry=data["expiry"],
            strikes=strikes,
            underlying_name=data["underlying_name"],
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_once(args: argparse.Namespace) -> None:
    journal = _journal(args)
    if args.self_test:
        if args.intraday:
            _run_intraday_self_test(args, journal)
            return
        from trading_bot.core.self_test import run_self_test
        chains = None
        if args.provider == "upstox":
            # long-window daily candles (SELF_TEST_HISTORY_DAYS) so the replay
            # walks through both up and down regimes - the put side gets a real
            # resolved track record, not just the calls an uptrend produces.
            from trading_bot.core.upstox_client import UpstoxClient, parse_candles
            client = UpstoxClient()
            if not client.available:
                print("error: no Upstox token - set UPSTOX_ACCESS_TOKEN")
                return
            try:
                rows = client.candles(args.symbol, days=cfg.SELF_TEST_HISTORY_DAYS)
                candles = [Candle(date=c["date"], open=c["open"], high=c["high"],
                                  low=c["low"], close=c["close"], volume=c["volume"])
                           for c in parse_candles(rows, cfg.SELF_TEST_HISTORY_DAYS)]
                try:
                    from trading_bot.core.history import build_chain_history
                    chains = build_chain_history(UpstoxClient(), args.symbol)
                except Exception as e:  # noqa: BLE001
                    print(f"  (chain history unavailable, running candle-only: "
                          f"{str(e)[:120]})")
            except Exception as e:  # noqa: BLE001
                print(f"error: could not fetch candles for {args.symbol}: {e}")
                return
        else:
            engine = SignalEngine(provider_flag=args.provider, journal=journal)
            try:
                candles, _ = engine.provider.fetch_candles(args.symbol)
            except Exception as e:  # noqa: BLE001
                print(f"error: could not fetch candles for {args.symbol}: {e}")
                return
        # mode="legacy" = candle-only backfill replay (static blend + ATR
        # targets, no confidence gate) so the walk-forward emits a signal on
        # nearly every day across BOTH regimes and both the call and put sides
        # accumulate a real resolved track record. Chain-covered days still
        # blend the option-chain agents' scores into the entries.
        _print_self_test(run_self_test(candles, args.symbol, journal,
                                       chains=chains, mode="legacy"))
        if args.learning:
            _print_learning_stats(journal, args.symbol)
        return
    engine = SignalEngine(provider_flag=args.provider,
                          llm=True if args.deepseek else "auto",
                          require_confidence=not args.no_confidence_gate,
                          journal=journal)
    # Load previous chain for trade-rules premium/volume change checks
    prev_chain = _load_prev_chain(args.symbol)
    sig = engine.run(args.symbol, prev_chain=prev_chain)
    # Save current chain as prev_chain for next run (enables trade rules in --watch mode)
    bar_chain = None
    try:
        if isinstance(engine.provider, UpstoxProvider):
            fresh_provider = UpstoxProvider(refresh=True)
        elif isinstance(engine.provider, LiveProvider):
            fresh_provider = LiveProvider(force=engine.provider.force, refresh=True)
        else:
            fresh_provider = None
        if fresh_provider:
            bar_chain, _, _ = fresh_provider.fetch_market(args.symbol)
            _save_prev_chain(bar_chain)
    except Exception:
        pass
    meta = cfg.SYMBOLS.get(sig.symbol, {})
    if args.json:
        out = sig.to_dict()
        out["symbol_meta"] = meta
        print(json.dumps(out, indent=2))
    else:
        print(format_signal(sig, meta, chain=bar_chain))
    if args.learning:
        _print_learning_stats(journal, sig.symbol)


_OAUTH_CALLBACK_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>Option Signal Bot - Upstox</title></head>
<body style="font-family:system-ui,sans-serif;text-align:center;padding-top:3rem">
<h2>&#x2705; Logged in!</h2>
<p>Your Upstox tokens were captured - you can close this tab
and go back to the terminal.</p>
</body></html>"""


def _capture_oauth_code(client, timeout: int = 300) -> str:
    """Open the Upstox login in the browser and capture the redirect code via a
    tiny local callback server on the redirect URI's port.

    Returns the code, or "" when the redirect URI isn't localhost, the port is
    busy, or the user doesn't finish within `timeout` seconds (the caller then
    falls back to manual paste). Pure standard library.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse
    import secrets
    import threading
    import webbrowser

    uri = urlparse(cfg.UPSTOX_REDIRECT_URI)
    if uri.hostname not in ("127.0.0.1", "localhost", "::1") or not uri.port:
        return ""

    state = secrets.token_urlsafe(12)
    auth_url = client.authorize_url(state=state)
    captured: dict = {}

    class _Callback(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            qs = parse_qs(urlparse(self.path).query)
            if (qs.get("state") or [""])[0] == state:
                captured["code"] = (qs.get("code") or [""])[0]
            body = _OAUTH_CALLBACK_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args) -> None:  # quiet
            pass

    try:
        srv = ThreadingHTTPServer((uri.hostname, uri.port), _Callback)
    except OSError:
        return ""  # port busy -> manual paste

    print(f"  Listening for the redirect at {cfg.UPSTOX_REDIRECT_URI}")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        opened = webbrowser.open(auth_url)
        if opened:
            print("  Opened the Upstox login in your browser.")
        else:
            print("  Could not open a browser automatically - open this URL:\n")
            print("   " + auth_url)
        print("\n  Waiting for you to log in (up to 5 minutes)...")
        deadline = time.time() + timeout
        while time.time() < deadline:
            if captured.get("code"):
                return captured["code"]
            time.sleep(0.5)
        print("  Timed out waiting for the login redirect.")
        return ""
    finally:
        srv.shutdown()
        srv.server_close()


def upstox_auth() -> int:
    """One-time OAuth setup: open the Upstox login in the browser, capture the
    redirect code automatically (localhost redirect URI), exchange it for
    tokens and save them. Falls back to manual code paste."""
    from trading_bot.core.upstox_client import UpstoxClient
    if not (cfg.UPSTOX_CLIENT_ID and cfg.UPSTOX_CLIENT_SECRET):
        print("Set UPSTOX_CLIENT_ID and UPSTOX_CLIENT_SECRET first (Upstox developer "
              "console -> your app).", file=sys.stderr)
        return 1
    client = UpstoxClient()
    print("\nUpstox OAuth setup - a browser tab will open with the Upstox login.\n")

    code = _capture_oauth_code(client)
    if code:
        print("  [OK] Authorization code captured from the redirect.")
    else:
        print("  Could not auto-capture the code (or it timed out) - paste it manually.")
        print("  If no tab opened, open this URL and log in with your Upstox account:\n")
        print("   " + client.authorize_url())
        print("\n  After login you'll be redirected to " + cfg.UPSTOX_REDIRECT_URI + "?code=...")
        print("  Copy the `code` value from the address bar and paste it below.\n")
        code = input("Authorization code: ").strip()
    if not code:
        print("No code entered - aborting.", file=sys.stderr)
        return 1
    data = client.exchange_code(code)
    saved = client.save_tokens()
    print("\nTokens received and saved.")
    if saved:
        print(f"  token file: {saved}")
    print("  (For a quick env-only setup you can also export:")
    print(f"   UPSTOX_ACCESS_TOKEN={data.get('access_token', '')}")
    print(f"   UPSTOX_REFRESH_TOKEN={data.get('refresh_token', '')})")
    print("\nThe client auto-refreshes the access token via the refresh token,")
    print("and re-loads the file on every restart - no re-pasting needed.")
    return 0


def upstox_save_token(args: argparse.Namespace) -> int:
    """Store a token from the Upstox developer console into the token file."""
    from trading_bot.core.upstox_client import UpstoxClient
    if args.upstox_token_file:
        import os as _os
        cfg.UPSTOX_TOKEN_FILE = _os.path.abspath(args.upstox_token_file)
    if not args.save_upstox_token:
        print("Nothing to save - pass --save-upstox-token <TOKEN>.", file=sys.stderr)
        return 1
    client = UpstoxClient()
    path = client.save_tokens(access_token=args.save_upstox_token,
                              refresh_token=args.save_upstox_refresh_token
                              or cfg.UPSTOX_REFRESH_TOKEN)
    if not path:
        print("Could not write the token file.", file=sys.stderr)
        return 1
    print(f"Saved Upstox token to: {path}")
    print("The server and CLI auto-load it on start; with a refresh token the")
    print("access token is renewed automatically when it expires.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.save_upstox_token:
            return upstox_save_token(args)
        if args.upstox_auth:
            return upstox_auth()
        if args.intraday_watch > 0:
            run_intraday_watch(args)
        elif args.watch > 0:
            while True:
                run_once(args)
                print(f"\n--- next run in {args.watch}s (Ctrl+C to stop) ---")
                time.sleep(args.watch)
        else:
            run_once(args)
    except KeyboardInterrupt:
        print("\nstopped.")
    except Exception as e:  # surface any provider/parse error cleanly
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
