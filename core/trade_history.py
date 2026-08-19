"""Trade history — past and present, deduplicated.

The journal records a fresh entry on every signal refresh, so the same live
trade (same symbol, direction, strike, target, stop) can appear many times in
a row. ``summarize_trades`` collapses those into ONE trade per (date, symbol,
direction, strike, target, stop) so the Live Trade tab shows every distinct
trade once — past and present — instead of the same trade repeated.

Each collapsed row carries the first time it was seen, how many refreshes
were folded into it, and the latest resolved outcome (win / loss / expired /
still open), so the list doubles as the bot's memory of what it traded and
how each one worked out.

Pure standard library, deterministic.
"""

from __future__ import annotations


def _source_of(e: dict) -> str:
    """Return "live" or "backfill": explicit ``source`` key, else inferred
    from the self-test markers (``chain_used`` or synthetic T15:00:00 ts)."""
    s = e.get("source")
    if s in ("live", "backfill"):
        return s
    ts = str(e.get("ts") or "")
    if "chain_used" in e or ts.endswith("T15:00:00"):
        return "backfill"
    return "live"


def summarize_trades(entries: list[dict], max_rows: int = 60,
                     source: str | None = None) -> list[dict]:
    """Collapse journal entries into distinct trades, newest first.

    ``entries`` are journal rows (newest first is fine — grouping is by
    content, not order). Pass ``source="live"`` to show only live signals or
    ``source="backfill"`` to show only self-test training trades (the
    Learning tab). Returns up to ``max_rows`` rows:

      {entered_at, symbol, direction, strike, spot, target, stop, confidence,
       outcome, direction_win, status, refreshes, expiry, source}
    """
    groups: dict[tuple, dict] = {}
    for e in entries:
        src = _source_of(e)
        if source is not None and src != source:
            continue
        symbol = str(e.get("symbol") or "")
        direction = str(e.get("direction") or "")
        strike = e.get("strike")
        target = e.get("target")
        stop = e.get("stop")
        if not symbol or direction not in ("BUY CALL", "BUY PUT") or strike is None:
            continue
        key = (
            str(e.get("ts") or "")[:10],   # trade date
            symbol,
            direction,
            round(float(strike), 2),
            round(float(target), 2) if target is not None else None,
            round(float(stop), 2) if stop is not None else None,
        )
        g = groups.setdefault(key, {
            "entered_at": e.get("ts"),
            "last_seen_at": e.get("ts"),
            "symbol": symbol,
            "direction": direction,
            "strike": strike,
            "spot": e.get("spot"),
            "target": target,
            "stop": stop,
            "expiry": e.get("expiry"),
            "confidence": e.get("confidence"),
            "refreshes": 0,
            "outcome": None,
            "direction_win": None,
            "resolved_at": None,
            "source": src,
        })
        g["refreshes"] += 1
        ts = e.get("ts") or ""
        if ts and (g["entered_at"] is None or ts < g["entered_at"]):
            g["entered_at"] = ts
        if ts and (g["last_seen_at"] is None or ts > g["last_seen_at"]):
            g["last_seen_at"] = ts
        # Latest resolution wins: the most recent resolved state of the trade.
        resolved_at = e.get("resolved_at") or ""
        if e.get("outcome") is not None and (
                resolved_at and (g["resolved_at"] is None or resolved_at > g["resolved_at"])):
            g["outcome"] = e["outcome"]
            g["direction_win"] = e.get("direction_win")
            g["resolved_at"] = resolved_at

    rows = []
    for g in groups.values():
        outcome = g["outcome"]
        if outcome == "win":
            status = "win"
        elif outcome == "loss":
            status = "loss"
        elif outcome == "expired":
            status = "expired"
        else:
            status = "open"
        rows.append({
            "entered_at": g["entered_at"],
            "last_seen_at": g["last_seen_at"],
            "symbol": g["symbol"],
            "direction": g["direction"],
            "strike": g["strike"],
            "spot": g["spot"],
            "target": g["target"],
            "stop": g["stop"],
            "expiry": g["expiry"],
            "confidence": g["confidence"],
            "outcome": outcome,
            "direction_win": g["direction_win"],
            "resolved_at": g["resolved_at"],
            "status": status,
            "refreshes": g["refreshes"],
            "source": g.get("source", "live"),
        })
    rows.sort(key=lambda r: (r["entered_at"] or ""), reverse=True)
    return rows[:max_rows]
