"""DeepSeek API client — OpenAI-compatible chat completions, stdlib only.

Used by the LLM-enhanced option-chain analysis agent. The rest of the engine
never depends on this module: when no DEEPSEEK_API_KEY is configured (or the
call fails), the agent falls back to its deterministic scoring, so the bot
keeps working exactly as before.

    from trading_bot.core.deepseek_client import DeepSeekClient
    client = DeepSeekClient()
    if client.available:
        verdict = client.analyze_chain(digest)
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

try:
    import config as cfg  # type: ignore  (script mode)
except ImportError:
    from .. import config as cfg  # type: ignore


class DeepSeekError(RuntimeError):
    pass


class DeepSeekClient:
    def __init__(self, api_key: str | None = None, model: str | None = None,
                 url: str | None = None) -> None:
        self.api_key = api_key if api_key is not None else cfg.DEEPSEEK_API_KEY
        self.model = model or cfg.DEEPSEEK_MODEL
        self.url = url or cfg.DEEPSEEK_URL

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    # ------------------------------------------------------------------ API --
    def chat(self, system: str, user: str) -> str:
        """Raw chat completion; returns the assistant's message text."""
        if not self.available:
            raise DeepSeekError("no DEEPSEEK_API_KEY configured")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": cfg.DEEPSEEK_TEMPERATURE,
            "max_tokens": cfg.DEEPSEEK_MAX_TOKENS,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=cfg.DEEPSEEK_TIMEOUT) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError,
                    KeyError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise DeepSeekError(f"DeepSeek call failed: {last_err}")

    def analyze_chain(self, digest: str) -> dict:
        """Ask DeepSeek to judge an option-chain digest. Returns a parsed
        verdict dict with keys: score, confidence, bias, summary, flags.

        Raises DeepSeekError on any failure — callers fall back gracefully.
        """
        system = (
            "You are a senior Indian equity derivatives analyst. You are given a "
            "compact digest of an index option chain (NIFTY / BANKNIFTY / SENSEX).\n"
            "Return STRICT JSON only, no prose, with exactly these keys:\n"
            '{"score": <float between -1 and 1, positive = bullish for the underlying '
            "(favours BUY CALL, negative favours BUY PUT)>, "
            '"confidence": <float 0..1>, "bias": <"bullish"|"bearish"|"neutral">, '
            '"summary": <one concise sentence>, '
            '"flags": [<short caution strings, e.g. about expensive IV or straddle build-up>]}\n'
            "Interpretation rules: put-call ratio (PCR) is CONTRARIAN (heavy put OI = "
            "crowded fear = mildly bullish; heavy call OI = crowded greed = bearish); "
            "price tends to gravitate toward max pain; a heavy put wall below spot is "
            "support, a heavy call wall above spot is resistance; very high implied "
            "volatility makes premium expensive for option buyers."
        )
        user = digest
        content = self.chat(system, user)
        return parse_llm_verdict(content)


# ---------------------------------------------------------------------------
# Digest + parsing helpers
# ---------------------------------------------------------------------------
def build_chain_digest(chain, metrics: dict) -> str:
    """Compact, token-efficient text digest of the chain + deterministic metrics."""
    lines = [
        f"Symbol: {chain.symbol}  Expiry: {chain.expiry}  Spot: {chain.spot:,.2f}",
        f"Strikes: {len(chain.strikes)}  interval: {chain.strike_interval():g}",
        f"Total OI -> CE: {chain.total_oi('CE'):,.0f}  PE: {chain.total_oi('PE'):,.0f}",
        f"Change in OI -> CE: {chain.total_cioi('CE'):+,.0f}  PE: {chain.total_cioi('PE'):+,.0f}",
    ]
    if metrics.get("pcr_oi") is not None:
        lines.append(
            f"PCR(OI) {metrics['pcr_oi']:.2f} | PCR(CIOI) {metrics.get('pcr_cioi', 0):.2f} | "
            f"max pain {metrics.get('max_pain', 0):,.0f} (spot {('above' if metrics.get('max_pain', 0) <= chain.spot else 'below')} max pain) | "
            f"ATM IV {metrics.get('atm_iv', 0)*100:.1f}%"
        )
    lines.append(
        f"Put wall {metrics.get('support_strike', 0):,.0f} (OI {metrics.get('support_oi', 0):,.0f}) | "
        f"Call wall {metrics.get('resistance_strike', 0):,.0f} (OI {metrics.get('resistance_oi', 0):,.0f})"
    )
    lines.append("Top strikes by total OI (strike, CE OI, CE CIOI, PE OI, PE CIOI, IV):")
    for leg_info in metrics.get("top_strikes", [])[:7]:
        lines.append(
            f"  {leg_info['strike']:,.0f}: CE {leg_info['ce_oi']:,.0f} ({leg_info['ce_cioi']:+,.0f}) | "
            f"PE {leg_info['pe_oi']:,.0f} ({leg_info['pe_cioi']:+,.0f}) | IV {leg_info['iv']*100:.1f}%"
        )
    return "\n".join(lines)


def parse_llm_verdict(content: str) -> dict:
    """Robustly extract a verdict dict from whatever the LLM returned.

    Handles code fences, leading prose and missing keys with safe defaults.
    """
    text = content.strip()
    # strip markdown fences if the model ignored response_format
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # find the first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = {}

    def num(key: str, default: float) -> float:
        v = data.get(key, default)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return default
        return v

    score = max(-1.0, min(1.0, num("score", 0.0)))
    confidence = max(0.0, min(1.0, num("confidence", 0.5)))
    bias = str(data.get("bias", "neutral")).lower()
    if bias not in ("bullish", "bearish", "neutral"):
        bias = "neutral"
    flags = data.get("flags", [])
    if not isinstance(flags, list):
        flags = [str(flags)] if flags else []
    flags = [str(f)[:120] for f in flags[:6]]
    summary = str(data.get("summary", "")).strip()
    return {"score": score, "confidence": confidence, "bias": bias,
            "summary": summary, "flags": flags}
