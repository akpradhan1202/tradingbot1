# Option Signal Bot 🎯

A multi-agent **option BUY signal generator** for **NIFTY**, **BANKNIFTY** and
**SENSEX** index options. It pulls the live option chain and index candles,
runs five independent analysis agents, and combines their votes into one
actionable call: **BUY CALL / BUY PUT / NO TRADE**, with a suggested strike,
expiry and confidence level.

> ⚠️ **Educational tool only — not investment advice.** Options can expire
> worthless. Never trade on this without your own research.

---

## Quick start

Zero dependencies — Python 3.10+ standard library only.

```bash
# Live data only — NIFTY via NSE (auto picks NSE/BSE by symbol)
python trading_bot/main.py

# Live Upstox broker data (set UPSTOX_ACCESS_TOKEN first — see below)
python trading_bot/main.py --provider upstox

# Other symbols
python trading_bot/main.py --symbol BANKNIFTY
python trading_bot/main.py --symbol SENSEX

# Machine-readable output
python trading_bot/main.py --json

# Re-run every 5 minutes (e.g. intraday monitoring)
python trading_bot/main.py --watch 300
```

> **No simulated data.** If a live fetch fails the bot fails loudly with an
error — it never substitutes mock candles or chains.

Run it as a module too: `python -m trading_bot.main` (same thing).

## Test UI (React)

A single-file React UI (`ui/index.html`, React 18 + Babel via CDN — no build
step, no Node needed) is served by a tiny stdlib HTTP server:

```bash
python trading_bot/server.py          # http://localhost:8000
```

Open http://localhost:8000 — there are no manual controls. The UI has three
market tabs — **NIFTY, SENSEX, FINNIFTY** — and on load it **auto-loads all
three in parallel**, keeping them fresh from the server cache every minute;
the background agent on the server refreshes live data every 5 min. Click a
tab to see that market's full agent breakdown (Option Chain, signals, AI
analysis and the 5-min forecast work for every tab). Upstox is the only data
source (no data-source dropdown — set the token once and the bot uses it
everywhere):

* direction badge (BUY CALL / BUY PUT / NO TRADE), composite score meter, confidence
* per-agent cards with score, bias and summary
* rationale, warnings and risk flags
* a live **Indian market clock** in the header (IST + NSE open/closed, 9:15–15:30
  Mon–Fri) and a **data badge** — `● LIVE · upstox` when data is live, `◐ DEMO
  data` when running on fixtures; prediction timestamps are labeled IST

API (useful for scripting or a future app):

```bash
curl -X POST localhost:8000/api/signal \
  -H 'Content-Type: application/json' \
  -d '{"symbol":"NIFTY","provider":"upstox"}'
curl localhost:8000/api/meta
curl localhost:8000/api/stocks/breakouts   # breakout scan of STOCK_SYMBOLS
```

The React app is intentionally dependency-free (CDN React + Babel standalone)
so `server.py` remains the only thing to run. If you later want a real build
step, the same API works unchanged from any frontend.

### Background data agent (every 5 minutes)

The API server runs a background agent that every `--poll` seconds (default
300 = 5 minutes) refreshes live market data for every symbol into a shared
TTL cache **and retrains the live learner** (fetches fresh training candles,
resolves past forecasts, refits, predicts) — so signals and the next-candle
forecast stay current even when nobody is looking at the UI:

```bash
python trading_bot/server.py --poll 300    # default; refresh + retrain every 5 min
python trading_bot/server.py --no-poll     # disable the background agent
```

**Upstox is the only data source** — the bot never falls back to NSE/BSE or
simulated data. `--provider` accepts only `upstox` (the default).

`GET /api/status` reports each symbol's cache age and source, and the signal
JSON includes `data_cache` (age + source) so the UI can show *"cached · 2m ago
· upstox"* (or `cached` when serving the last-good snapshot during an Upstox
block). The CLI equivalent is `python trading_bot/main.py --watch 300`

An explicit refresh bypasses the TTL cache (still writing the fresh data back
into it): `POST /api/signal` with body `{"refresh": true}` or
`GET /api/chain?...&refresh=1`. The UI's **Auto Refresh** control uses this on
every tick, so the displayed signal is always a fresh live fetch — the
"cached · Xs ago" age resets with each refresh.
(re-run every 5 minutes).

## The six agents

| # | Agent | What it does |
|---|-------|--------------|
| 1 | **Option Chain Data** (`option_chain_agent.py`) | Fetches & validates the option chain (strikes, OI, volume, IV, expiries). Pure data-quality gate — no directional vote. |
| 2 | **Candle Pattern** (`candle_pattern_agent.py`) | Detects engulfing, hammer, shooting star, doji, morning/evening star, marubozu, piercing line, dark cloud cover on recent candles, recency-weighted. |
| 3 | **Option Chain Analysis** (`option_chain_analyzer.py`) | Put-Call Ratio (contrarian), **Max Pain** (price gravity), **OI walls** (put support / call resistance), IV level and **Greeks** (net delta / gamma balance / gamma flip). |
| 4 | **Technical Analysis** (`technical_analysis_agent.py`) | EMA trend alignment, RSI(14), MACD, Bollinger squeeze (cheap premium / breakout setups), 5d & 20d momentum, ATR. |
| 5 | **Option Seller Position** (`option_seller_agent.py`) | Uses change-in-OI as a proxy for **option writing**: net CE/PE flow, writer walls (upside cap / downside floor) and straddle build-up (rangebound warning). |
| 6 | **Intraday Momentum** (`intraday_momentum_agent.py`) | The **fast input** — and the point of the bot: it fires on a move as it STARTS, not after it finishes. It scores the LIVE 5-minute session from the freshest price (the appended live quote, refreshed ~30-45s): a completed move vs the 5-min ATR (full credit at 1.0 ATR, not 1.5), an **early breakout of the last hour's range** (so a fresh poke above today's consolidation reads instantly even while the day sits inside yesterday's range), the previous session's high/low, last-bars consistency and volume confirmation. Drops out cleanly (no vote) when 5-minute candles are unavailable. |

## How a signal is produced

1. A **provider** assembles the `MarketContext` (option chain + daily candles +
   spot + 5-minute candles).
2. Each agent returns a directional score in **[-1, +1]** plus a confidence.
3. The **signal engine** (see below) takes the weighted vote — the intraday
   momentum read carries the largest single weight on purpose:

```
candle pattern         10%   option chain analysis   20%
technical analysis     20%   option seller position  20%
intraday momentum      30%
```

4. Decision thresholds (from `config.py`):

```
composite score >= +0.20  ->  BUY CALL   (suggested strike: ATM)
composite score <= -0.20  ->  BUY PUT    (suggested strike: ATM)
otherwise                 ->  NO TRADE
```

5. **Confidence — one formula everywhere.** The composite and each of the
   four per-type signals (Technical / Option Chain / Price Action / Momentum)
   compute confidence with the same `_confidence()` model:

   ```
   confidence = score strength x agreement x agents' own confidence
   strength   = 0.25 + |score| * 1.15        (a weak score can't be confident)
   agreement  = 0.75 + 0.25 * (1 - stdev of contributing scores)
   agent conf = mean of the contributing agents' self-assessed confidence
   ```

   The **composite confidence is the edge-weighted blend of the four
   sub-signal confidences** (weights = |sub score|), so the headline number
   always sits between the weakest and strongest sub-signal and can never
   contradict them. IV premium-cost warnings penalize the option-chain read
   before the blend.

6. **50% confidence gate** — a directional BUY CALL / BUY PUT is only emitted
   when confidence >= `MIN_SIGNAL_CONFIDENCE` (0.50). Below that, the signal
   is downgraded to **NO TRADE** with the reason attached (`withheld_reason`),
   e.g. *"BUY CALL suggested by score +0.719 but confidence is only 45% (< 50%
   minimum) - signal withheld"*. Use `--no-confidence-gate` only for backtests.

All weights, thresholds, IV limits and symbol tables live in one file:
[`config.py`](config.py).

## Live trade plan

Every directional signal also builds a **live trade plan** (`core/trade_plan.py`,
CLI **LIVE TRADE PLAN** section, API `trade_plan` key, UI **Live Trade** tab):

* **Entry** — the ATM strike and its real quoted premium (bid/ask when the
  provider supplies it).
* **Target** — the next OI wall in the trade's direction (the call wall above
  for BUY CALL, the put wall below for BUY PUT), purely data-driven: its
  exact distance from spot, with **no minimum point floor** (one strike step
  only when no wall exists in that direction); the option is re-priced there
  with Black-76 so delta/gamma are baked into the estimated target premium.
* **Stop loss** — a *structural* stop at the option-seller stop-loss zone
  (break of the put wall for calls, the call wall for puts) plus a hard
  *premium* stop (default max `PREMIUM_STOP_LOSS_PCT` 35% premium loss); the
  effective stop is the tighter of the two in premium terms, so the risk /
  reward is always quoted off the real entry.
* **Greeks** — the leg's delta / gamma / theta / vega (Black-76 from the
  leg's IV) plus chain-level net delta (writer view), gamma flip strike and
  ATM IV.
* **Seller positioning** — put/call walls, net writer flow (CE vs PE
  change-in-OI) and the seller stop-loss map (defense zone, SL trigger, hard
  SL) from `build_seller_sl_map()`.
* **Decision** — composite score, confidence and which of the three
  sub-signals (technical / option chain / price action) agree.

When the composite is NO TRADE the plan is returned **inactive** with the
reason, so the API/UI always have a well-formed object.

## Buy rules checklist

Before any buy, the bot evaluates the explicit trading rules
(`core/trade_rules.py`) — shown as **BUY RULES** in the CLI, `trade_rules` in
API JSON, and a checklist card on the **Live Trade** tab.

**CE BUY — needs at least 3 of these 5:**

1. NIFTY above resistance (broke the major call wall)
2. CE OI decreasing (call writers are covering)
3. CE premium increasing (vs the previous snapshot)
4. Volume increasing (vs the previous snapshot)
5. Resistance retest successful (broke out, pulled back, held)

**PE BUY — needs at least 3 of these 5:**

1. NIFTY below support (broke the major put wall)
2. PE OI decreasing (put writers are covering)
3. PE premium increasing
4. Volume increasing
5. Support retest failed (broke down, pulled back, rejected)

**Five situations where the bot does NOT buy (hard blocks):**

1. NIFTY in the middle of the range (no breakout on either side)
2. Option premium already exploded ~30%+ in the last few minutes
3. Breakout happens but OI keeps increasing against you (unconfirmed)
4. Very far OTM option (more than 3 strike intervals from spot)
5. Major event/news candle without confirmation (2.5x range / 4x volume spike)

The premium/volume checks compare against the **previous snapshot**, which the
server keeps automatically in its cache (`DataCache.prev`); on the first run
or in the CLI they are shown as N/A (counted as not passed, so the "3 of 5"
bar stays honest). The checklist is evaluated for the would-be direction even
when the confidence gate withholds the trade, so you always see it.

## Self-learning (prediction journal)

The bot can't retrain the DeepSeek model, but it **learns from its own track
record** (`core/learning.py`). Every directional signal — including would-be
trades withheld by the confidence gate — is appended to a JSON journal at
`~/.option-signal-bot/learning.json` (`LEARNING_FILE` env var to move/disable).

On every later run the journal **re-scores each prediction against the candles
that followed it**: did spot hit the plan's target before its stop (win), hit
the stop first (loss), or pass the expiry unresolved (expired)? It also records
a directional verdict (did the market move the way the score pointed?).

From the resolved history the engine learns two things:

* **Learned agent weights** — agents whose scores called the direction right
  get up to 1.5x their default weight, chronic losers drop to 0.5x, blended
  with the static `AGENT_WEIGHTS` (`LEARNING_WEIGHT_BLEND`, default 0.5).
* **Confidence calibration** — confidence is pulled toward the realized win
  rate of its 10%-bucket (Bayesian shrink that strengthens with sample count),
  so over-confident signals get toned down and under-confident ones lifted.

**Calls and puts learn separately.** A journal entry's agent scores are
directional (positive = bullish), so the sign test for "was this agent right"
was historically correct only for BUY CALL — put outcomes were being scored
backwards, which made the learned blend effectively call-only. That test is
now direction-aware (`_agent_right`): for a BUY PUT the correct call is a
negative score. On top of that, `learned_weights(direction)` and
`calibration(confidence, direction)` both accept a direction and filter the
track record to that side, and the engine runs a two-pass vote — the combined
blend picks the direction, then the side-specific blend (calls or puts) final-
izes the score and derives the final direction — and calibrates confidence
against that side's own bucket. The UI's Learning tab shows a per-direction
breakdown (predictions / win rates / whether that side's weights + calibration
are active), so a call-heavy uptrend never hides (or distorts) put learning.

Activation thresholds (config.py): learned weights need 10 resolved
predictions combined (5 per direction via `LEARNING_MIN_DIR_SAMPLES`);
calibration needs 5 resolved entries in a (direction-scoped) confidence
bucket. See the progress at `GET /api/learning`, the CLI `--learning` flag,
or the UI's **Learning** tab (win rates, per-direction cards, per-agent
accuracy, recent predictions).

### Self-test (walk-forward on past data)

`python trading_bot/main.py --provider upstox --self-test` (or the
**▶ Run self-test on past data** button in the Learning tab) replays up to
`SELF_TEST_HISTORY_DAYS` (365 = a full year) of daily candles through the
candle-pattern + technical agents exactly as they would have run each day —
data up to T for the read, candles after T for the target/stop outcome — and
backfills the resolved predictions into the journal with `journal.backfill()`.
It runs the candle-only backfill replay (static agent blend, ATR-based
targets, no 50% confidence gate), so it emits a signal on nearly every
walk-forward day across BOTH up and down regimes — that is what grows the BUY
PUT side (and the CALL side) into a real, resolved track record instead of a
dozen gated signals. Days with a rebuilt historical option chain still blend
the chain agents' scores into the entry. Re-running it is idempotent:
`backfill()` skips predictions already in the journal (matched by timestamp +
direction + strike), so re-running with a longer window only adds the
previously-uncovered older days. Learned weights and calibration activate
immediately from the backfilled outcomes.

**Candle ordering guarantee:** all feeds (Upstox, NSE, BSE) are normalised to
chronological order — oldest first, `candles[-1]` is always the most recent
bar — because Upstox returns candles newest-first and every consumer (agents,
self-test walk-forward) relies on the oldest-first convention.

### Live self-learning model (next-candle forecast)

On top of the journal, the server runs a small **online model**
(`core/live_learner.py`) that trains itself on every auto-refresh and predicts
the **next candle**:

* Every `POST /api/signal` (the UI's **Auto Refresh** tick) feeds the freshest
  candles to the learner — **5-minute** candles when the provider is Upstox,
  **daily** candles otherwise (labeled `1 day` in the UI). Both are
  TTL-cached (~45s) so the 2s live refresh doesn't hammer the API.
* It trains on **up to a full year of history** (`LIVE_LEARNER_HISTORY_DAYS`,
  default 365 calendar days): the learner asks its data source for the long
  window and keeps up to `LIVE_LEARNER_MAX_HISTORY` bars per (symbol,
  interval). The fits are **recency-weighted** (a sample `LIVE_LEARNER_RECENCY_HALF_LIFE_DAYS`
  trading days old counts half as much as today's), so the model adapts to the
  current regime while still using the whole window.
* Each refresh it merges the fresh bars, **resolves its own last forecast**
  against the first candle that actually followed it (was the direction right?
  how many points off?), then **refits two tiny stdlib models** — a ridge
  regression for the expected points move and a logistic regression for the
  probability the next candle closes up. The reported probability is then
  **calibrated from the training data itself** (pulled toward the realized
  up-rate of its probability bin).
* **It learns from its prediction errors.** The resolved track record feeds
  two corrections back into the next forecast: a **magnitude scale** — if the
  bot systematically overshoots/undershoots the actual move, the predicted
  points are scaled toward the realized `|move| / |predicted|` ratio (a
  `🎯 learned scale` chip appears on the card) — and a **direction shrink**
  when the win rate is below chance over 15+ resolved forecasts (card marked
  **⚖ calibrated**).
* **Efficient by design:** a 6-month refit takes well under a second, and if
  no new bar has appeared (and the live bar hasn't moved) the refresh reuses
  the fitted model instead of refitting — so the 2s auto-refresh stays snappy.
* State (history, model weights, calibration table, track record) persists to
  `~/.option-signal-bot/live_learner.json` (`LIVE_LEARNER_FILE` env var, `""`
  disables), so learning accumulates across server restarts.
* The forecast rides on every signal as `next_candle` and is shown on the
  **Live Trade** tab: direction ▲ / ▼ / ◆, expected points move, confidence,
  predicted close, training samples, and the model's own win rate. The
  Learning tab's **Live model** card shows the training window (e.g.
  `trained on 2026-02-16 → 2026-08-14`) plus the resolved track record.
* With fewer than `LIVE_LEARNER_MIN_SAMPLES` candles the forecast is withheld
  with a reason — it never fabricates a number.

Tune in `config.py`: `LIVE_LEARNER_INTERVAL` (default `5minute`),
`LIVE_LEARNER_HISTORY_DAYS`, `LIVE_LEARNER_MAX_HISTORY`,
`LIVE_LEARNER_RECENCY_HALF_LIFE_DAYS` (0 = uniform weights),
`LIVE_LEARNER_LOGISTIC_MAX_ROWS`, `LIVE_LEARNER_MIN_SAMPLES`,
`LIVE_LEARNER_MAX_TRACK`.

## AI analysis output

Every signal carries an `ai_analysis` block (CLI report, API JSON and the UI's
**AI Analysis** tab) built from the actual chain + agent reports:

* **Headline + narrative** — where the index is defended, who is writing
  where, PCR / max pain read, and the technical picture (patterns, RSI, MACD,
  EMA20, momentum). With `DEEPSEEK_API_KEY` set, DeepSeek writes this in its
  own words; otherwise deterministic templates.
* **Seller tables** — for CE and PE: strike, OI (in crores), OI change,
  premium and interpretation, with the largest writer walls flagged.
* **Major resistance & support** — top call-OI walls above spot, put-OI walls
  below spot, plus 10-day high/low and EMA20/EMA50.
* **Seller SL map (both sides)** — per side: main seller, strongest position
  (OI + change), current defense zone, **likely SL trigger** and **hard SL
  zone**, a level ladder (major position → SL trigger → hard SL → extreme
  danger) and the flow line (e.g. `24,700 -> 24,750 (SL trigger) -> 24,800
  (hard SL)`).
* **Greeks snapshot** — Delta / Gamma / Theta / Vega computed with Black-76
  from each leg's IV (`core/greeks.py`). The chain view adds Δ and Γ columns
  per strike, and the AI analysis shows **net delta exposure** (writer view:
  put writers long delta = support, call writers short = cap), the **gamma
  balance** (call-gamma vs put-gamma dominance), the **gamma flip strike**
  (the pin / acceleration pivot) and average theta burn per contract.
* **Quick scalp (⚡ section)** — a separate 15–30 minute *spot* trade on the
  5-minute timeframe (`core/scalping.py`): entry at spot, a fixed ~50-point
  target (scaled proportionally for SENSEX via `SCALP_SPOT_BASE`), a
  structural stop (EMA20 / nearest OI wall) clamped to keep ~1:1.7–1:2.5
  risk/reward, an exit rule (first 5-min close against you or 6 candles), and
  the opposite-direction reference trade. Direction comes from the 5-minute
  live-learner forecast when it is confident (`SCALP_MIN_CONFIDENCE`),
  otherwise from spot vs EMA20; with no vote it says **WAIT / NO TRADE** and
  hands back the levels to watch instead of inventing a trade. All knobs are
  `SCALP_*` in `config.py`.

## Optional DeepSeek enhancement

Agent 3 (option chain analysis) can be **enhanced with DeepSeek**: the
rule-based metrics (PCR, max pain, OI walls, IV) are still computed, then a
compact chain digest is sent to DeepSeek (`deepseek-chat`) which returns a
structured verdict — score, confidence, bias, summary and caution flags — that
replaces the rule-based vote for that agent.

Enable it by setting the API key (OpenAI-compatible endpoint):

```bash
export DEEPSEEK_API_KEY=sk-...
python trading_bot/main.py --symbol NIFTY          # auto-enables
python trading_bot/main.py --deepseek --provider upstox  # force on
```

No build/tooling changes needed — the client in `core/deepseek_client.py` uses
only the standard library. The engine stays **fully deterministic when no key
is configured**: the agent falls back to rule-based scoring on any missing key,
network error or unusable verdict, so the bot never breaks (the LLM verdict and
fallback reason are reported in the agent's `details`). The React UI shows an
`LLM · deepseek-chat` badge and the model's flags on the agent card.

## Upstox data (recommended for live data)

Upstox's broker API is the most reliable way to get real data here — it serves
the full option chain (OI, prev-OI, LTP, IV, Greeks), index candles AND stock
candles (daily + intraday) without NSE's Akamai bot protection. The
integration lives in `core/upstox_client.py` (stdlib only) and drops in as a
normal provider. Stock candles power the Stocks tab exactly like NIFTY:
~1 year of daily bars (~400 sessions, so both up and down regimes) train the
breakout checklist and the 1d/2d forecasters, ~30 days of 5-minute bars
train the 15m/30m/1h forecasters (Upstox caps intraday lookback), and the
background agent re-trains everything every 5 minutes. Historical candles use the v2
`/v2/historical-candle` path (day/1minute/30minute) and the v3
`/v3/historical-candle/.../minutes/N` path (5-minute and finer; Upstox caps
intraday lookback at ~30 days — the client clamps automatically). Stock
symbols are resolved to their ISIN instrument keys (`NSE_EQ|INE009A01021`)
via Upstox's public instrument master, so `STOCK_SYMBOLS` stays plain names.

**Current-session bar (important):** Upstox's historical-candle API returns
intraday bars only up to the *previous* trading day — during the session the
newest real bar is always yesterday's, so the candle/technical agents and the
live learner would otherwise analyze stale data and miss the day's move.
The client therefore appends a **synthetic current-day candle** built from the
live `/v2/market-quote` endpoint (the day's OHLC + latest price) whenever the
last historical bar is stale, and the signal reports it in a warning
("today's bar built from the live quote…"). Quotes are TTL-cached 30s
(`UPSTOX_QUOTE_TTL_SECONDS`) and the append is best-effort — no quote, no
append, no error.

**Setup (5 minutes):**

1. Create an app at https://upstox.com/developer/ (login → **Developer Apps** →
   **Create App**). Note the **API key** (`client_id`) and **API secret**
   (`client_secret`), and set your redirect URI.
2. Easiest: on your app's page click **Generate** to mint an access token
   (valid ~1 day) and export it:

   ```bash
   export UPSTOX_ACCESS_TOKEN=eyJ...
   python trading_bot/main.py --provider upstox          # live Upstox data
   ```

   **`.env` file support** — instead of exporting, drop the credentials in a
   `.env` file in the project root (next to `trading_bot/`). The bot loads it
   automatically (stdlib loader, real env vars win). Common aliases are
   accepted: `UPSTOX_REDIRECT_URI` or `REDIRECT_URI`, `UPSTOX_ACCESS_TOKEN`
   or `UPSTOX_TOKEN`.

   ```
   UPSTOX_CLIENT_ID=...
   UPSTOX_CLIENT_SECRET=...
   UPSTOX_ACCESS_TOKEN=eyJ...          # or UPSTOX_TOKEN=...
   REDIRECT_URI=http://127.0.0.1:8080/upstox/callback
   ```

3. Or use the full OAuth flow once — it also stores a refresh token so the
   bot keeps itself authorised:

   ```bash
   export UPSTOX_CLIENT_ID=... UPSTOX_CLIENT_SECRET=...
   # redirect URI must match the one set on your Upstox app
   export UPSTOX_REDIRECT_URI=http://127.0.0.1:8080/upstox/callback
   python trading_bot/main.py --upstox-auth
   ```

   This opens a browser tab with the Upstox login; after you sign in, the bot
   **captures the redirect automatically** (tiny local callback server on the
   redirect URI's port), exchanges the code for access + refresh tokens and
   saves them — no copy-pasting. If the redirect URI isn't localhost, the port
   is busy, or the login takes longer than 5 minutes, it falls back to asking
   you to paste the `code` from the address bar.

   **Tokens persist automatically** to `~/.option-signal-bot/upstox_tokens.json`
   (override with `UPSTOX_TOKEN_FILE` or `--upstox-token-file`), so restarts
   need no re-pasting: the client re-loads the file at start, and when a
   refresh token is present it renews an expired access token on the fly. To
   save a token you already have (e.g. from the console's **Generate** button):

   ```bash
   python trading_bot/main.py --save-upstox-token eyJ... \
     --save-upstox-refresh-token eyJ...      # refresh is optional but recommended
   ```

Server mode: `python trading_bot/server.py` uses Upstox by default — the
5-minute background agent refreshes all symbols and retrains the live model
(a failed fetch is reported, not silently substituted). Signals show
`data: upstox` when the token is live.

**Symbols:** NIFTY / BANKNIFTY / FINNIFTY / MIDCPNIFTY / NIFTYNXT50 map to
Upstox NSE index keys; SENSEX has no Upstox option chain there (its
spot/candles come from the BSE index key). Instrument keys live in
`UPSTOX_INSTRUMENTS` in `config.py`.

> The official **Upstox MCP server** (for AI assistants like Claude Code)
> wraps the same REST APIs — this bot talks to the REST API directly so it
> stays a self-contained Python process; the data is identical either way.

### Real-time OI feed (WebSocket V3)

With a token set, the server also opens **Upstox's Market Data Feed V3**
WebSocket and streams live OI / LTP / IV / volume for every option leg of the
NSE indices (current-week chain, re-subscribed on reconnect/rollover). The
Option Chain tab then updates **in real time** — pick the **live (2s)**
auto-refresh option to repaint the chart/table every 2 seconds from the feed
(vs the 5-minute REST poll otherwise).

* Implemented with zero dependencies: a minimal RFC 6455 WebSocket client
  (`core/ws_client.py`) and a schema-aware protobuf decoder for the feed's
  `FeedResponse` messages (`core/upstox_feed.py`) — no `websockets`/`protobuf`
  packages needed.
* The feed is overlaid onto the REST chain (`FeedStore`): OI, change-in-OI
  (vs the session snapshot baseline), LTP, IV and volume update live; the
  chain structure stays anchored to the REST snapshot.
* `GET /api/status` reports feed state (`connected`, `age_seconds`,
  `instruments`); the chain payload includes a `feed` object and the UI shows
  a `⚡ LIVE FEED` chip when ticking. Run `server.py --no-feed` to disable.
* The strike table (shown by default) opens on **6 strikes up and 6 down of
  the ATM strike** (tunable via the sidebar's ATM window buttons — including
  a `6` preset) and adds a per-strike **Sentiment** column: 🟢 **Bullish**
  (call OI heavy) / ⚪ **Neutral** / 🔴 **Bearish** (put OI heavy), computed
  from the CE-vs-PE OI balance at each strike using the same convention as
  the header banner, with a legend and a hover tooltip showing the OI split.
* The confidence gate, agent scoring and signals still use the 5-minute
  REST refresh — only the chain chart/table are fed live (keep signals on
  settled data; live ticks are for watching OI walls move).
* Without a token the feed thread exits gracefully (server log + status show
  `feed disabled`), and the UI shows `feed: offline`.

Note: subscription limits apply — up to 2000 instruments in `full` mode (a
current-week chain of all five NSE indices is well under that, ~700 legs), and
**max 2 feed connections per user**. Only run one bot/server instance at a
 time; extra connections get a bare `403 Forbidden` on handshake. Right after a
weekly expiry Upstox can return an *empty* chain for `current_week`; the bot
walks a fallback ladder (`next_week` → `current_month` → ...) to the first
actively-traded expiry instead of giving up.

## Data sources & the NSE bot-protection reality

* **NSE** (`core/nse_client.py`) — option chain + index candles, fetched with a
  cookie-session flow (homepage warm-up → API calls with browser headers).
  This works from most **residential IPs in India**.
* **BSE** (`core/bse_client.py`) — SENSEX spot (SensexLive API), best-effort
  candles and option chain. BSE has no stable public JSON option-chain API, so
  the chain is often unavailable.
* **Upstox** (`core/upstox_client.py`) — broker API, the most reliable live
  source (see the Upstox section above).

There is **no simulated data anywhere**: NSE/BSE put their JSON APIs behind
**Akamai bot protection**, and from cloud/datacenter IPs the option-chain and
historical endpoints are often blocked (404/503). When that happens the fetch
**fails loudly** — the CLI prints the error and the server returns it in the
API response, so you are never looking at a made-up market.

**Tip:** run it from a home connection in India for the best live-data hit
rate, or use the Upstox provider. To plug in another broker, implement the
tiny provider interface (`fetch_option_chain(symbol)` / `fetch_candles(symbol)`)
in `engine/signal_engine.py` and pass it to `SignalEngine(provider=...)`.

## Project layout

```
trading_bot/
├── config.py                  # weights, thresholds, symbols
├── main.py                    # CLI
├── core/
│   ├── models.py              # OptionChain, Candle, AgentReport, Signal
│   ├── indicators.py          # RSI, MACD, EMA, ATR, Bollinger, ...
│   ├── nse_client.py          # NSE live data (cookie session)
│   ├── bse_client.py          # BSE / SENSEX live data (best effort)
│   └── upstox_client.py       # Upstox broker API + live V3 feed
├── agents/                    # the 5 analysis agents
├── engine/
│   └── signal_engine.py       # providers, weighted vote, Signal output
└── tests/                     # unittest suite (no network, fixture data)
```

## Tests

```bash
python -m unittest discover -s trading_bot/tests -t .
```

Covers indicator math (RSI/EMA/MACD/ATR/Bollinger), max-pain calculation, ATM
strike rounding, the fixture-driven directional outcomes (BUY CALL / BUY PUT /
NO TRADE), the per-type signals, reproducibility, and the empty-chain gate.

## Breakout scanner (stocks API)

> **Note:** the Stocks **tab was removed from the UI** (the market tabs are now
> NIFTY / SENSEX / FINNIFTY). The scanner backend is kept for API use —
> `GET /api/stocks/breakouts` still scans `STOCK_SYMBOLS` on demand, and the
> background poller only fetches/trains stocks while the Stocks tab is open,
> so an idle server makes zero stock API calls.

The scanner looks for stocks that are **about to break out** in the live
market, not ones that already have — and, like the rest of the bot, it is
**intraday**: it scans **5-minute candles** and the resistance is **today's
session high**, so the target is an intraday move (the daily-bar fallback
scores against the prior N-day high instead). For each symbol in
`STOCK_SYMBOLS` (`config.py`) it fetches ~30 days of 5-minute candles (the
Upstox intraday cap) plus ~1 year of daily candles from Upstox (TTL-cached)
and scores the setup (`core/breakout_scanner.py`, pure stdlib):

* **proximity** — how close the close is to today's session high
* **consolidation** — how tight the last-hour close range is
* **volatility squeeze** — short-term vol contracting vs the longer window
* **volume trend** — volume rising into the breakout zone
* **trend tilt** — price above the EMA20

Each stock gets a 0–100 score and a class: 🟢 **BREAKOUT WATCH** (≥ 65),
🟡 **APPROACHING** (40–64), ⚪ **RANGING** (< 40), 🚀 **BROKE OUT** (already
above the session high), or an early-session/insufficient-data state. Every
card also carries the same **next-5-minute forecast** the indices get
(direction, points, confidence) — the live learner trains per stock, so a
stock on breakout watch shows both *how close it is to breaking* and *where
it's predicted to move next*. The UI renders score bars plus the component
breakdown (range %, squeeze, volume, EMA) so you can see *why* a stock was
flagged; the tab auto-refreshes every minute and the server's 5-minute
background agent keeps the candles fresh.

The Stocks tab is split into **four price-range sub-tabs** — **₹<100 ·
₹100–500 · ₹500–2000 · ₹>2000** — and only the **about-to-break-out** stocks
(BREAKOUT WATCH / APPROACHING / BROKE OUT) are listed; RANGING and
insufficient-data stocks are hidden so the list stays actionable. Each tab
shows a count badge of how many breakout candidates sit in that range, and
each stock is bucketed by its spot price via `price_bucket()` in
`breakout_scanner.py` (the server attaches `bucket`/`bucket_label` to every
scan result).

The Stocks tab is **self-contained**: while it is open, the index sub-tabs
(Signal / Live Trade / AI Analysis / Option Chain / Learning / About) are
hidden — Stocks has its own flow. **Clicking a stock card opens its full AI
analysis** (`StockAnalysis` in the UI): a generated narrative built from the
scanner (intraday setup), the breakout model (daily confirmation, checklist
with per-rule ✓/✗, structural entry/SL/target from the retest low, fake-
breakout risk flags, learned success rate) and the next-5-minute forecast. A
"← All stocks" button returns to the price-range grid. The analysis is
deterministic rule-based prose over the same computed fields the cards show,
so it renders identically on demo and live data.

## Market-news scan — check the news, not just price

Alongside the breakout scan, every stock also asks *"what is the market
saying about it right now?"* (`core/news_feed.py`, stdlib urllib + XML).
Headlines are pulled from **Google News RSS** (no API key needed, 10-min TTL
cache per symbol), scored for **relevance** (does the headline mention this
stock/company?), **sentiment** (keyword-based with simple negation handling)
and tagged with **catalysts** — earnings/results, order/contract, rating
change, launch, governance risk, funding/stake, guidance. The aggregate is a
**BULLISH / BEARISH / NEUTRAL move bias** plus a 0-100 **move score**, so a
stock coiling under resistance with a positive catalyst stands out from one
that is only quiet.

Best-effort by design: a network failure yields a clean "news feed
unavailable" result and the breakout scan keeps working. Each stock's news
rides on `GET /api/stocks/breakouts` as the `news` field. The stock card
shows a **📰 bias chip + latest headline**, and the AI analysis has a full
**Market news** section (bias verdict, sentiment, move score, catalyst chips,
up to 5 headlines with ▲/▼ marks). Search queries per symbol live in
`config.py` under `NEWS_QUERIES` — add an entry for each real stock.

## Major-event news agent — the big story, and the stocks it touches

Where the per-stock scanner asks *"is this stock in the news?"*, the event
agent (`core/event_news.py`, **📰 Market News** tab, `GET /api/news/event`)
asks the inverse: *"what is the BIG event right now, and which stocks does
it move?"*. It scans a taxonomy of market-moving event types — **PM /
government announcements, RBI policy, Union Budget, US Fed / global rates,
crude oil, elections, geopolitics, earnings season, macro data** — across
Google News RSS (same stdlib plumbing as the stock scanner, 10-min TTL
cache), and for every event that is live right now (enough fresh headline
hits within 48h) it writes a plain-language **summary**, tags the expected
market lean, and **suggests the stocks that event touches** — preferring the
configured `STOCK_SYMBOLS` watchlist and flagging liquid extra names (e.g.
HAL, BEL, DLF) as *not in watchlist* so you can add them if you want.

A market-tape read (share-market headline sentiment → BULLISH / BEARISH /
NEUTRAL) is always computed, so the tab stays useful even when no single
event is live. Example of what it surfaced on a real day: 🏛 PM Modi's
Independence Day announcements + 🏦 the RBI's repo-rate hold + 🌐 a
go-political risk tape, with 11 watchlist banks/infra/energy names and 4
extra defence/realty names each carrying a reason. Deterministic and
best-effort — no API key, and a network failure renders a clean
"unavailable" state instead of breaking the UI. Tune in `config.py` under
`EVENT_NEWS_*` (TTL, max events, minimum intensity score, lookback window).

### Stock News sub-tab (Stocks section, multi-source)

The Stocks section has a second view — **📰 Stock News** — alongside the
breakout scan (`GET /api/stocks/news`). It runs the per-stock news scanner
across every `STOCK_SYMBOLS` entry and aggregates the result into one
multi-source feed: **top stories across your watchlist** (each story tagged
with the stock it's about + that stock's news bias, newest first, deduped by
title) and **per-stock cards** (bias, catalysts, move score, and that stock's
headlines from multiple outlets). The header shows the source tally — e.g.
"17 stocks · 72 headlines · 25 sources (Moneycontrol, The Hindu, Business
Today, NDTV Profit, The Times of India…)" — so the multi-source nature is
visible, and a 🔄 Refresh button re-scans (each symbol's result is TTL-cached
10 min by the underlying `NewsAgent`, so repeats are cheap). The aggregation
lives in `core/news_feed.py` as `aggregate_stock_news()` (pure + unit-tested:
dedup, source frequency, newest-first sort, symbol/bias carried through).

## Global-markets agent — US/global tape → NIFTY dashboard

The **🌐 US / Global** tab (`core/global_markets.py`, `GET
/api/global-markets`) turns the big five overseas variables into one
NIFTY opening-bias dashboard, using Yahoo's public chart API (no key):

| Indicator | Symbol | Why it matters for NIFTY |
| --- | --- | --- |
| 🇺🇸 S&P 500 | `^GSPC` | US futures → Asian markets → GIFT NIFTY → opening bias |
| 🇺🇸 Nasdaq | `^IXIC` | tech-weighted overnight sentiment |
| 💵 USD/INR | `INR=X` | rupee ↓ → FII returns less attractive → selling pressure |
| 🛢️ Brent | `BZ=F` | India imports ~90% of crude — inflation / rupee / OMCs |
| 🇺🇸 US 10Y | `^TNX` | yield ↑ → USD ↑ → FII money to US assets → EM pressure |

Each indicator is classified **🟢 / 🟡 / 🔴 for NIFTY impact** — with the
nuances from the user's own playbook built in: an S&P pullback that still
leaves the weekly trend positive reads 🟡 *"fell Friday, but weekly trend is
still positive"*, not 🔴; USD/INR crossing **₹95.50** flips to 🔴; Brent
above **$85** or up >2% weekly is 🔴 (the biggest current headwind); US 10Y
above **4.70%** is 🔴. The dashboard shows the **external tape only** — there
is deliberately no NIFTY row, since NIFTY's own read lives everywhere else
in the app.

**Every read is plain English about NIFTY.** The table's impact column is
headed **"Impact on NIFTY"** and each cell states the consequence outright
— e.g. 🛢️ *"Negative for NIFTY — crude at $88.52 raises inflation, weakens
the rupee, and hits oil-marketing, airline and chemical stocks"* or 💵
*"Neutral for NIFTY — the rupee is steady at ₹95.42; watch ₹95.50 — above
it turns negative"* — and the verdict banner is a **"Bottom line for
NIFTY"** sentence (*"expect a cautious, flat-to-lower opening tomorrow —
the crude up → rupee down → FII-selling chain is the risk to watch"*)
instead of a generic label.

A weighted verdict rolls the rows up into **🟢 Bullish / 🟡 Neutral / 🔴
Cautious**, and a **chain** section emits the causal links that are actually
active right now — e.g. *"Crude ↑ → USD/INR ↑ → FII pressure ↑ → NIFTY ↓"*
— plus the *"US futures ↑ → GIFT NIFTY ↑"* opening-bias line when the tape
is green. Live example from a real
weekend: S&P 🟡 7,785.76, USD/INR 🟡 95.42, Brent 🔴 $88.52 (+5.95% wk),
US 10Y 🟡 4.70 rising → verdict 🔴 Cautious, matching the manual read.

Best-effort and cached (5-min TTL): a dead feed keeps its row with a 🟡
"feed unavailable" note and the rest of the dashboard still renders. All
thresholds live in `config.py` under `GLOBAL_*`.

**US data is always the previous day's session.** US markets close ~3:30 AM
IST — hours after the Indian close — so during Indian trading hours the
latest US close is, by definition, yesterday's. Every row therefore shows
its **session date** (e.g. S&P 500 · 2026-08-14 · 7,785.76), and the
header note says it outright: the dashboard never pretends the US number is
"now". The models treat the US tape as a same-day (opening-bias) input,
never as a live one.

## Multi-timeframe stock forecast — 15 min / 30 min / 1 hr / 1 day / 2 days

Every stock answers *"how far will it move next?"* across the horizons that
matter for an intraday-plus-swing bot (`core/stock_forecast.py`, pure
stdlib). It trains **one weighted ridge model per (symbol, horizon)** on the
stock's history — **~1 year** (365 days fetched, ~400 sessions; the
**15m / 30m / 1h** horizons are fit on 5-minute candles — capped at ~30
days by Upstox's intraday lookback — and the **1d / 2d** horizons on the
full year of daily candles): Each horizon predicts the
**cumulative h-bar return** `close[i+h]/close[i] - 1`, so every horizon is
its own honest model instead of a naive "next bar × h". Each reports
**direction (UP/DOWN/FLAT), expected points, confidence and predicted
close**; moves under ~15% of the stock's own ATR (scaled by √h) are
honestly reported as FLAT.

**The horizons are compounding-consistent.** Longer horizons blend their own
model with the compounded shorter-horizon view — 30m ≈ 2× the 15m call,
1h ≈ 2× the 30m call, 2d ≈ 2× the 1d call — so the row of chips always
scales sensibly instead of 1h ever reading smaller than 30m (the earlier
screenshot showed exactly that bug). Even a sub-noise (FLAT) horizon chains
its view forward, so a FLAT 30m can't orphan the 1h model.

**The model learns the same structure the breakout scanner scores** — the
feature vector includes a **time-of-day** feature (the first/last hour of the
session behaves differently from lunch), **12-bar momentum**, **coil
tightness**, a **volatility squeeze** ratio, a **volume-trend** term and how
far the close sits **above the prior 20-bar high** (breakout context). On
real ~6-month data the model learns that a tight coil under resistance with
contracting volatility and rising volume tends to resolve UP — so the
forecast chips agree with the breakout verdict instead of contradicting it.
Standardized features are **winsorized at ±4σ** so one extreme bar right
after a breakout spike can't linearly extrapolate into a nonsense 200-point
crash.

**Confidence is calibrated, not inflated.** It starts from the
recency-weighted in-sample directional accuracy, then gets walked back
toward 50% whenever the own model disagrees with the compounded view or the
realized track record is thin — and it can never exceed
`STOCK_FORECAST_MAX_CONFIDENCE` (0.85). With no resolved outcomes yet the
bot is deliberately humble (~55–65%); it **earns higher confidence** as its
forecasts are resolved against real candles.

Like the live learner, it **learns from outcomes**: every forecast is
recorded per (symbol, horizon) and resolved once the series advances past
the forecast's base + h bars. The predicted magnitude is then rescaled
toward the realized ratio (overshoot/undershoot) — e.g. *"learned scale
1.06x from 1 resolved 1day forecasts — bot was undershooting the actual
move"* — and each horizon shows its realized win rate and mean abs error.
State persists to `~/.option-signal-bot/stock_forecast.json`
(`STOCK_FORECAST_FILE`); knobs live in `config.py` under `STOCK_FORECAST_*`.
Fits are cached per (symbol, horizon, last bar) so repeated scans within a
data-poll cycle are instant.

In the UI, the stock cards carry compact **15m · 30m · 1h · 1d · 2d chips**
(arrow + points + confidence) and the AI analysis has a **five-way toggle**
with the full per-horizon breakdown. The data rides on `GET
/api/stocks/breakouts` as each stock's `stock_forecast` field (intraday
horizons from the 5-min candles, daily horizons from the daily candles,
merged).

## Breakout model — the full checklist, learned from outcomes

Below the intraday watch, each stock card shows the **breakout model**
(`core/breakout_model.py`) — a faithful implementation of the complete
breakout rule set on daily bars. The model scores **BOTH directions**: the
same checklist is mirrored for breakdowns below support (close *below*,
SL *above* the retest high, measured-move targets projected downward,
breakdown-specific fake-setup flags), and the server surfaces whichever
setup scores higher (the other side is kept in `alt`).

1. **Meaningful level** — nearest prior 20/50/200-day (or all-time) high for
   a breakout, low for a breakdown; counts how many times the level was
   tested (more tests = more important).
2. **Volume mandatory** — last day's volume vs the 20-day average (≥ 1.5×).
3. **Close beyond the level** — an intraday wick is NOT a signal; the candle
   must CLOSE above resistance / below support (body strength reported).
4. **Momentum confirmation** — ≥ 2 of RSI-in-range / MACD histogram /
   EMA structure; a close-beyond without it is capped at Watch.
5. **Break → retest → continuation** — the favorite setup (resistance
   becomes support / support becomes resistance) is detected and scored.
6. **Structural stop-loss** — below the retest low (or the breakout level)
   for breakouts, ABOVE the retest high for breakdowns — never arbitrary.
7. **Measured-move target** — the consolidation box's height is projected
   beyond the level: **T1 = level + height/2**, **T2 = level + height**
   (mirrored downward for breakdowns; e.g. a ₹450–500 box, height ₹50,
   breaks ₹500 → T1 ₹525 · T2 ₹550, breaks ₹450 → T1 ₹425 · T2 ₹400).
   Each target is capped by the next prior level inside the measured range
   (`target_blocked`), and **R:R is measured against T2 and must be ≥ 1:2**
   — a move that doesn't pay 2:1 is flagged ("below the 1:2 bar").
8. **Extended moves flagged** — big gap / price far beyond the level
   without a retest is flagged "wait for retest", not recorded.
9. **Delivery %** — strong delivery (≥ 60%) scores +1.
10. **Relative strength** — stock's 5-day return vs NIFTY (+1% edge scores;
    market trend supportive when the index is above its EMAs for breakouts,
    below for breakdowns).

Every stock gets a checklist score out of 14 and a grade — 🔥 **A+** (12–14),
🟢 **Good** (9–11), 🟡 **Watch** (6–8), 🔴 **Avoid** (< 6) — with the score
breakdown, structural **entry / SL / T1 / T2** (the measured-move box is
shown: resistance–support and range height), and 🚨 **fake-breakout flags**
(no close above, sub-average volume, huge upper wick, RSI overextended
without momentum, next-day fallback, breakout into major resistance,
measured move below the 1:2 bar). The consolidation support used for the box
is the lowest low of the `BREAKOUT_MODEL_MEASURED_LOOKBACK` (10) sessions
before the breakout, excluding the just-broken move.

**It learns.** Every tradeable signal (close above, not extended) is recorded
and resolved against the next 3 days of candles (target reached before stop ⇒
win). Per-grade win/loss tallies persist to `~/.option-signal-bot/
breakout_model.json` (`BREAKOUT_MODEL_FILE`), and each card shows the model's
realized success rate for that grade (e.g. `model: 83% of past A+ worked`),
so the grade *and* its track record grow together.

API: `GET /api/stocks/breakouts` → `{stocks: [...], configured: N}`, where
each stock entry includes its `bucket` / `bucket_label` (price range),
`forecast` and `model`. Tuning knobs live in
`config.py` under `BREAKOUT_*` (windows, volume multiplier, R:R, outcome
days, model file). Stocks are trained on **real Upstox data exactly like
NIFTY**: `STOCK_SYMBOLS` ships with a default liquid NSE list (RELIANCE, TCS,
HDFCBANK, ICICIBANK, INFY, SBIN, AXISBANK, LT, BHARTIARTL, ITC, SUNPHARMA,
TATASTEEL, ONGC, HINDUNILVR, ADANIENT, YESBANK, IDFCFIRSTB), each auto-
resolved to its `NSE_EQ|<SYMBOL>` Upstox instrument key, and the background
poller fetches ~30 days of 5-minute + ~1 year of daily candles per stock
every 5 minutes and re-trains the live learner, the breakout model and the
15m/30m/1h/1d/2d forecaster on them (past forecasts resolve automatically).
Swap in your own list via the `STOCK_SYMBOLS` env var (comma-separated) or
by editing `config.py`; every entry just needs to resolve on Upstox.
Without an Upstox token the Stocks tab degrades gracefully ("no data" per
stock) exactly like the indices do.

## Extending

* **New symbol** — add an entry to `SYMBOLS` in `config.py`.
* **Stocks** — `STOCK_SYMBOLS` in `config.py` (or the `STOCK_SYMBOLS` env
  var) picks the live NSE symbols; the background agent trains the stock
  models on real Upstox data every 5 min **but only while the Stocks tab is
  open** (the UI pings `POST /api/ui` with the active market tab, and the
  poller skips the per-stock Upstox fetches when the tab is inactive) and
  the Stocks tab's four price-range tabs (₹<100 / ₹100–500 / ₹500–2000 /
  ₹>2000) show BOTH setups — about-to-breakout AND about-to-breakdown —
  via `/api/stocks/breakouts` (each stock is scored up vs down and the
  stronger setup is surfaced).
* **New agent** — subclass `Agent` in `agents/base.py`, implement `run(ctx)`,
  register it in `agents/__init__.py` and give it a weight in `config.py`.
* **Broker data** — implement the provider contract and swap it in
  (`SignalEngine(provider=my_provider)`).

---

**Disclaimer:** This software is for education and research. It is not
investment advice, and no guarantee of accuracy or profitability is made.
Trading index options involves substantial risk of loss.
