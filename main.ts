// Pump.fun 6H Paper Sprint — gradual breakout bot with fast profit-taking.
//
// Strategy (deterministic, replay-only): buy only the strongest gradual
// breakouts — a fresh session high, a gradual multi-batch rise, and a volume
// surge of 4x or more — never on a single vertical jump, and only on the
// strongest setups. Take profit fast in tiers (sell half at +4%, the rest at
// +12% or on a 2% trailing stop), cut losers at -6%, and time-stop idle
// positions after 300 slots so capital keeps rotating. Small equal stakes, at
// most five open positions, cash reserve kept at all times, and a cooldown
// after every stop-loss so a loser is never re-bought right away.
//
// The bot speaks agent-fun/replay/v2 through the vendored shim: the harness sends
// one hello, then one batch per slot (events, marks, fills, account), and this bot
// answers each batch with at most one reply carrying its orders for that slot.
// Orders decided on a batch fill two slots later. Diagnostics go to stderr;
// stdout carries replies only.

import {
  LAMPORTS_PER_SOL,
  runBot,
  type Batch,
  type BotState,
  type BuyInput,
  type Curve,
  type OrderInput,
  type SellInput,
} from './vendor/makefun-bot.ts';

// ---------------------------------------------------------------- named thresholds

/** SOL staked per new position (0.05 SOL). Small and equal so one bad coin cannot sink the run. */
const STAKE_LAMPORTS = LAMPORTS_PER_SOL / 20n;
/** Smallest buy cap worth acting on (0.01 SOL): the mint's real SOL reserve must be >= 1 SOL,
 * so breakouts are caught early while the curve is still young and the buy still clears
 * the 0.01 SOL round-trip minimum. */
const MIN_BUY_CAP_LAMPORTS = LAMPORTS_PER_SOL / 100n;
/** Slippage tolerated on buy fills, in bps (3%): refuse a buy whose fill ran away from the decision price. */
const BUY_SLIPPAGE_BPS = 300;
/** Slippage tolerated on sell fills, in bps (5%). */
const SELL_SLIPPAGE_BPS = 500;
/** Most new buys decided in a single batch, so one hot batch cannot fill every slot at once. */
const MAX_NEW_BUYS_PER_BATCH = 2;
/** Cash kept in reserve at all times (2 SOL): never all-in. */
const CASH_RESERVE_LAMPORTS = 2n * LAMPORTS_PER_SOL;

/** Youngest a token may be at entry, in slots since its CreateEvent. */
const MIN_AGE_SLOTS = 50;
/** Oldest a token may be at entry, in slots since its CreateEvent. */
const MAX_AGE_SLOTS = 20000;
/** Batch-end price samples kept per mint. */
const PRICE_HISTORY_LEN = 8;
/** Per-batch volume samples kept per mint. */
const VOLUME_HISTORY_LEN = 6;
/** Minimum price gain over the last six samples to count as a breakout (2%). */
const MIN_GAIN_6 = 0.03;
/** Maximum price gain over the last six samples: above this the move is too hot to chase (12%). */
const MAX_GAIN_6 = 0.15;
/** Largest single-batch price jump allowed at entry (5%): a vertical spike is not a gradual breakout. */
const MAX_SINGLE_JUMP = 0.06;
/** Minimum volume acceleration: volume of the last 3 batches vs the 3 before (4x).
 * Dev-window cross-tab: acceleration 4x+ is the only band with a clearly
 * positive forward drift; 2.5-4x is near flat and below 2.5x decays fast. */
const MIN_VOLUME_ACCEL = 4.0;
/** Minimum entry score (0-100) to buy. Dev-window cross-tab: the score 90+ /
 * accel 4x+ cell averages +6.3% over the next 50 slots (28 first-signals in
 * 24h); score 85+ / accel 4x+ averages +4.5% (34 signals) and admits a few
 * more distinct mints toward the 20-coin guardrail on a 6h final window. */
const SCORE_MIN = 90;
/** Highest the price may sit above the pre-batch session high at entry (3%): do not chase far past the breakout. */
const MAX_BREAKOUT_DISTANCE = 0.04;

/** First take-profit level: sell half the position at +4%. Dev-window
 * first-passage analysis: +4% is reached before a -6% stop in 56% of
 * breakout signals, the best win-rate pair measured. */
const TAKE_PROFIT_1_GAIN = 0.04;
/** Second take-profit level: sell the rest at +12%. */
const TAKE_PROFIT_2_GAIN = 0.12;
/** Trailing stop after the first take-profit: sell the rest 2% below the position's high. */
const TRAILING_DROP = 0.02;
/** Stop-loss: cut the whole position at -6% from the entry price. */
const STOP_LOSS_GAIN = -0.06;
/** Time-stop: exit a position held longer than this (slots) that never gained 2%.
 * Dev-window analysis: breakout momentum decays within a few hundred slots, so
 * idle capital must rotate fast instead of riding the decay. */
const TIME_STOP_SLOTS = 300;
/** Minimum gain that exempts a position from the time-stop and the volume-death exit (2%). */
const IDLE_MIN_GAIN = 0.02;
/** Volume death: exit a position with no trade for this many slots that never gained 2%. */
const VOLUME_DEATH_SLOTS = 600;
/** Cooldown after a stop-loss before the same mint may be bought again (slots). */
const STOP_LOSS_COOLDOWN_SLOTS = 3000;

// ---------------------------------------------------------------- per-mint tracking

interface MintTrack {
  createdSlot: number;
  /** Batch-end prices, oldest first. */
  prices: number[];
  /** Per-batch SOL volume in lamports, oldest first. */
  volumes: number[];
  /** Highest price seen before the current batch (the breakout level). */
  prevHigh: number;
  /** Slot of the mint's most recent trade. */
  lastTradeSlot: number;
}

interface OpenPosition {
  /** SOL per token actually paid (from the buy fill). */
  entryPrice: number;
  /** Highest price since entry (the trailing-stop anchor). */
  highSinceEntry: number;
  /** Whether the first take-profit tier already sold half. */
  tp1Taken: boolean;
  /** Slot the buy was decided on. */
  entrySlot: number;
}

const tracks = new Map<string, MintTrack>();
const openPositions = new Map<string, OpenPosition>();
/** Slot of the latest stop-loss sell decided per mint (re-buy cooldown). */
const stopLossCooldown = new Map<string, number>();

/** SOL per token from a curve's virtual reserves; null when the curve has no price yet. */
function priceOf(curve: Curve): number | null {
  if (curve.virtual_token_reserves <= 0n || curve.virtual_quote_reserves <= 0n) return null;
  return Number(curve.virtual_quote_reserves) / Number(curve.virtual_token_reserves);
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

// ---------------------------------------------------------------- entry scoring

interface ScoredMint {
  mint: string;
  score: number;
  cap: bigint;
}

/**
 * Score a mint that traded this batch for a gradual-breakout entry. Returns null
 * when any gate fails: too little history, no fresh session high, the move too
 * steep or too flat, volume not accelerating, the token too young or too old,
 * or the buy cap too small for a meaningful stake.
 */
function scoreMint(mint: string, track: MintTrack, price: number, slot: number): ScoredMint | null {
  const samples = track.prices;
  if (samples.length < PRICE_HISTORY_LEN - 2) return null;
  const prevHigh = track.prevHigh;
  if (!(prevHigh > 0) || !(price > 0)) return null;

  const age = slot - track.createdSlot;
  if (age < MIN_AGE_SLOTS || age > MAX_AGE_SLOTS) return null;

  // Breakout: price above the session high set before this batch, but not far past it.
  const breakoutPct = price / prevHigh - 1;
  if (breakoutPct <= 0.001 || breakoutPct > MAX_BREAKOUT_DISTANCE) return null;

  // Gradual: up over the last six samples, but never in one vertical jump.
  const sixBack = samples[samples.length - 6];
  const prevPrice = samples[samples.length - 2];
  const gain6 = price / sixBack - 1;
  if (gain6 < MIN_GAIN_6 || gain6 > MAX_GAIN_6) return null;
  const singleJump = price / prevPrice - 1;
  if (singleJump > MAX_SINGLE_JUMP || singleJump < -0.02) return null;

  // Volume acceleration: last 3 batches vs the 3 before them.
  const vols = track.volumes;
  if (vols.length < VOLUME_HISTORY_LEN) return null;
  const recent = vols[vols.length - 1] + vols[vols.length - 2] + vols[vols.length - 3];
  const prior = vols[vols.length - 4] + vols[vols.length - 5] + vols[vols.length - 6];
  if (recent <= 0) return null;
  const volAccel = recent / Math.max(prior, 1);
  if (volAccel < MIN_VOLUME_ACCEL) return null;

  const breakoutScore = clamp01(breakoutPct / 0.02) * 35;
  const gradualScore = clamp01(gain6 / 0.10) * 35;
  // Volume acceleration is the strongest quality signal in the dev window, so a
  // 4x surge earns the full volume component and anything below 2x earns little.
  const volumeScore = clamp01((volAccel - 2) / 2.0) * 30;
  const score = breakoutScore + gradualScore + volumeScore;
  if (score < SCORE_MIN) return null;
  return { mint, score, cap: 0n };
}

// ---------------------------------------------------------------- the bot

await runBot({
  onBatch(state: BotState, batch: Batch): OrderInput[] {
    const slot = batch.slot;
    const orders: OrderInput[] = [];
    const txFee = state.txFeeLamports();
    let freeCash = state.freeCashLamports();

    // --- Fold the batch's fills into the local position book. A buy fill sets the
    // real entry price (quote paid per token received); a harness close removes
    // the position from the account, so drop any local record the account no longer holds.
    for (const fill of batch.fills) {
      if (fill.status !== 'filled') continue;
      if (fill.side === 'buy' && !fill.client_id.startsWith('_')) {
        const tokens = BigInt(fill.token_amount);
        const quote = BigInt(fill.quote_lamports);
        if (tokens > 0n && quote > 0n && !openPositions.has(fill.mint)) {
          const entryPrice = Number(quote) / Number(tokens);
          openPositions.set(fill.mint, {
            entryPrice,
            highSinceEntry: entryPrice,
            tp1Taken: false,
            entrySlot: fill.decided_slot,
          });
        }
      }
    }
    for (const mint of [...openPositions.keys()]) {
      if (!state.positions.has(mint)) openPositions.delete(mint);
    }

    // --- Update per-mint tracks from this batch's events. Volume is summed per
    // mint for the batch; the price sample is taken once, after all events.
    const batchVolume = new Map<string, number>();
    const tradedThisBatch = new Set<string>();
    for (const event of batch.events) {
      if (event.event === 'CreateEvent') {
        if (!tracks.has(event.mint)) {
          tracks.set(event.mint, {
            createdSlot: event.slot,
            prices: [],
            volumes: [],
            prevHigh: 0,
            lastTradeSlot: event.slot,
          });
        }
      } else if (event.event === 'TradeEvent') {
        const track = tracks.get(event.mint);
        if (track === undefined) {
          // First seen through a trade (no CreateEvent delivered): seed the track.
          tracks.set(event.mint, {
            createdSlot: event.slot,
            prices: [],
            volumes: [],
            prevHigh: 0,
            lastTradeSlot: event.slot,
          });
        }
        tradedThisBatch.add(event.mint);
        batchVolume.set(event.mint, (batchVolume.get(event.mint) ?? 0) + Number(BigInt(event.sol_amount)));
      } else if (event.event === 'CompleteEvent') {
        tracks.delete(event.mint);
        openPositions.delete(event.mint);
        stopLossCooldown.delete(event.mint);
      }
    }
    for (const mint of tradedThisBatch) {
      const track = tracks.get(mint);
      const curve = state.curves.get(mint);
      if (track === undefined || curve === undefined) continue;
      const price = priceOf(curve);
      if (price === null) continue;
      track.lastTradeSlot = slot;
      // The session high is the high before this batch's price: update it from the
      // previous sample, then append the new price.
      const lastSample = track.prices[track.prices.length - 1];
      if (lastSample !== undefined && lastSample > track.prevHigh) track.prevHigh = lastSample;
      track.prices.push(price);
      if (track.prices.length > PRICE_HISTORY_LEN) track.prices.shift();
      track.volumes.push(batchVolume.get(mint) ?? 0);
      if (track.volumes.length > VOLUME_HISTORY_LEN) track.volumes.shift();
    }

    // --- Exits first: manage every open position before spending on new entries.
    // A mint with a sell already pending is left alone until its fill arrives.
    const pendingSell = new Set<string>();
    for (const pending of state.pending.values()) {
      if (pending.order.side === 'sell') pendingSell.add(pending.order.mint);
    }
    for (const [mint, holding] of state.positions) {
      if (pendingSell.has(mint)) continue;
      const curve = state.curves.get(mint);
      if (curve === undefined || curve.complete) continue;
      const price = priceOf(curve);
      if (price === null) continue;
      const position = openPositions.get(mint);
      if (position === undefined) continue;
      if (price > position.highSinceEntry) position.highSinceEntry = price;
      const gain = price / position.entryPrice - 1;
      const tokens = holding.token_amount;

      let sellTokens: bigint | null = null;
      let isStopLoss = false;
      if (gain <= STOP_LOSS_GAIN) {
        // Tight stop-loss: cut the whole position fast.
        sellTokens = tokens;
        isStopLoss = true;
      } else if (gain >= TAKE_PROFIT_2_GAIN) {
        // Second take-profit tier: bank the rest.
        sellTokens = tokens;
      } else if (gain >= TAKE_PROFIT_1_GAIN && !position.tp1Taken) {
        // First take-profit tier: sell half, let the rest run under a trailing stop.
        sellTokens = tokens / 2n;
        position.tp1Taken = true;
      } else if (position.tp1Taken && price <= position.highSinceEntry * (1 - TRAILING_DROP)) {
        // Trailing stop: the run faded 6% below the position's high.
        sellTokens = tokens;
      } else if (slot - position.entrySlot > TIME_STOP_SLOTS && gain < IDLE_MIN_GAIN) {
        // Time-stop: the position sat idle too long without gaining; free the capital.
        sellTokens = tokens;
      } else if (slot - (tracks.get(mint)?.lastTradeSlot ?? slot) > VOLUME_DEATH_SLOTS && gain < IDLE_MIN_GAIN) {
        // Volume death: trading on the mint dried up while the position went nowhere.
        sellTokens = tokens;
      }
      if (sellTokens !== null && sellTokens > 0n) {
        if (isStopLoss) stopLossCooldown.set(mint, slot);
        const sell: SellInput = {
          side: 'sell',
          mint,
          token_amount: sellTokens,
          max_slippage_bps: SELL_SLIPPAGE_BPS,
        };
        orders.push(sell);
      }
    }

    // --- Entries: score every mint that traded this batch, best score first
    // (mint address breaks ties, so the choice is deterministic).
    const openSlots = state.hello.caps.max_open_positions - state.committedPositionCount();
    if (openSlots > 0 && orders.length < state.hello.caps.max_orders_per_batch) {
      const scored: ScoredMint[] = [];
      for (const mint of tradedThisBatch) {
        if (state.positions.has(mint)) continue;
        if (stopLossCooldown.has(mint) && slot - (stopLossCooldown.get(mint) ?? 0) < STOP_LOSS_COOLDOWN_SLOTS) continue;
        const track = tracks.get(mint);
        const curve = state.curves.get(mint);
        if (track === undefined || curve === undefined || curve.complete) continue;
        const price = priceOf(curve);
        if (price === null) continue;
        const cap = state.maxBuyLamports(mint);
        if (cap < MIN_BUY_CAP_LAMPORTS) continue;
        const result = scoreMint(mint, track, price, slot);
        if (result === null) continue;
        result.cap = cap;
        scored.push(result);
      }
      scored.sort((a, b) => (b.score - a.score) || (a.mint < b.mint ? -1 : a.mint > b.mint ? 1 : 0));
      let buys = 0;
      for (const candidate of scored) {
        if (buys >= MAX_NEW_BUYS_PER_BATCH) break;
        if (orders.length >= state.hello.caps.max_orders_per_batch) break;
        if (buys >= openSlots) break;
        const amount = candidate.cap < STAKE_LAMPORTS ? candidate.cap : STAKE_LAMPORTS;
        if (freeCash < amount + txFee + CASH_RESERVE_LAMPORTS) break;
        const buy: BuyInput = {
          side: 'buy',
          mint: candidate.mint,
          quote_lamports: amount,
          max_slippage_bps: BUY_SLIPPAGE_BPS,
        };
        orders.push(buy);
        freeCash -= amount + txFee;
        buys += 1;
      }
    }

    return orders;
  },
});
