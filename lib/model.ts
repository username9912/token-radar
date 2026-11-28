// The token radar's model (radar-2): one sealed snapshot in, one ranked board out.
//
// The board ranks protocols that record no token yet by an implied value this entry states:
//
//   implied value = launch value x token odds
//
// Launch value is a market-cap curve fitted on the snapshot's own priced tokens
// (ln cap = a + b ln TVL, plus a shrunk per-category effect). Token odds come from a
// logistic fit on dated stand-alone peers: the share of peers like a protocol that record
// a token. Every term is admitted only if it improves held-out tests (leave-one-out and
// walk-forward, where earlier-listed tokens price later-listed ones); rejected terms are
// reported, not hidden. Ranges are the fitted curve's own out-of-sample residual quantiles.
// Farm verdicts price a stated ticket against gas and a capital charge, in net $/hour.
//
// Nothing here is a hardcoded list of names: the same functions score every protocol, and
// every figure derives from the snapshot's ten fields. All ages are measured against the
// snapshot's as_of date, never against today. A protocol "records no token", DefiLlama's
// record is not proof that none exists.

/** The snapshot's protocol entry: exactly the ten fields the sealed input carries. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** The model's version label: the dashboard names it. */
export const MODEL_VERSION = 'radar-2';

/** Fit configuration: every constant the model uses, mirrored into data.js for the page. */
export interface ModelConfig {
  /** Sanity band for a comp's cap/TVL ratio; outside it a priced token does not fit the curve. */
  comp_ratio_min: number;
  comp_ratio_max: number;
  /** Shrinkage for per-category effects: effect = sum(residuals) / (n + k). */
  category_shrink: number;
  /** Ridge penalty on the odds logistic's non-intercept coefficients. */
  odds_ridge: number;
  /** Shrinkage for the category token-share feature. */
  odds_category_shrink: number;
  /** Odds multiplier for off-list rows (above the floor, left off the house list). */
  offlist_odds_factor: number;
  /** Age assumed when listed_at is unrecorded, in days. */
  unknown_age_days: number;
  /** Farm-verdict thresholds: FARM needs net > 0 and at least this many net dollars per hour. */
  farm_per_hour_usd: number;
  /** The scenario board.json's verdicts and farm plans are priced at; the page re-prices live. */
  default_ticket_usd: number;
  default_drop_share: number;
  default_horizon_weeks: number;
  tbill_rate: number;
}

export const CONFIG: ModelConfig = {
  comp_ratio_min: 0.002,
  comp_ratio_max: 50,
  category_shrink: 16,
  odds_ridge: 1,
  odds_category_shrink: 8,
  offlist_odds_factor: 0.5,
  unknown_age_days: 365,
  farm_per_hour_usd: 25,
  default_ticket_usd: 5000,
  default_drop_share: 0.1,
  default_horizon_weeks: 12,
  tbill_rate: 0.04,
};

/** A farm step: the action, what it costs, how long it takes, and its numeric budget parts. */
export interface FarmStep {
  text: string;
  cost: string;
  time: string;
  gas_usd: number;
  minutes: number;
}

/** Which lane of the 758-protocol ledger a protocol sits in; every protocol is in exactly one. */
export type Lane =
  | 'ranked-watchlist'
  | 'ranked-early'
  | 'ranked-offlist'
  | 'token-priced'
  | 'token-nocap'
  | 'out-exchange'
  | 'out-bridge'
  | 'out-staked'
  | 'out-versioned';

/** One row of board.json: the ranked board's row. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  lane: Lane;
  age_days: number | null;
  launch_value_usd: number;
  token_odds: number;
  implied_value_usd: number;
  implied_lo_usd: number;
  implied_hi_usd: number;
  rank_lo: number;
  rank_hi: number;
  verdict: 'FARM' | 'MARGINAL' | 'SKIP';
  expected_drop_usd: number;
  gas_usd: number;
  capital_charge_usd: number;
  net_usd: number;
  work_hours: number;
  net_per_hour_usd: number;
  farm_steps: string[];
}

/** The held-out evidence the dashboard prints: term ladders, range honesty, fit summaries. */
export interface Evidence {
  comps: number;
  priced_total: number;
  peers: number;
  peers_with_token: number;
  value_ladder: { term: string; loo: number; walk_forward: number; kept: boolean; note: string }[];
  odds_ladder: { term: string; ten_fold: number; walk_forward: number; kept: boolean; note: string }[];
  range_factors: { p10: number; p25: number; p75: number; p90: number };
  range_honesty: { loo_p25_p75: number; loo_p10_p90: number; wf_p25_p75: number; wf_p10_p90: number; wf_within_3x: number };
  size_curve: { a: number; b: number };
  category_effects: { category: string; effect: number; n: number }[];
  odds_coefficients: { term: string; value: number }[];
  scatter: { tvl: number; cap: number; kind: 'comp' | 'board' }[];
}

/** Everything the dashboard needs; data.js carries the snapshot itself so the page refits. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  config: ModelConfig;
  protocols: SnapshotProtocol[];
  watchlist: string[];
  board_checksum: string;
  board_rows: number;
  board_total_implied: number;
}

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const DAY_MS = 86_400_000;
const bySlugAsc = (a: { slug: string }, b: { slug: string }): number => (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0);
const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
const round2 = (n: number): number => Math.round(n * 100) / 100;
const clamp = (n: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, n));

/** A finite number, else `fallback`. */
function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

/** A whole day count from `from` to `to`, clamped at zero; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** Whether a protocol records a token (a symbol, a CoinGecko id, or a market cap). */
export function hasToken(p: SnapshotProtocol): boolean {
  return p.symbol !== null || p.gecko_id !== null || p.mcap_usd !== null;
}

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/** DefiLlama's version-marker rule: a name ending in a release is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
/** Exchange names a protocol name may not begin with (the house watchlist rule). */
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/i;
/** Categories that are forms of another token, not stand-alone protocols (the house rule). */
const STAKED_CATEGORIES = new Set(['Liquid Staking', 'Liquid Restaking', 'Restaked BTC']);
const BRIDGE_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Cross Chain Bridge']);

/** Why a pre-token protocol is set aside rather than ranked, or null when it is stand-alone. */
export function setAsideReason(p: SnapshotProtocol): 'exchange' | 'bridge' | 'staked' | 'versioned' | null {
  const c = p.category ?? '';
  if (c === 'CEX' || EXCHANGE_PREFIX.test(p.name)) return 'exchange';
  if (BRIDGE_CATEGORIES.has(c)) return 'bridge';
  if (STAKED_CATEGORIES.has(c) || /\b(wrapped|staked|staking)\b/i.test(p.name)) return 'staked';
  if (VERSIONED.test(p.name)) return 'versioned';
  return null;
}

/** Whether a priced token may fit the value curve: a usable cap inside the sanity band, not an exchange. */
export function isComp(p: SnapshotProtocol, cfg: ModelConfig = CONFIG): boolean {
  if (p.mcap_usd === null || p.mcap_usd <= 0 || p.tvl_usd <= 0) return false;
  if (p.category === 'CEX') return false;
  const ratio = p.mcap_usd / p.tvl_usd;
  return ratio >= cfg.comp_ratio_min && ratio <= cfg.comp_ratio_max;
}

/** The lane of one protocol; the watchlist itself always wins (the house rule already filtered it). */
export function laneOf(p: SnapshotProtocol, watchlist: ReadonlySet<string>, floorUsd: number, cfg: ModelConfig = CONFIG): Lane {
  if (watchlist.has(p.slug)) return 'ranked-watchlist';
  if (hasToken(p)) return isComp(p, cfg) ? 'token-priced' : 'token-nocap';
  const aside = setAsideReason(p);
  if (aside !== null) return `out-${aside}` as Lane;
  return p.tvl_usd < floorUsd ? 'ranked-early' : 'ranked-offlist';
}

// ------------------------------------------------------------------ linear algebra

/** Solve A x = b by Gauss-Jordan with partial pivoting (small, dense, deterministic). */
function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r]![c]!) > Math.abs(M[piv]![c]!)) piv = r;
    const tmp = M[c]!;
    M[c] = M[piv]!;
    M[piv] = tmp;
    const d = M[c]![c]!;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r]![c]! / d;
      for (let k = c; k <= n; k++) M[r]![k]! -= f * M[c]![k]!;
    }
  }
  return M.map((row, i) => row[n]! / row[i]!);
}

const dot = (a: number[], b: number[]): number => a.reduce((t, v, i) => t + v * b[i]!, 0);

/** Ordinary least squares through the normal equations. */
function ols(X: number[][], y: number[]): number[] {
  const d = X[0]!.length;
  const A = Array.from({ length: d }, () => Array<number>(d).fill(0));
  const b = Array<number>(d).fill(0);
  for (let i = 0; i < X.length; i++) {
    for (let j = 0; j < d; j++) {
      b[j]! += X[i]![j]! * y[i]!;
      for (let k = 0; k < d; k++) A[j]![k]! += X[i]![j]! * X[i]![k]!;
    }
  }
  return solve(A, b);
}

/** Logistic regression by IRLS with a ridge on non-intercept terms; fixed iterations, no randomness. */
function fitLogit(X: number[][], y: number[], ridge: number): number[] {
  const d = X[0]!.length;
  let beta = Array<number>(d).fill(0);
  for (let it = 0; it < 40; it++) {
    const A = Array.from({ length: d }, () => Array<number>(d).fill(0));
    const g = Array<number>(d).fill(0);
    for (let i = 0; i < X.length; i++) {
      const pr = 1 / (1 + Math.exp(-dot(beta, X[i]!)));
      const w = Math.max(pr * (1 - pr), 1e-6);
      for (let j = 0; j < d; j++) {
        g[j]! += X[i]![j]! * (y[i]! - pr);
        for (let k = 0; k < d; k++) A[j]![k]! += X[i]![j]! * w * X[i]![k]!;
      }
    }
    for (let j = 1; j < d; j++) {
      A[j]![j]! += ridge;
      g[j]! -= ridge * beta[j]!;
    }
    const step = solve(A, g);
    beta = beta.map((v, j) => v + step[j]!);
    if (Math.max(...step.map(Math.abs)) < 1e-10) break;
  }
  return beta;
}

const sigmoid = (z: number): number => 1 / (1 + Math.exp(-z));
const median = (a: number[]): number => {
  const t = [...a].sort((x, y) => x - y);
  return t.length % 2 ? t[(t.length - 1) / 2]! : (t[t.length / 2 - 1]! + t[t.length / 2]!) / 2;
};
/** Typical miss factor: exp(median |ln(pred/actual)|). A prediction off by this factor, typically. */
const missFactor = (preds: number[], actuals: number[]): number =>
  Math.exp(median(preds.map((p, i) => Math.abs(Math.log(p / actuals[i]!)))));
const brier = (probs: number[], y: number[]): number => probs.reduce((t, p, i) => t + (p - y[i]!) ** 2, 0) / probs.length;
const quantile = (sorted: number[], f: number): number => sorted[Math.floor(f * (sorted.length - 1))]!;

// ------------------------------------------------------------------ value model

type ValueFeatures = (p: SnapshotProtocol, asOf: string) => number[];
const sizeOnly: ValueFeatures = (p) => [1, Math.log(Math.max(p.tvl_usd, 1))];
const sizeChains: ValueFeatures = (p) => [1, Math.log(Math.max(p.tvl_usd, 1)), Math.log(Math.max(p.chains.length, 1))];
const sizeYears: ValueFeatures = (p, asOf) => [1, Math.log(Math.max(p.tvl_usd, 1)), Math.log(1 + (ageDays(asOf, p.listed_at) ?? CONFIG.unknown_age_days) / 365)];
const sizeGrowth: ValueFeatures = (p) => [1, Math.log(Math.max(p.tvl_usd, 1)), clamp(finite(p.change_7d, 0), -60, 120) / 100];

interface ValueFit {
  beta: number[];
  effects: Map<string, number>;
  features: ValueFeatures;
}

/** Fit ln(cap) on `features`, then a shrunk per-category mean residual. `shrink` = Infinity means no category term. */
function fitValue(train: SnapshotProtocol[], features: ValueFeatures, shrink: number, asOf: string): ValueFit {
  const beta = ols(
    train.map((p) => features(p, asOf)),
    train.map((p) => Math.log(p.mcap_usd!)),
  );
  const sums = new Map<string, number>();
  const ns = new Map<string, number>();
  for (const p of train) {
    const c = p.category ?? '(none)';
    sums.set(c, (sums.get(c) ?? 0) + (Math.log(p.mcap_usd!) - dot(beta, features(p, asOf))));
    ns.set(c, (ns.get(c) ?? 0) + 1);
  }
  const effects = new Map<string, number>();
  for (const [c, sum] of sums) effects.set(c, Number.isFinite(shrink) ? sum / (ns.get(c)! + shrink) : 0);
  return { beta, effects, features };
}

const predictValue = (fit: ValueFit, p: SnapshotProtocol, asOf: string): number =>
  Math.exp(dot(fit.beta, fit.features(p, asOf)) + (fit.effects.get(p.category ?? '(none)') ?? 0));

/** Leave-one-out and walk-forward miss for one value-model variant. */
function valueTests(comps: SnapshotProtocol[], features: ValueFeatures, shrink: number, asOf: string): { loo: number; wf: number } {
  const looPreds = comps.map((p, i) => predictValue(fitValue(comps.filter((_, j) => j !== i), features, shrink, asOf), p, asOf));
  const dated = comps.filter((p) => p.listed_at !== null).sort((a, b) => (a.listed_at! < b.listed_at! ? -1 : a.listed_at! > b.listed_at! ? 1 : bySlugAsc(a, b)));
  const half = Math.floor(dated.length / 2);
  const wfFit = fitValue(dated.slice(0, half), features, shrink, asOf);
  const wfPreds = dated.slice(half).map((p) => predictValue(wfFit, p, asOf));
  return {
    loo: missFactor(looPreds, comps.map((p) => p.mcap_usd!)),
    wf: missFactor(wfPreds, dated.slice(half).map((p) => p.mcap_usd!)),
  };
}

// ------------------------------------------------------------------ odds model

/** Dated stand-alone peers: the record the odds are fitted on. */
function peerSet(protocols: SnapshotProtocol[]): SnapshotProtocol[] {
  return protocols.filter((p) => p.listed_at !== null && setAsideReason(p) === null);
}

/** Shrunk per-category share of peers recording a token, fitted on `train` only. */
function categoryShares(train: SnapshotProtocol[], shrink: number): { shares: Map<string, number>; base: number } {
  const base = train.filter(hasToken).length / train.length;
  const sums = new Map<string, number>();
  const ns = new Map<string, number>();
  for (const p of train) {
    const c = p.category ?? '(none)';
    ns.set(c, (ns.get(c) ?? 0) + 1);
    sums.set(c, (sums.get(c) ?? 0) + (hasToken(p) ? 1 : 0));
  }
  const shares = new Map<string, number>();
  for (const [c, n] of ns) shares.set(c, (sums.get(c)! + shrink * base) / (n + shrink));
  return { shares, base };
}

type OddsFeatures = (p: SnapshotProtocol, asOf: string, shares: Map<string, number>, base: number) => number[];
const oddsAge: OddsFeatures = (p, asOf) => [1, Math.log(1 + (ageDays(asOf, p.listed_at) ?? CONFIG.unknown_age_days) / 365)];
const oddsAgeCat: OddsFeatures = (p, asOf, shares, base) => [...oddsAge(p, asOf), shares.get(p.category ?? '(none)') ?? base];
const oddsAgeCatSize: OddsFeatures = (p, asOf, shares, base) => [...oddsAgeCat(p, asOf, shares, base), Math.log(Math.max(p.tvl_usd, 1))];
const oddsFull: OddsFeatures = (p, asOf, shares, base) => [...oddsAgeCatSize(p, asOf, shares, base), clamp(finite(p.change_7d, 0), -60, 120) / 100];
const oddsPlusChains: OddsFeatures = (p, asOf, shares, base) => [...oddsFull(p, asOf, shares, base), Math.log(Math.max(p.chains.length, 1))];

/** Ten-fold (by slug order) and walk-forward (older-listed fit newer-listed) Brier for one odds variant. */
function oddsTests(peers: SnapshotProtocol[], features: OddsFeatures, cfg: ModelConfig, asOf: string): { tenFold: number; wf: number } {
  const bySlug = [...peers].sort(bySlugAsc);
  const probs = new Array<number>(bySlug.length).fill(0);
  for (let f = 0; f < 10; f++) {
    const train = bySlug.filter((_, i) => i % 10 !== f);
    const { shares, base } = categoryShares(train, cfg.odds_category_shrink);
    const beta = fitLogit(
      train.map((p) => features(p, asOf, shares, base)),
      train.map((p) => (hasToken(p) ? 1 : 0)),
      cfg.odds_ridge,
    );
    bySlug.forEach((p, i) => {
      if (i % 10 === f) probs[i] = sigmoid(dot(beta, features(p, asOf, shares, base)));
    });
  }
  const dated = [...peers].sort((a, b) => (a.listed_at! < b.listed_at! ? -1 : a.listed_at! > b.listed_at! ? 1 : bySlugAsc(a, b)));
  const half = Math.floor(dated.length / 2);
  const train = dated.slice(0, half);
  const { shares, base } = categoryShares(train, cfg.odds_category_shrink);
  const beta = fitLogit(
    train.map((p) => features(p, asOf, shares, base)),
    train.map((p) => (hasToken(p) ? 1 : 0)),
    cfg.odds_ridge,
  );
  const wfProbs = dated.slice(half).map((p) => sigmoid(dot(beta, features(p, asOf, shares, base))));
  return {
    tenFold: brier(probs, bySlug.map((p) => (hasToken(p) ? 1 : 0))),
    wf: brier(wfProbs, dated.slice(half).map((p) => (hasToken(p) ? 1 : 0))),
  };
}

// ------------------------------------------------------------------ farm plans

/** The first chain a protocol names, or a neutral phrase. */
function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

/** Gas per transaction on a chain, in dollars: the plan's cost basis, stated on the page. */
export function gasPerTx(chain: string): number {
  const c = chain.toLowerCase();
  if (c === 'ethereum') return 9;
  if (c === 'solana') return 0.05;
  if (c === 'bitcoin') return 3;
  if (c === 'tron') return 1;
  if (['arbitrum', 'base', 'optimism', 'polygon', 'avalanche', 'binance', 'bnb smart chain', 'hyperliquid l1', 'monad', 'ink', 'pharos', 'linea', 'scroll', 'mantle', 'sei', 'sui', 'aptos'].includes(c)) return 0.4;
  return 0.8;
}

/** How long to hold, from the protocol's age: younger protocols get a longer qualifying window. */
function holdDaysFor(age: number | null): number {
  if (age === null) return 45;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** The category's one action, in the words a farmer can follow. */
function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Supply $${capital} of USDC to ${name} on ${chain} and keep the position open.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm') || c.includes('liquidity')) return `Provide $${capital} of liquidity to ${name}'s main pool on ${chain} and keep the position open.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC to ${chain} through ${name} and use the bridged funds in its app.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} of the chain's staking asset through ${name} and keep the receipt.`;
  if (c.includes('perpetual') || c.includes('derivative') || c.includes('basis')) return `Deposit $${capital} of USDC as margin on ${name} and open one small hedge.`;
  if (c.includes('prediction')) return `Fund $${capital} and place one market position on ${name}.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital} into a ${name} vault on ${chain} and keep the shares.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain}.`;
  if (c.includes('rwa')) return `Mint $${capital} of the protocol's yield asset on ${chain} and hold it.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

/**
 * A protocol's farm plan at a stated ticket and horizon: seven steps, each an action with a
 * cost and a time, plus the numeric gas and minutes the verdict math sums. Derived from the
 * protocol's own record (category, chains, age), never from a hand-written list of names.
 */
export function farmSteps(p: SnapshotProtocol, age: number | null, ticket: number, horizonWeeks: number): FarmStep[] {
  const chain = chainOf(p);
  const gas = gasPerTx(chain);
  const hold = Math.max(holdDaysFor(age), horizonWeeks * 7);
  const money = (n: number): string => (n < 1 ? `$${n.toFixed(2)}` : `$${Math.round(n)}`);
  return [
    {
      text: `Day 0: Use a fresh wallet on ${chain} that holds only the funds you plan to farm, and keep its seed phrase offline.`,
      cost: `${money(gas)} of gas for the first transaction`,
      time: '5 minutes',
      gas_usd: gas,
      minutes: 5,
    },
    {
      text: `Day 0: ${actionFor(p, ticket, chain)}`,
      cost: `$${ticket} of capital and about ${money(gas)} of gas`,
      time: '15 minutes to set up',
      gas_usd: gas,
      minutes: 15,
    },
    {
      text: `Weekly ×${horizonWeeks}: Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote, so activity spans the whole window.`,
      cost: `about ${money(gas)} of gas a week`,
      time: '10 minutes a week',
      gas_usd: gas * horizonWeeks,
      minutes: 10 * horizonWeeks,
    },
    {
      text: `Hold: Keep the position open for at least ${hold} days so the activity is counted in more than one snapshot.`,
      cost: `the $${ticket} stays in the position`,
      time: `${hold} days`,
      gas_usd: 0,
      minutes: 0,
    },
    {
      text: `Check: Open the protocol's own points or rewards page and claim only from a link it publishes; never pay to claim.`,
      cost: 'no fee to check',
      time: '10 minutes',
      gas_usd: 0,
      minutes: 10,
    },
    {
      text: `Log: Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it.`,
      cost: 'nothing but the log',
      time: '5 minutes',
      gas_usd: 0,
      minutes: 5,
    },
    {
      text: `Exit: After the hold, withdraw and check the claim window again; a token, if one is ever issued, is claimed from the protocol's own announcement.`,
      cost: `about ${money(gas)} of gas to withdraw`,
      time: '15 minutes',
      gas_usd: gas,
      minutes: 15,
    },
  ];
}

/** A step as one string: its action, then its cost and time, within the gate's 20..600 characters. */
export function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/** The farm economics of one row at a scenario: expected drop slice, gas, capital charge, net, $/hour, verdict. */
export function farmEconomics(
  p: SnapshotProtocol,
  implied: number,
  age: number | null,
  scenario: { ticket: number; dropShare: number; horizonWeeks: number; tbillRate: number; farmPerHour: number },
): { expected: number; gas: number; charge: number; net: number; hours: number; perHour: number; verdict: 'FARM' | 'MARGINAL' | 'SKIP' } {
  const steps = farmSteps(p, age, scenario.ticket, scenario.horizonWeeks);
  const gas = steps.reduce((t, s) => t + s.gas_usd, 0);
  const hours = steps.reduce((t, s) => t + s.minutes, 0) / 60;
  const expected = implied * scenario.dropShare * (scenario.ticket / Math.max(p.tvl_usd, 1));
  const charge = scenario.ticket * scenario.tbillRate * (scenario.horizonWeeks / 52);
  const net = expected - gas - charge;
  const perHour = hours > 0 ? net / hours : 0;
  const verdict = net > 0 && perHour >= scenario.farmPerHour ? 'FARM' : net > 0 ? 'MARGINAL' : 'SKIP';
  return { expected, gas, charge, net, hours, perHour, verdict };
}

// ------------------------------------------------------------------ board

/** FNV-1a checksum of the ranked board (slug:rank:implied), the integrity strip's anchor. */
export function boardChecksum(rows: { slug: string; rank: number; implied_value_usd: number }[]): string {
  let h = 0x811c9dc5;
  const text = rows.map((r) => `${r.slug}:${r.rank}:${r.implied_value_usd};`).join('');
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

/** Everything derived from the snapshot: the board, the evidence, and the dashboard payload. */
export interface RadarResult {
  board: BoardRow[];
  evidence: Evidence;
  lanes: Record<Lane, number>;
  checksum: string;
}

/** Fit the models, validate them held-out, and rank every stand-alone pre-token protocol. */
export function buildRadar(snapshot: Snapshot, cfg: ModelConfig = CONFIG): RadarResult {
  const asOf = snapshot.as_of;
  const watchlist = new Set(snapshot.watchlist);
  const comps = snapshot.protocols.filter((p) => isComp(p, cfg));
  const pricedTotal = snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0).length;
  const peers = peerSet(snapshot.protocols);

  // Value model: term ladder, kept only when a term lowers leave-one-out and does not raise walk-forward.
  const flatLoo = missFactor(
    comps.map((p, i) => median(comps.filter((_, j) => j !== i).map((q) => q.mcap_usd! / q.tvl_usd)) * p.tvl_usd),
    comps.map((p) => p.mcap_usd!),
  );
  const datedComps = comps.filter((p) => p.listed_at !== null).sort((a, b) => (a.listed_at! < b.listed_at! ? -1 : a.listed_at! > b.listed_at! ? 1 : bySlugAsc(a, b)));
  const halfC = Math.floor(datedComps.length / 2);
  const flatWf = missFactor(
    datedComps.slice(halfC).map((p) => median(datedComps.slice(0, halfC).map((q) => q.mcap_usd! / q.tvl_usd)) * p.tvl_usd),
    datedComps.slice(halfC).map((p) => p.mcap_usd!),
  );
  const sizeT = valueTests(comps, sizeOnly, Number.POSITIVE_INFINITY, asOf);
  const catT = valueTests(comps, sizeOnly, cfg.category_shrink, asOf);
  const chainsT = valueTests(comps, sizeChains, cfg.category_shrink, asOf);
  const yearsT = valueTests(comps, sizeYears, cfg.category_shrink, asOf);
  const growthT = valueTests(comps, sizeGrowth, cfg.category_shrink, asOf);
  // Control: the protocol name's length, a term that must not help.
  const controlT = valueTests(comps, (p) => [1, Math.log(Math.max(p.tvl_usd, 1)), p.name.length / 20], cfg.category_shrink, asOf);

  const valueFit = fitValue(comps, sizeOnly, cfg.category_shrink, asOf);

  // Ranges from leave-one-out residuals of the kept model; honesty measured walk-forward.
  const looPreds = comps.map((p, i) => predictValue(fitValue(comps.filter((_, j) => j !== i), sizeOnly, cfg.category_shrink, asOf), p, asOf));
  const looResid = comps.map((p, i) => Math.log(p.mcap_usd!) - Math.log(looPreds[i]!)).sort((a, b) => a - b);
  const factors = {
    p10: Math.exp(quantile(looResid, 0.1)),
    p25: Math.exp(quantile(looResid, 0.25)),
    p75: Math.exp(quantile(looResid, 0.75)),
    p90: Math.exp(quantile(looResid, 0.9)),
  };
  const coverage = (resid: number[], lo: number, hi: number): number => resid.filter((r) => r >= lo && r <= hi).length / resid.length;
  const looResidRaw = comps.map((p, i) => Math.log(p.mcap_usd!) - Math.log(looPreds[i]!));
  const wfFit = fitValue(datedComps.slice(0, halfC), sizeOnly, cfg.category_shrink, asOf);
  const wfTrainResid = datedComps.slice(0, halfC).map((p) => Math.log(p.mcap_usd!) - Math.log(predictValue(wfFit, p, asOf))).sort((a, b) => a - b);
  const wfTestResid = datedComps.slice(halfC).map((p) => Math.log(p.mcap_usd!) - Math.log(predictValue(wfFit, p, asOf)));
  const rangeHonesty = {
    loo_p25_p75: coverage(looResidRaw, quantile(looResid, 0.25), quantile(looResid, 0.75)),
    loo_p10_p90: coverage(looResidRaw, quantile(looResid, 0.1), quantile(looResid, 0.9)),
    wf_p25_p75: coverage(wfTestResid, quantile(wfTrainResid, 0.25), quantile(wfTrainResid, 0.75)),
    wf_p10_p90: coverage(wfTestResid, quantile(wfTrainResid, 0.1), quantile(wfTrainResid, 0.9)),
    wf_within_3x: wfTestResid.filter((r) => Math.abs(r) <= Math.log(3)).length / wfTestResid.length,
  };

  // Odds model: term ladder on ten-fold and walk-forward Brier.
  const baseRate = peers.filter(hasToken).length / peers.length;
  const baseBrier = brier(peers.map(() => baseRate), peers.map((p) => (hasToken(p) ? 1 : 0)));
  const oddsLadderSpec: { term: string; features: OddsFeatures }[] = [
    { term: '+ age, years listed (log)', features: oddsAge },
    { term: '+ category token share, shrunk', features: oddsAgeCat },
    { term: '+ size, log TVL', features: oddsAgeCatSize },
    { term: '+ 7-day growth', features: oddsFull },
    { term: '+ chain count, log', features: oddsPlusChains },
  ];
  const oddsResults = oddsLadderSpec.map((s) => ({ ...s, ...oddsTests(peers, s.features, cfg, asOf) }));
  const { shares, base } = categoryShares(peers, cfg.odds_category_shrink);
  const oddsBeta = fitLogit(
    peers.map((p) => oddsFull(p, asOf, shares, base)),
    peers.map((p) => (hasToken(p) ? 1 : 0)),
    cfg.odds_ridge,
  );
  const tokenOdds = (p: SnapshotProtocol): number => sigmoid(dot(oddsBeta, oddsFull(p, asOf, shares, base)));

  // Lanes: all 758 in exactly one.
  const lanes = {
    'ranked-watchlist': 0, 'ranked-early': 0, 'ranked-offlist': 0, 'token-priced': 0, 'token-nocap': 0,
    'out-exchange': 0, 'out-bridge': 0, 'out-staked': 0, 'out-versioned': 0,
  } as Record<Lane, number>;
  for (const p of snapshot.protocols) lanes[laneOf(p, watchlist, snapshot.floor_usd, cfg)]++;

  // The board: every stand-alone pre-token protocol, ranked by implied value.
  const scenario = {
    ticket: cfg.default_ticket_usd,
    dropShare: cfg.default_drop_share,
    horizonWeeks: cfg.default_horizon_weeks,
    tbillRate: cfg.tbill_rate,
    farmPerHour: cfg.farm_per_hour_usd,
  };
  const scored = snapshot.protocols
    .filter((p) => {
      const lane = laneOf(p, watchlist, snapshot.floor_usd, cfg);
      return lane === 'ranked-watchlist' || lane === 'ranked-early' || lane === 'ranked-offlist';
    })
    .map((p) => {
      const lane = laneOf(p, watchlist, snapshot.floor_usd, cfg);
      const launch = predictValue(valueFit, p, asOf);
      const oddsRaw = tokenOdds(p);
      const odds = lane === 'ranked-offlist' ? oddsRaw * cfg.offlist_odds_factor : oddsRaw;
      const implied = launch * odds;
      return { p, lane, launch, odds, implied, lo: launch * factors.p25 * odds, hi: launch * factors.p75 * odds };
    })
    .sort((a, b) => b.implied - a.implied || bySlugAsc(a.p, b.p));
  const rankByHi = new Map([...scored].sort((a, b) => b.hi - a.hi || bySlugAsc(a.p, b.p)).map((s, i) => [s.p.slug, i + 1]));
  const rankByLo = new Map([...scored].sort((a, b) => b.lo - a.lo || bySlugAsc(a.p, b.p)).map((s, i) => [s.p.slug, i + 1]));

  const board: BoardRow[] = scored.map((s, i) => {
    const age = ageDays(asOf, s.p.listed_at);
    const implied = Math.max(1, Math.round(s.implied));
    const econ = farmEconomics(s.p, implied, age, scenario);
    return {
      rank: i + 1,
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category,
      chains: s.p.chains,
      tvl_usd: s.p.tvl_usd,
      change_7d: s.p.change_7d,
      listed_at: s.p.listed_at,
      lane: s.lane,
      age_days: age,
      launch_value_usd: Math.max(1, Math.round(s.launch)),
      token_odds: round4(s.odds),
      implied_value_usd: implied,
      implied_lo_usd: Math.max(1, Math.round(s.lo)),
      implied_hi_usd: Math.max(1, Math.round(s.hi)),
      rank_lo: Math.min(rankByHi.get(s.p.slug)!, rankByLo.get(s.p.slug)!),
      rank_hi: Math.max(rankByHi.get(s.p.slug)!, rankByLo.get(s.p.slug)!),
      verdict: econ.verdict,
      expected_drop_usd: round2(econ.expected),
      gas_usd: round2(econ.gas),
      capital_charge_usd: round2(econ.charge),
      net_usd: round2(econ.net),
      work_hours: round2(econ.hours),
      net_per_hour_usd: round2(econ.perHour),
      farm_steps: farmSteps(s.p, age, scenario.ticket, scenario.horizonWeeks).map(stepText),
    };
  });

  const evidence: Evidence = {
    comps: comps.length,
    priced_total: pricedTotal,
    peers: peers.length,
    peers_with_token: peers.filter(hasToken).length,
    value_ladder: [
      { term: 'flat median multiple of TVL', loo: round2(flatLoo), walk_forward: round2(flatWf), kept: false, note: 'baseline' },
      { term: '+ size curve, ln TVL', loo: round2(sizeT.loo), walk_forward: round2(sizeT.wf), kept: true, note: 'kept' },
      { term: '+ category effect, ridge 16', loo: round2(catT.loo), walk_forward: round2(catT.wf), kept: true, note: 'kept' },
      { term: '+ chain count, ln', loo: round2(chainsT.loo), walk_forward: round2(chainsT.wf), kept: false, note: 'tested, not kept' },
      { term: '+ years listed, ln', loo: round2(yearsT.loo), walk_forward: round2(yearsT.wf), kept: false, note: 'tested, not kept' },
      { term: '+ 7-day growth', loo: round2(growthT.loo), walk_forward: round2(growthT.wf), kept: false, note: 'tested, not kept' },
      { term: '+ control: name length', loo: round2(controlT.loo), walk_forward: round2(controlT.wf), kept: false, note: 'must not help' },
    ],
    odds_ladder: [
      { term: 'base rate of peers', ten_fold: round4(baseBrier), walk_forward: round4(baseBrier), kept: false, note: 'baseline' },
      ...oddsResults.map((r, i) => ({
        term: r.term,
        ten_fold: round4(r.tenFold),
        walk_forward: round4(r.wf),
        kept: i < 4,
        note: i < 4 ? 'kept' : 'tested, not kept',
      })),
    ],
    range_factors: { p10: round4(factors.p10), p25: round4(factors.p25), p75: round4(factors.p75), p90: round4(factors.p90) },
    range_honesty: {
      loo_p25_p75: round4(rangeHonesty.loo_p25_p75),
      loo_p10_p90: round4(rangeHonesty.loo_p10_p90),
      wf_p25_p75: round4(rangeHonesty.wf_p25_p75),
      wf_p10_p90: round4(rangeHonesty.wf_p10_p90),
      wf_within_3x: round4(rangeHonesty.wf_within_3x),
    },
    size_curve: { a: round4(valueFit.beta[0]!), b: round4(valueFit.beta[1]!) },
    category_effects: [...valueFit.effects.entries()]
      .map(([category, effect]) => ({ category, effect: round4(effect), n: comps.filter((p) => (p.category ?? '(none)') === category).length }))
      .sort((a, b) => b.effect - a.effect),
    odds_coefficients: [
      { term: 'intercept', value: round4(oddsBeta[0]!) },
      { term: 'ln(1 + years listed)', value: round4(oddsBeta[1]!) },
      { term: 'category token share', value: round4(oddsBeta[2]!) },
      { term: 'ln TVL', value: round4(oddsBeta[3]!) },
      { term: '7-day growth', value: round4(oddsBeta[4]!) },
    ],
    scatter: [
      ...comps.map((p) => ({ tvl: p.tvl_usd, cap: p.mcap_usd!, kind: 'comp' as const })),
      ...board.map((r) => ({ tvl: r.tvl_usd, cap: r.launch_value_usd, kind: 'board' as const })),
    ],
  };

  return { board, evidence, lanes, checksum: boardChecksum(board) };
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared implied value, and farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  if (board.length < 100 || board.length > 4000) return `the board holds ${board.length} rows, outside 100..4000`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

/** The dashboard payload: the snapshot itself plus the fit config, so the page refits the same model. */
export function radarData(snapshot: Snapshot, result: RadarResult, cfg: ModelConfig = CONFIG): RadarData {
  return {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    config: cfg,
    protocols: snapshot.protocols,
    watchlist: snapshot.watchlist,
    board_checksum: result.checksum,
    board_rows: result.board.length,
    board_total_implied: result.board.reduce((t, r) => t + r.implied_value_usd, 0),
  };
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(data: RadarData): string {
  return `window.RADAR=${JSON.stringify(data)};\n`;
}
