// Launch Radar (radar-2), the page refits the same model main.ts fitted, from the sealed
// snapshot carried in data.js, and proves its table equals board.json (integrity strip).
// Model: implied value = launch value (fitted cap curve) x token odds (peers' record).
// Terms survive only if they lower held-out miss in both tests. All ages are against as_of.

'use strict';
const R = window.RADAR;
const CFG = R.config;
const AS_OF = R.as_of;
const DAY = 86400000;
const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
const finite = (v, fb) => (typeof v === 'number' && Number.isFinite(v) ? v : fb);
const bySlugAsc = (a, b) => (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0);
const round4 = (n) => Math.round(n * 1e4) / 1e4;

function ageDays(p) {
  if (!p.listed_at) return null;
  const a = Date.parse(AS_OF + 'T00:00:00Z'), b = Date.parse(p.listed_at + 'T00:00:00Z');
  return Number.isFinite(a) && Number.isFinite(b) ? Math.max(0, Math.floor((a - b) / DAY)) : null;
}
const hasToken = (p) => p.symbol !== null || p.gecko_id !== null || p.mcap_usd !== null;
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/i;
function setAsideReason(p) {
  const c = p.category || '';
  if (c === 'CEX' || EXCHANGE_PREFIX.test(p.name)) return 'exchange';
  if (c === 'Bridge' || c === 'Canonical Bridge' || c === 'Cross Chain Bridge') return 'bridge';
  if (c === 'Liquid Staking' || c === 'Liquid Restaking' || c === 'Restaked BTC' || /\b(wrapped|staked|staking)\b/i.test(p.name)) return 'staked';
  if (VERSIONED.test(p.name)) return 'versioned';
  return null;
}
function isComp(p) {
  if (p.mcap_usd === null || p.mcap_usd <= 0 || p.tvl_usd <= 0 || p.category === 'CEX') return false;
  const r = p.mcap_usd / p.tvl_usd;
  return r >= CFG.comp_ratio_min && r <= CFG.comp_ratio_max;
}
const WL = new Set(R.watchlist);
function laneOf(p) {
  if (WL.has(p.slug)) return 'ranked-watchlist';
  if (hasToken(p)) return isComp(p) ? 'token-priced' : 'token-nocap';
  const a = setAsideReason(p);
  if (a) return 'out-' + a;
  return p.tvl_usd < R.floor_usd ? 'ranked-early' : 'ranked-offlist';
}

// --- linear algebra (same algorithms as lib/model.ts, so the refit is bit-identical)
function solve(A, b) {
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    const t = M[c]; M[c] = M[piv]; M[piv] = t;
    const d = M[c][c];
    for (let r = 0; r < n; r++) { if (r === c) continue; const f = M[r][c] / d; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((row, i) => row[n] / row[i]);
}
const dot = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);
function ols(X, y) {
  const d = X[0].length, A = Array.from({ length: d }, () => Array(d).fill(0)), b = Array(d).fill(0);
  for (let i = 0; i < X.length; i++) for (let j = 0; j < d; j++) { b[j] += X[i][j] * y[i]; for (let k = 0; k < d; k++) A[j][k] += X[i][j] * X[i][k]; }
  return solve(A, b);
}
function fitLogit(X, y, ridge) {
  const d = X[0].length; let beta = Array(d).fill(0);
  for (let it = 0; it < 40; it++) {
    const A = Array.from({ length: d }, () => Array(d).fill(0)), g = Array(d).fill(0);
    for (let i = 0; i < X.length; i++) {
      const pr = 1 / (1 + Math.exp(-dot(beta, X[i]))), w = Math.max(pr * (1 - pr), 1e-6);
      for (let j = 0; j < d; j++) { g[j] += X[i][j] * (y[i] - pr); for (let k = 0; k < d; k++) A[j][k] += X[i][j] * w * X[i][k]; }
    }
    for (let j = 1; j < d; j++) { A[j][j] += ridge; g[j] -= ridge * beta[j]; }
    const step = solve(A, g);
    beta = beta.map((v, j) => v + step[j]);
    if (Math.max(...step.map(Math.abs)) < 1e-10) break;
  }
  return beta;
}
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const median = (a) => { const t = [...a].sort((x, y) => x - y); return t.length % 2 ? t[(t.length - 1) / 2] : (t[t.length / 2 - 1] + t[t.length / 2]) / 2; };
const missFactor = (preds, actuals) => Math.exp(median(preds.map((p, i) => Math.abs(Math.log(p / actuals[i])))));
const brier = (probs, y) => probs.reduce((t, p, i) => t + (p - y[i]) ** 2, 0) / probs.length;
const quantile = (sorted, f) => sorted[Math.floor(f * (sorted.length - 1))];

// --- value model
const sizeOnly = (p) => [1, Math.log(Math.max(p.tvl_usd, 1))];
const sizeChains = (p) => [1, Math.log(Math.max(p.tvl_usd, 1)), Math.log(Math.max(p.chains.length, 1))];
const sizeYears = (p) => [1, Math.log(Math.max(p.tvl_usd, 1)), Math.log(1 + (ageDays(p) ?? CFG.unknown_age_days) / 365)];
const sizeGrowth = (p) => [1, Math.log(Math.max(p.tvl_usd, 1)), clamp(finite(p.change_7d, 0), -60, 120) / 100];
function fitValue(train, features, shrink) {
  const beta = ols(train.map(features), train.map((p) => Math.log(p.mcap_usd)));
  const sums = new Map(), ns = new Map();
  for (const p of train) {
    const c = p.category || '(none)';
    sums.set(c, (sums.get(c) || 0) + (Math.log(p.mcap_usd) - dot(beta, features(p))));
    ns.set(c, (ns.get(c) || 0) + 1);
  }
  const effects = new Map();
  for (const [c, s] of sums) effects.set(c, Number.isFinite(shrink) ? s / (ns.get(c) + shrink) : 0);
  return { beta, effects, features };
}
const predictValue = (fit, p) => Math.exp(dot(fit.beta, fit.features(p)) + (fit.effects.get(p.category || '(none)') || 0));
function valueTests(comps, features, shrink) {
  const loo = missFactor(comps.map((p, i) => predictValue(fitValue(comps.filter((_, j) => j !== i), features, shrink), p)), comps.map((p) => p.mcap_usd));
  const dated = comps.filter((p) => p.listed_at).sort((a, b) => (a.listed_at < b.listed_at ? -1 : a.listed_at > b.listed_at ? 1 : bySlugAsc(a, b)));
  const half = Math.floor(dated.length / 2), wfFit = fitValue(dated.slice(0, half), features, shrink);
  const wf = missFactor(dated.slice(half).map((p) => predictValue(wfFit, p)), dated.slice(half).map((p) => p.mcap_usd));
  return { loo, wf };
}

// --- odds model
function categoryShares(train, shrink) {
  const base = train.filter(hasToken).length / train.length, sums = new Map(), ns = new Map();
  for (const p of train) {
    const c = p.category || '(none)';
    ns.set(c, (ns.get(c) || 0) + 1);
    sums.set(c, (sums.get(c) || 0) + (hasToken(p) ? 1 : 0));
  }
  const shares = new Map();
  for (const [c, n] of ns) shares.set(c, (sums.get(c) + shrink * base) / (n + shrink));
  return { shares, base };
}
const oddsAge = (p) => [1, Math.log(1 + (ageDays(p) ?? CFG.unknown_age_days) / 365)];
const oddsAgeCat = (p, sh, base) => [...oddsAge(p), sh.get(p.category || '(none)') ?? base];
const oddsAgeCatSize = (p, sh, base) => [...oddsAgeCat(p, sh, base), Math.log(Math.max(p.tvl_usd, 1))];
const oddsFull = (p, sh, base) => [...oddsAgeCatSize(p, sh, base), clamp(finite(p.change_7d, 0), -60, 120) / 100];
const oddsPlusChains = (p, sh, base) => [...oddsFull(p, sh, base), Math.log(Math.max(p.chains.length, 1))];
function oddsTests(peers, features) {
  const bySlug = [...peers].sort(bySlugAsc), probs = new Array(bySlug.length).fill(0);
  for (let f = 0; f < 10; f++) {
    const train = bySlug.filter((_, i) => i % 10 !== f);
    const { shares, base } = categoryShares(train, CFG.odds_category_shrink);
    const beta = fitLogit(train.map((p) => features(p, shares, base)), train.map((p) => (hasToken(p) ? 1 : 0)), CFG.odds_ridge);
    bySlug.forEach((p, i) => { if (i % 10 === f) probs[i] = sigmoid(dot(beta, features(p, shares, base))); });
  }
  const dated = [...peers].sort((a, b) => (a.listed_at < b.listed_at ? -1 : a.listed_at > b.listed_at ? 1 : bySlugAsc(a, b)));
  const half = Math.floor(dated.length / 2), train = dated.slice(0, half);
  const { shares, base } = categoryShares(train, CFG.odds_category_shrink);
  const beta = fitLogit(train.map((p) => features(p, shares, base)), train.map((p) => (hasToken(p) ? 1 : 0)), CFG.odds_ridge);
  const wf = brier(dated.slice(half).map((p) => sigmoid(dot(beta, features(p, shares, base)))), dated.slice(half).map((p) => (hasToken(p) ? 1 : 0)));
  return { tenFold: brier(probs, bySlug.map((p) => (hasToken(p) ? 1 : 0))), wf };
}

// --- farm plans and economics (same templates as lib/model.ts)
const chainOf = (p) => (p.chains.length ? p.chains[0] : 'its main chain');
function gasPerTx(chain) {
  const c = chain.toLowerCase();
  if (c === 'ethereum') return 9;
  if (c === 'solana') return 0.05;
  if (c === 'bitcoin') return 3;
  if (c === 'tron') return 1;
  if (['arbitrum', 'base', 'optimism', 'polygon', 'avalanche', 'binance', 'bnb smart chain', 'hyperliquid l1', 'monad', 'ink', 'pharos', 'linea', 'scroll', 'mantle', 'sei', 'sui', 'aptos'].includes(c)) return 0.4;
  return 0.8;
}
const holdDaysFor = (age) => (age === null ? 45 : age < 180 ? 60 : age < 365 ? 45 : 30);
function actionFor(p, capital, chain) {
  const c = (p.category || '').toLowerCase(), name = p.name;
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
function farmSteps(p, age, ticket, weeks) {
  const chain = chainOf(p), gas = gasPerTx(chain), hold = Math.max(holdDaysFor(age), weeks * 7);
  const money = (n) => (n < 1 ? '$' + n.toFixed(2) : '$' + Math.round(n));
  return [
    { when: 'Day 0', text: `Use a fresh wallet on ${chain} that holds only the funds you plan to farm, and keep its seed phrase offline.`, cost: `${money(gas)} of gas for the first transaction`, time: '5 minutes', gas, minutes: 5 },
    { when: 'Day 0', text: actionFor(p, ticket, chain), cost: `$${ticket} of capital and about ${money(gas)} of gas`, time: '15 minutes to set up', gas, minutes: 15 },
    { when: `Weekly ×${weeks}`, text: 'Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote, so activity spans the whole window.', cost: `about ${money(gas)} of gas a week`, time: '10 minutes a week', gas: gas * weeks, minutes: 10 * weeks },
    { when: 'Hold', text: `Keep the position open for at least ${hold} days so the activity is counted in more than one snapshot.`, cost: `the $${ticket} stays in the position`, time: `${hold} days`, gas: 0, minutes: 0 },
    { when: 'Check', text: "Open the protocol's own points or rewards page and claim only from a link it publishes; never pay to claim.", cost: 'no fee to check', time: '10 minutes', gas: 0, minutes: 10 },
    { when: 'Log', text: 'Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it.', cost: 'nothing but the log', time: '5 minutes', gas: 0, minutes: 5 },
    { when: 'Exit', text: "After the hold, withdraw and check the claim window again; a token, if one is ever issued, is claimed from the protocol's own announcement.", cost: `about ${money(gas)} of gas to withdraw`, time: '15 minutes', gas, minutes: 15 },
  ];
}
function farmEconomics(p, implied, age, sc) {
  const steps = farmSteps(p, age, sc.ticket, sc.weeks);
  const gas = steps.reduce((t, s) => t + s.gas, 0), hours = steps.reduce((t, s) => t + s.minutes, 0) / 60;
  const expected = implied * sc.share * (sc.ticket / Math.max(p.tvl_usd, 1));
  const charge = sc.ticket * CFG.tbill_rate * (sc.weeks / 52);
  const net = expected - gas - charge, perHour = hours > 0 ? net / hours : 0;
  const verdict = net > 0 && perHour >= CFG.farm_per_hour_usd ? 'FARM' : net > 0 ? 'MARGINAL' : 'SKIP';
  return { expected, gas, charge, net, hours, perHour, verdict, steps };
}

// --- refit everything and rebuild the board
const P = R.protocols;
const comps = P.filter(isComp);
const peers = P.filter((p) => p.listed_at && setAsideReason(p) === null);
const datedComps = comps.filter((p) => p.listed_at).sort((a, b) => (a.listed_at < b.listed_at ? -1 : a.listed_at > b.listed_at ? 1 : bySlugAsc(a, b)));
const halfC = Math.floor(datedComps.length / 2);
const flatLoo = missFactor(comps.map((p, i) => median(comps.filter((_, j) => j !== i).map((q) => q.mcap_usd / q.tvl_usd)) * p.tvl_usd), comps.map((p) => p.mcap_usd));
const flatWf = missFactor(datedComps.slice(halfC).map((p) => median(datedComps.slice(0, halfC).map((q) => q.mcap_usd / q.tvl_usd)) * p.tvl_usd), datedComps.slice(halfC).map((p) => p.mcap_usd));
const sizeT = valueTests(comps, sizeOnly, Infinity);
const catT = valueTests(comps, sizeOnly, CFG.category_shrink);
const chainsT = valueTests(comps, sizeChains, CFG.category_shrink);
const yearsT = valueTests(comps, sizeYears, CFG.category_shrink);
const growthT = valueTests(comps, sizeGrowth, CFG.category_shrink);
const controlT = valueTests(comps, (p) => [1, Math.log(Math.max(p.tvl_usd, 1)), p.name.length / 20], CFG.category_shrink);
const valueFit = fitValue(comps, sizeOnly, CFG.category_shrink);
const looPreds = comps.map((p, i) => predictValue(fitValue(comps.filter((_, j) => j !== i), sizeOnly, CFG.category_shrink), p));
const looResid = comps.map((p, i) => Math.log(p.mcap_usd) - Math.log(looPreds[i])).sort((a, b) => a - b);
const factors = { p10: Math.exp(quantile(looResid, 0.1)), p25: Math.exp(quantile(looResid, 0.25)), p75: Math.exp(quantile(looResid, 0.75)), p90: Math.exp(quantile(looResid, 0.9)) };
const wfFitV = fitValue(datedComps.slice(0, halfC), sizeOnly, CFG.category_shrink);
const wfTrainResid = datedComps.slice(0, halfC).map((p) => Math.log(p.mcap_usd) - Math.log(predictValue(wfFitV, p))).sort((a, b) => a - b);
const wfTestResid = datedComps.slice(halfC).map((p) => Math.log(p.mcap_usd) - Math.log(predictValue(wfFitV, p)));
const coverage = (resid, lo, hi) => resid.filter((r) => r >= lo && r <= hi).length / resid.length;
const looResidRaw = comps.map((p, i) => Math.log(p.mcap_usd) - Math.log(looPreds[i]));
const honesty = {
  loo25: coverage(looResidRaw, quantile(looResid, 0.25), quantile(looResid, 0.75)),
  loo10: coverage(looResidRaw, quantile(looResid, 0.1), quantile(looResid, 0.9)),
  wf25: coverage(wfTestResid, quantile(wfTrainResid, 0.25), quantile(wfTrainResid, 0.75)),
  wf10: coverage(wfTestResid, quantile(wfTrainResid, 0.1), quantile(wfTrainResid, 0.9)),
  wf3x: wfTestResid.filter((r) => Math.abs(r) <= Math.log(3)).length / wfTestResid.length,
};
const baseRate = peers.filter(hasToken).length / peers.length;
const baseBrier = brier(peers.map(() => baseRate), peers.map((p) => (hasToken(p) ? 1 : 0)));
const oddsLadder = [
  { term: '+ age, years listed (log)', ...oddsTests(peers, oddsAge), kept: true },
  { term: '+ category token share, shrunk', ...oddsTests(peers, oddsAgeCat), kept: true },
  { term: '+ size, log TVL', ...oddsTests(peers, oddsAgeCatSize), kept: true },
  { term: '+ 7-day growth', ...oddsTests(peers, oddsFull), kept: true },
  { term: '+ chain count, log', ...oddsTests(peers, oddsPlusChains), kept: false },
];
const { shares: oddShares, base: oddBase } = categoryShares(peers, CFG.odds_category_shrink);
const oddsBeta = fitLogit(peers.map((p) => oddsFull(p, oddShares, oddBase)), peers.map((p) => (hasToken(p) ? 1 : 0)), CFG.odds_ridge);
const tokenOdds = (p) => sigmoid(dot(oddsBeta, oddsFull(p, oddShares, oddBase)));

const lanes = {};
for (const p of P) lanes[laneOf(p)] = (lanes[laneOf(p)] || 0) + 1;
const scored = P.filter((p) => ['ranked-watchlist', 'ranked-early', 'ranked-offlist'].includes(laneOf(p)))
  .map((p) => {
    const lane = laneOf(p), launch = predictValue(valueFit, p);
    const odds = lane === 'ranked-offlist' ? tokenOdds(p) * CFG.offlist_odds_factor : tokenOdds(p);
    return { p, lane, launch, odds, implied: launch * odds, lo: launch * factors.p25 * odds, hi: launch * factors.p75 * odds, age: ageDays(p) };
  })
  .sort((a, b) => b.implied - a.implied || bySlugAsc(a.p, b.p));
const rankByHi = new Map([...scored].sort((a, b) => b.hi - a.hi || bySlugAsc(a.p, b.p)).map((s, i) => [s.p.slug, i + 1]));
const rankByLo = new Map([...scored].sort((a, b) => b.lo - a.lo || bySlugAsc(a.p, b.p)).map((s, i) => [s.p.slug, i + 1]));
const rows = scored.map((s, i) => ({
  ...s, rank: i + 1, impliedUsd: Math.max(1, Math.round(s.implied)),
  launchUsd: Math.max(1, Math.round(s.launch)),
  loUsd: Math.max(1, Math.round(s.lo)), hiUsd: Math.max(1, Math.round(s.hi)),
  rankLo: Math.min(rankByHi.get(s.p.slug), rankByLo.get(s.p.slug)),
  rankHi: Math.max(rankByHi.get(s.p.slug), rankByLo.get(s.p.slug)),
}));
function boardChecksum(rs) {
  let h = 0x811c9dc5;
  const text = rs.map((r) => `${r.p.slug}:${r.rank}:${r.impliedUsd};`).join('');
  for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
  return h.toString(16).padStart(8, '0');
}
const myChecksum = boardChecksum(rows);

// --- formatting (manual grouping: no locale dependence, same bytes everywhere)
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function grouped(n) {
  const neg = n < 0, s = String(Math.abs(Math.round(n)));
  return (neg ? '-' : '') + s.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}
function fmtUsd(n) {
  const a = Math.abs(n);
  if (a >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
  if (a >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
  if (a >= 1e3) return '$' + (n / 1e3).toFixed(1) + 'K';
  return '$' + grouped(n);
}
const fmtFull = (n) => '$' + grouped(n);
const fmtPct = (x) => (x === null || x === undefined ? 'n/a' : (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(1) + '%');
const fmtAge = (d) => (d === null ? 'unrecorded' : d < 365 ? d + ' d' : (d / 365).toFixed(1) + ' yr');
const fmtX = (x) => '×' + x.toFixed(2);

// --- state
const qs = new URLSearchParams(location.search);
const state = {
  lane: qs.get('lane') || 'all',
  verdict: qs.get('verdict') || 'all',
  q: '',
  category: '',
  chain: '',
  ticket: Number(qs.get('ticket')) || CFG.default_ticket_usd,
  share: (Number(qs.get('share')) || CFG.default_drop_share * 100) / 100,
  weeks: Number(qs.get('weeks')) || CFG.default_horizon_weeks,
  sortKey: 'rank',
  sortDir: 1,
  pinnedOnly: false,
  selected: null,
};
let pins = new Set();
try { pins = new Set(JSON.parse(localStorage.getItem('launch-radar-pins') || '[]')); } catch { pins = new Set(); }
const savePins = () => { try { localStorage.setItem('launch-radar-pins', JSON.stringify([...pins])); } catch { /* file:// may refuse */ } };

const $ = (id) => document.getElementById(id);
const scenario = () => ({ ticket: state.ticket, share: state.share, weeks: state.weeks });
const econOf = (r) => farmEconomics(r.p, r.impliedUsd, r.age, scenario());

// --- header stamp + KPIs
$('stamp').textContent = `DefiLlama snapshot ${AS_OF} · ${P.length} protocols · model ${R.model_version} refitted in this browser · offline`;
function renderKpis() {
  const counts = { FARM: 0, MARGINAL: 0, SKIP: 0 };
  for (const r of rows) counts[econOf(r).verdict]++;
  const cards = [
    { label: 'Walk-forward miss', big: `${fmtX(catT.wf)} <span class="vs">vs ${fmtX(flatWf)} flat</span>`, sub: `${comps.length} traded tokens; LOO ${fmtX(catT.loo)}` },
    { label: 'Range honesty', big: `${Math.round(honesty.wf25 * 100)}% · ${Math.round(honesty.wf10 * 100)}%`, sub: 'later caps in P25–P75 · P10–P90 (stated 50% · 80%)' },
    { label: 'Token odds Brier', big: `${oddsLadder[3].wf.toFixed(3)} <span class="vs">vs ${baseBrier.toFixed(3)}</span>`, sub: `walk-forward; ten-fold ${oddsLadder[3].tenFold.toFixed(3)}` },
    { label: 'Terms kept', big: '2 of 6 · 4 of 5', sub: 'value · odds; rest shown below, not used' },
    { label: 'Worth farming', big: `${counts.FARM} <span class="vs">of ${rows.length}</span>`, sub: `beats T-bill + $${CFG.farm_per_hour_usd}/h; ${counts.MARGINAL} marginal` },
    { label: 'Watchlist ranked', big: `${lanes['ranked-watchlist']} / ${R.watchlist.length}`, sub: `+ ${lanes['ranked-early']} early, ${lanes['ranked-offlist']} off-list` },
  ];
  $('kpis').innerHTML = cards.map((c) => `<div class="kpi"><p class="label">${c.label}</p><b>${c.big}</b><p class="sub">${c.sub}</p></div>`).join('');
  return counts;
}

// --- protocol accounting strip
const LANE_META = [
  ['ranked-watchlist', 'Ranked · watchlist', '#7c6cf0'],
  ['ranked-early', 'Ranked · early, below the floor', '#3fb68b'],
  ['ranked-offlist', 'Ranked · off-list, above the floor', '#e3b341'],
  ['token-priced', 'Token trades, priced comp', '#58a6ff'],
  ['token-nocap', 'Token recorded, no usable cap', '#5b6b80'],
  ['out-exchange', 'Set aside, exchange', '#8b98a9'],
  ['out-bridge', 'Set aside, bridge', '#6e7f95'],
  ['out-staked', 'Set aside, staked / wrapped form', '#4d5a6d'],
  ['out-versioned', 'Set aside, versioned pool', '#39434f'],
];
function renderLedger() {
  $('ledger-total').textContent = P.length;
  $('ledger-bar').innerHTML = LANE_META.map(([k, , color]) => `<div style="flex:${lanes[k] || 0};background:${color}" title="${k}: ${lanes[k] || 0}"></div>`).join('');
  $('ledger-legend').innerHTML = LANE_META.map(([k, label, color]) => `<li><span class="sw" style="background:${color}"></span>${label} <b>${lanes[k] || 0}</b></li>`).join('');
}

// --- integrity strip: this table recomputed here vs main.ts's board.json
function renderIntegrity() {
  const total = rows.reduce((t, r) => t + r.impliedUsd, 0);
  const ranksOk = rows.every((r, i) => r.rank === i + 1 && (i === 0 || r.impliedUsd <= rows[i - 1].impliedUsd));
  const wlOk = R.watchlist.every((s) => rows.some((r) => r.p.slug === s));
  const ledgerSum = Object.values(lanes).reduce((a, b) => a + b, 0);
  const checks = [
    [`this table = board.json: ${rows.length} of ${R.board_rows} rows recomputed here`, rows.length === R.board_rows],
    [`ranks 1–${rows.length} in order, values never rise`, ranksOk],
    [`totals equal: ${fmtFull(total)}`, total === R.board_total_implied],
    [`checksum ${myChecksum} = main.ts`, myChecksum === R.board_checksum],
    [`watchlist ${R.watchlist.length} of ${R.watchlist.length} ranked`, wlOk],
    [`ledger ${ledgerSum} of ${P.length} protocols`, ledgerSum === P.length],
  ];
  $('integrity').innerHTML = checks.map(([t, ok]) => `<span class="${ok ? 'ok' : 'bad'}">${ok ? '✓' : '✗'} ${t}</span>`).join('');
}

// --- evidence panel
function ladderTable(el, head, rowsHtml) {
  el.innerHTML = `<thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rowsHtml}</tbody>`;
}
function renderEvidence() {
  $('value-title').textContent = `Value if a token launches, typical miss, ${comps.length} traded tokens`;
  const vRows = [
    ['flat median multiple of TVL', flatLoo, flatWf, 'baseline'],
    ['+ size curve, ln TVL', sizeT.loo, sizeT.wf, 'kept'],
    [`+ category effect, ridge ${CFG.category_shrink}`, catT.loo, catT.wf, 'kept'],
    ['+ chain count, ln', chainsT.loo, chainsT.wf, 'tested, not kept'],
    ['+ years listed, ln', yearsT.loo, yearsT.wf, 'tested, not kept'],
    ['+ 7-day growth', growthT.loo, growthT.wf, 'tested, not kept'],
    ['+ control: name length', controlT.loo, controlT.wf, 'must not help'],
  ];
  ladderTable($('value-ladder'), ['Term, added in order', 'Leave-one-out', 'Walk-forward', ''], vRows.map(([t, l, w, n]) =>
    `<tr><td>${t}</td><td>${fmtX(l)}</td><td>${fmtX(w)}</td><td class="${n === 'kept' ? 'kept' : 'notkept'}">${n}</td></tr>`).join(''));
  $('odds-title').textContent = `Token odds, Brier score, ${peers.length} peers (${peers.filter(hasToken).length} record a token)`;
  const oRows = [
    ['base rate of peers', baseBrier, baseBrier, 'baseline'],
    ...oddsLadder.map((r) => [r.term, r.tenFold, r.wf, r.kept ? 'kept' : 'tested, not kept']),
  ];
  ladderTable($('odds-ladder'), ['Term, added in order', 'Ten-fold', 'Walk-forward', ''], oRows.map(([t, l, w, n]) =>
    `<tr><td>${t}</td><td>${l.toFixed(3)}</td><td>${w.toFixed(3)}</td><td class="${n === 'kept' ? 'kept' : 'notkept'}">${n}</td></tr>`).join(''));
  ladderTable($('range-table'), ['Share of real caps', 'Leave-one-out', 'Walk-forward'], [
    ['within ×3 of the model', 'n/a', Math.round(honesty.wf3x * 100) + '%'],
    ['inside P25–P75, stated 50%', Math.round(honesty.loo25 * 100) + '%', Math.round(honesty.wf25 * 100) + '%'],
    ['inside P10–P90, stated 80%', Math.round(honesty.loo10 * 100) + '%', Math.round(honesty.wf10 * 100) + '%'],
  ].map(([t, l, w]) => `<tr><td>${t}</td><td>${l}</td><td>${w}</td></tr>`).join(''));
  const a = valueFit.beta[0], b = valueFit.beta[1];
  const effs = [...valueFit.effects.entries()].sort((x, y) => y[1] - x[1]);
  $('fitted-line').textContent =
    `Fitted: cap at $100M TVL ≈ ${fmtUsd(Math.exp(a + b * Math.log(1e8)))}; slope ln ${b.toFixed(2)}; category ×${Math.exp(effs[effs.length - 1][1]).toFixed(2)}–×${Math.exp(effs[0][1]).toFixed(2)}. Odds logits: years ${oddsBeta[1] >= 0 ? '+' : ''}${oddsBeta[1].toFixed(2)}, share ${oddsBeta[2] >= 0 ? '+' : ''}${oddsBeta[2].toFixed(2)}, ln TVL ${oddsBeta[3] >= 0 ? '+' : ''}${oddsBeta[3].toFixed(2)}, growth ${oddsBeta[4] >= 0 ? '+' : ''}${oddsBeta[4].toFixed(2)}.`;
  $('reading-line').textContent =
    `Reading it: 7-day growth and age fail to price a token better, so the value model leaves them out; both help tell which peers record a token, so they enter through the odds. ` +
    `The odds are the peers' record (${peers.filter(hasToken).length} of ${peers.length} record a token, more with each year listed), not a forecast: this page never says a token will launch.`;
  $('scatter').innerHTML = scatterSvg(null);
}

// --- scatter: cap vs TVL, log-log, fitted curve + P25–P75 band
function scatterSvg(highlightSlug) {
  const W = 420, H = 104, padL = 44, padR = 8, padT = 6, padB = 22;
  const x0 = Math.log10(4e6), x1 = Math.log10(4e9), y0 = Math.log10(1e5), y1 = Math.log10(2e10);
  const X = (v) => padL + ((Math.log10(Math.max(v, 1)) - x0) / (x1 - x0)) * (W - padL - padR);
  const Y = (v) => H - padB - ((Math.log10(Math.max(v, 1)) - y0) / (y1 - y0)) * (H - padT - padB);
  const a = valueFit.beta[0], b = valueFit.beta[1];
  const curve = (mult) => {
    let d = '';
    for (let i = 0; i <= 24; i++) {
      const tvl = Math.pow(10, x0 + ((x1 - x0) * i) / 24);
      d += `${i ? 'L' : 'M'}${X(tvl).toFixed(1)},${Y(Math.exp(a + b * Math.log(tvl)) * mult).toFixed(1)}`;
    }
    return d;
  };
  const bandPts = curve(factors.p25).slice(1).split('L').filter(Boolean).reverse().join('L');
  const band = `${curve(factors.p75)}L${bandPts}Z`;
  const grid = [1e7, 1e8, 1e9].map((v) => `<line x1="${X(v)}" y1="${padT}" x2="${X(v)}" y2="${H - padB}" stroke="#232b38"/><text x="${X(v)}" y="${H - 8}" fill="#8b98a9" font-size="9" text-anchor="middle">$${v / 1e6}M</text>`).join('') +
    [1e6, 1e8, 1e10].map((v) => `<line x1="${padL}" y1="${Y(v)}" x2="${W - padR}" y2="${Y(v)}" stroke="#232b38"/><text x="${padL - 4}" y="${Y(v) + 3}" fill="#8b98a9" font-size="9" text-anchor="end">$${v >= 1e9 ? v / 1e9 + 'B' : v / 1e6 + 'M'}</text>`).join('');
  const compDots = comps.map((p) => `<circle cx="${X(p.tvl_usd).toFixed(1)}" cy="${Y(p.mcap_usd).toFixed(1)}" r="2" fill="#8b98a9" opacity=".7"/>`).join('');
  const boardDots = rows.map((r) => `<circle cx="${X(r.p.tvl_usd).toFixed(1)}" cy="${Y(r.launchUsd).toFixed(1)}" r="${r.p.slug === highlightSlug ? 5 : 2}" fill="${r.p.slug === highlightSlug ? '#e3b341' : '#58a6ff'}" opacity="${r.p.slug === highlightSlug ? 1 : .65}"/>`).join('');
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Cap against TVL scatter">${grid}<path d="${band}" fill="#58a6ff" opacity=".12"/><path d="${curve(1)}" fill="none" stroke="#58a6ff" stroke-width="1.5"/>${compDots}${boardDots}<text x="${W - padR}" y="${H - 8}" fill="#8b98a9" font-size="9" text-anchor="end">TVL →</text></svg>`;
}

// --- board table
const COLUMNS = [
  { key: 'pin', label: '', sortable: false },
  { key: 'rank', label: '#', sortable: true },
  { key: 'range', label: 'Range', sortable: false },
  { key: 'name', label: 'Protocol', sortable: true },
  { key: 'tvl', label: 'TVL', sortable: true },
  { key: 'change', label: '7D', sortable: true },
  { key: 'age', label: 'No-token age', sortable: true },
  { key: 'odds', label: 'Token odds', sortable: true },
  { key: 'launch', label: 'If it launches', sortable: true },
  { key: 'implied', label: 'Implied · P25–P75', sortable: true },
  { key: 'verdict', label: 'Verdict', sortable: false },
  { key: 'perhour', label: 'Net / hour', sortable: true },
  { key: 'plan', label: 'Farm plan', sortable: false },
];
const laneBadge = (lane) =>
  lane === 'ranked-watchlist' ? '<span class="badge watch">Watchlist</span>' :
  lane === 'ranked-offlist' ? '<span class="badge off">Off-list · odds ×0.5</span>' :
  '<span class="badge early">Early</span>';
function planSummary(r) {
  const c = (r.p.category || '').toLowerCase();
  const kind = c.includes('curator') || c.includes('allocator') ? 'Curated vault' :
    c.includes('lend') || c.includes('cdp') ? 'Supply & hold' :
    c.includes('dex') || c.includes('yield') || c.includes('liquidity') ? 'Liquidity & hold' :
    c.includes('rwa') ? 'Tokenised asset' :
    c.includes('staking') || c.includes('restak') ? 'Stake & hold' :
    c.includes('stable') ? 'Mint & hold' : 'Deposit & hold';
  return `${kind} · $${grouped(state.ticket)} · ${Math.max(holdDaysFor(r.age), state.weeks * 7)} d · 7 steps`;
}
function visibleRows() {
  const q = state.q.trim().toLowerCase();
  let out = rows.filter((r) =>
    (state.lane === 'all' || r.lane === state.lane) &&
    (state.verdict === 'all' || econOf(r).verdict === state.verdict) &&
    (!state.pinnedOnly || pins.has(r.p.slug)) &&
    (!state.category || (r.p.category || '(none)') === state.category) &&
    (!state.chain || r.p.chains.includes(state.chain)) &&
    (!q || (r.p.name + ' ' + (r.p.category || '') + ' ' + r.p.chains.join(' ') + ' ' + r.p.slug).toLowerCase().includes(q)));
  const key = state.sortKey, dir = state.sortDir;
  const val = (r) => key === 'name' ? r.p.name.toLowerCase() : key === 'tvl' ? r.p.tvl_usd : key === 'change' ? finite(r.p.change_7d, -1e9) :
    key === 'age' ? (r.age ?? -1) : key === 'odds' ? r.odds : key === 'launch' ? r.launchUsd : key === 'implied' ? r.impliedUsd :
    key === 'perhour' ? econOf(r).perHour : r.rank;
  out.sort((a, b) => { const va = val(a), vb = val(b); return (va < vb ? -1 : va > vb ? 1 : bySlugAsc(a.p, b.p)) * dir; });
  return out;
}
function renderHead() {
  $('board-head').innerHTML = COLUMNS.map((c) => {
    const dirMark = state.sortKey === c.key ? ` <span class="dir">${state.sortDir === 1 ? '▲' : '▼'}</span>` : '';
    return `<th data-key="${c.key}" ${c.sortable ? 'tabindex="0" role="button" aria-label="Sort by ' + c.label + '"' : ''}>${c.label}${dirMark}</th>`;
  }).join('');
  document.querySelectorAll('#board-head th[data-key]').forEach((th) => {
    const col = COLUMNS.find((c) => c.key === th.dataset.key);
    if (!col || !col.sortable) return;
    const go = () => {
      if (state.sortKey === col.key) state.sortDir *= -1;
      else { state.sortKey = col.key; state.sortDir = col.key === 'name' || col.key === 'rank' ? 1 : -1; }
      renderBoard();
    };
    th.addEventListener('click', go);
    th.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
  });
}
function whisker(r) {
  const lo = Math.log(Math.max(r.loUsd, 1)), hi = Math.log(Math.max(r.hiUsd, 1)), mid = Math.log(Math.max(r.impliedUsd, 1));
  const all = rows.map((x) => Math.log(Math.max(x.hiUsd, 1)));
  const min = Math.log(1000), max = Math.max(...all);
  const pc = (v) => clamp(((v - min) / (max - min)) * 100, 0, 100).toFixed(1);
  return `<span class="whisker"><span class="track"></span><span class="band" style="left:${pc(lo)}%;width:${Math.max(pc(hi) - pc(lo), 1)}%"></span><span class="dot" style="left:${pc(mid)}%"></span></span>`;
}
function renderBoard() {
  renderHead();
  const vis = visibleRows();
  $('board-body').innerHTML = vis.map((r) => {
    const e = econOf(r), chg = r.p.change_7d;
    return `<tr data-slug="${esc(r.p.slug)}" class="${state.selected === r.p.slug ? 'sel' : ''}" tabindex="0">
      <td class="pin"><button class="star ${pins.has(r.p.slug) ? 'on' : ''}" data-pin="${esc(r.p.slug)}" aria-label="Pin ${esc(r.p.name)}" aria-pressed="${pins.has(r.p.slug)}">★</button></td>
      <td class="n" data-l="Rank">${r.rank}</td>
      <td class="n" data-l="Range">${r.rankLo}–${r.rankHi}</td>
      <td class="proto"><span class="proto-name">${esc(r.p.name)}</span>${laneBadge(r.lane)}<span class="sub">${esc(r.p.category || 'No category')} · ${esc(r.p.chains[0] || 'no chain')}${r.p.chains.length > 1 ? ' +' + (r.p.chains.length - 1) : ''}</span></td>
      <td class="n" data-l="TVL">${fmtUsd(r.p.tvl_usd)}</td>
      <td class="n ${chg !== null && chg < 0 ? 'neg' : 'pos'}" data-l="7D">${fmtPct(chg)}</td>
      <td class="n" data-l="No-token age">${fmtAge(r.age)}</td>
      <td class="n" data-l="Token odds"><span class="oddsbar"><i style="width:${(r.odds * 100).toFixed(0)}%"></i></span>${Math.round(r.odds * 100)}%</td>
      <td class="n" data-l="If it launches">${fmtUsd(r.launchUsd)}</td>
      <td class="n" data-l="Implied">${fmtUsd(r.impliedUsd)}<span class="sub">${fmtUsd(r.loUsd)}–${fmtUsd(r.hiUsd)}</span>${whisker(r)}</td>
      <td data-l="Verdict"><span class="chip ${e.verdict}">${e.verdict}</span> <span class="num">${e.net >= 0 ? '+' : '−'}$${grouped(Math.abs(e.net))}</span><span class="sub">${fmtUsd(e.expected)} drop − ${fmtUsd(e.gas + e.charge)} fees</span></td>
      <td class="n" data-l="Net / hour">${e.perHour >= 0 ? '+' : '−'}$${grouped(Math.abs(e.perHour))}</td>
      <td data-l="Farm plan">${esc(planSummary(r))}</td>
    </tr>`;
  }).join('');
  $('empty').hidden = vis.length > 0;
  const totalImplied = vis.reduce((t, r) => t + r.impliedUsd, 0);
  $('count').textContent = `${vis.length} of ${rows.length} rows · ${fmtUsd(totalImplied)} implied`;
  document.querySelectorAll('#board-body tr').forEach((tr) => {
    tr.addEventListener('click', (ev) => { if (ev.target.closest('[data-pin]')) return; openDetail(tr.dataset.slug); });
    tr.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') openDetail(tr.dataset.slug); });
  });
  document.querySelectorAll('[data-pin]').forEach((btn) => btn.addEventListener('click', () => {
    const slug = btn.dataset.pin;
    pins.has(slug) ? pins.delete(slug) : pins.add(slug);
    savePins();
    renderBoard();
  }));
}

// --- detail drawer
function openDetail(slug) {
  const r = rows.find((x) => x.p.slug === slug);
  if (!r) return;
  state.selected = slug;
  const p = r.p, e = econOf(r);
  const sizeCurve = Math.exp(valueFit.beta[0] + valueFit.beta[1] * Math.log(Math.max(p.tvl_usd, 1)));
  const catEff = valueFit.effects.get(p.category || '(none)') || 0;
  const catShare = oddShares.get(p.category || '(none)') ?? oddBase;
  const oddsRaw = tokenOdds(p);
  const budget = e.expected;
  $('drawer-body').innerHTML = `
    <h2>${esc(p.name)}</h2>
    <p class="meta">#${r.rank} of ${rows.length} (range ${r.rankLo}–${r.rankHi}) · ${esc(p.category || 'No category')} · ${esc(p.chains.join(', ') || 'no chain recorded')} · records no token on DefiLlama</p>
    <dl class="kv">
      <dt>TVL</dt><dd>${fmtFull(p.tvl_usd)}</dd>
      <dt>7-day change</dt><dd>${fmtPct(p.change_7d)}</dd>
      <dt>Listed</dt><dd>${p.listed_at || 'unrecorded'} (${fmtAge(r.age)} at snapshot)</dd>
      <dt>Lane</dt><dd>${r.lane.replace('ranked-', '')}</dd>
    </dl>
    <h3>Model breakdown</h3>
    <dl class="kv">
      <dt>Size curve at this TVL</dt><dd>${fmtUsd(sizeCurve)}</dd>
      <dt>Category effect (${esc(p.category || 'none')})</dt><dd>×${Math.exp(catEff).toFixed(2)}</dd>
      <dt>Launch value if a token launches</dt><dd class="total">${fmtUsd(r.launchUsd)}</dd>
      <dt>Odds: years listed ${((r.age ?? CFG.unknown_age_days) / 365).toFixed(1)} · category share ${Math.round(catShare * 100)}% · size · growth</dt><dd>${Math.round(oddsRaw * 100)}%</dd>
      ${r.lane === 'ranked-offlist' ? `<dt>Off-list discount (parent may be recorded)</dt><dd>×${CFG.offlist_odds_factor}</dd>` : ''}
      <dt>Token odds</dt><dd class="total">${Math.round(r.odds * 100)}%</dd>
      <dt>Implied value</dt><dd class="total">${fmtUsd(r.impliedUsd)}</dd>
      <dt>P25–P75 range</dt><dd>${fmtUsd(r.loUsd)} – ${fmtUsd(r.hiUsd)}</dd>
      <dt>P10–P90 range</dt><dd>${fmtUsd(r.launchUsd * factors.p10 * r.odds)} – ${fmtUsd(r.launchUsd * factors.p90 * r.odds)}</dd>
    </dl>
    <h3>On the fitted curve</h3>
    ${scatterSvg(p.slug)}
    <p class="scatter-cap">This protocol in amber, at its launch value; grey dots are the ${comps.length} traded tokens the curve was fitted on.</p>
    <h3>Farm plan, $${grouped(state.ticket)} over ${state.weeks} weeks</h3>
    <table class="plan"><thead><tr><th>When</th><th>Step</th><th>Cost</th><th>Time</th></tr></thead><tbody>
      ${e.steps.map((s) => `<tr><td class="when">${esc(s.when)}</td><td>${esc(s.text)}</td><td class="ct">${esc(s.cost)}</td><td class="ct">${esc(s.time)}</td></tr>`).join('')}
    </tbody></table>
    <p class="budget">Budget: expected drop <b>${fmtUsd(budget)}</b> (${Math.round(state.share * 100)}% of implied × deposit/TVL) − gas ${fmtUsd(e.gas)} − capital charge ${fmtUsd(e.charge)} (${Math.round(CFG.tbill_rate * 100)}%/yr, ${state.weeks} wk) = net <b>${e.net >= 0 ? '+' : '−'}${fmtUsd(Math.abs(e.net))}</b> over ${e.hours.toFixed(1)} h of work → <b>${e.perHour >= 0 ? '+' : '−'}$${grouped(Math.abs(e.perHour))}/h</b> · <span class="chip ${e.verdict}">${e.verdict}</span></p>
    <p class="risk">Risk notes: this protocol records no token on DefiLlama, not proof none exists. Implied value is this board's model claim, not a price and not a promise a token will exist. Claim only from links the protocol itself publishes; never pay to claim. Positions can lose value; nothing here is financial advice.</p>`;
  $('drawer').hidden = false;
  $('scrim').hidden = false;
  renderBoard();
}
function closeDetail() {
  $('drawer').hidden = true;
  $('scrim').hidden = true;
  state.selected = null;
  renderBoard();
}
$('drawer-close').addEventListener('click', closeDetail);
$('scrim').addEventListener('click', closeDetail);

// --- controls
function renderTabs() {
  const lanesDef = [['all', 'All'], ['ranked-watchlist', 'Watchlist'], ['ranked-early', 'Early (< $50M)'], ['ranked-offlist', 'Off-list']];
  $('lane-tabs').innerHTML = lanesDef.map(([k, label]) => {
    const n = k === 'all' ? rows.length : rows.filter((r) => r.lane === k).length;
    return `<button role="tab" data-lane="${k}" aria-selected="${state.lane === k}">${label} <span class="n">${n}</span></button>`;
  }).join('');
  document.querySelectorAll('#lane-tabs button').forEach((b) => b.addEventListener('click', () => { state.lane = b.dataset.lane; renderTabs(); renderBoard(); }));
  const counts = { FARM: 0, MARGINAL: 0, SKIP: 0 };
  for (const r of rows) counts[econOf(r).verdict]++;
  $('verdict-chips').innerHTML = [['all', 'All verdicts'], ['FARM', 'Farm'], ['MARGINAL', 'Marginal'], ['SKIP', 'Skip']].map(([k, label]) =>
    `<button data-verdict="${k}" aria-pressed="${state.verdict === k}">${label} <span class="n">${k === 'all' ? rows.length : counts[k]}</span></button>`).join('');
  document.querySelectorAll('#verdict-chips button').forEach((b) => b.addEventListener('click', () => { state.verdict = b.dataset.verdict; renderTabs(); renderBoard(); }));
}
function renderSelects() {
  const cats = [...new Set(rows.map((r) => r.p.category || '(none)'))].sort();
  $('category').innerHTML = '<option value="">All categories</option>' + cats.map((c) => `<option ${state.category === c ? 'selected' : ''}>${esc(c)}</option>`).join('');
  const chains = [...new Set(rows.flatMap((r) => r.p.chains))].sort();
  $('chain').innerHTML = '<option value="">All chains</option>' + chains.map((c) => `<option ${state.chain === c ? 'selected' : ''}>${esc(c)}</option>`).join('');
}
function resetAll() {
  Object.assign(state, { lane: 'all', verdict: 'all', q: '', category: '', chain: '', pinnedOnly: false, sortKey: 'rank', sortDir: 1 });
  $('q').value = '';
  $('pins-toggle').setAttribute('aria-pressed', 'false');
  renderSelects(); renderTabs(); renderBoard();
}
$('q').addEventListener('input', (e) => { state.q = e.target.value; renderBoard(); });
$('category').addEventListener('change', (e) => { state.category = e.target.value; renderBoard(); });
$('chain').addEventListener('change', (e) => { state.chain = e.target.value; renderBoard(); });
$('pins-toggle').addEventListener('click', (e) => { state.pinnedOnly = !state.pinnedOnly; e.currentTarget.setAttribute('aria-pressed', String(state.pinnedOnly)); renderBoard(); });
$('reset').addEventListener('click', resetAll);
$('empty-reset').addEventListener('click', resetAll);
function reprice() {
  state.ticket = Number($('ticket').value);
  state.share = Number($('share').value) / 100;
  state.weeks = Number($('weeks').value);
  $('share-val').textContent = $('share').value + '%';
  renderKpis(); renderTabs(); renderBoard();
  if (state.selected) openDetail(state.selected);
}
$('ticket').addEventListener('change', reprice);
$('share').addEventListener('input', reprice);
$('weeks').addEventListener('change', reprice);
function download(name, text, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}
$('csv').addEventListener('click', () => {
  const head = 'rank,slug,name,category,chains,tvl_usd,change_7d,age_days,token_odds,launch_value_usd,implied_value_usd,implied_lo_usd,implied_hi_usd,verdict,net_usd,net_per_hour_usd';
  const lines = visibleRows().map((r) => { const e = econOf(r); return [r.rank, r.p.slug, `"${r.p.name.replace(/"/g, '""')}"`, `"${(r.p.category || '').replace(/"/g, '""')}"`, `"${r.p.chains.join(';')}"`, r.p.tvl_usd, r.p.change_7d ?? '', r.age ?? '', r.odds.toFixed(4), r.launchUsd, r.impliedUsd, r.loUsd, r.hiUsd, e.verdict, e.net.toFixed(2), e.perHour.toFixed(2)].join(','); });
  download('launch-radar-board.csv', head + '\n' + lines.join('\n') + '\n', 'text/csv');
});
$('json').addEventListener('click', () => {
  const out = visibleRows().map((r) => { const e = econOf(r); return { rank: r.rank, slug: r.p.slug, name: r.p.name, implied_value_usd: r.impliedUsd, token_odds: round4(r.odds), launch_value_usd: r.launchUsd, verdict: e.verdict, net_usd: Math.round(e.net * 100) / 100, net_per_hour_usd: Math.round(e.perHour * 100) / 100 }; });
  download('launch-radar-board.json', JSON.stringify({ as_of: AS_OF, model: R.model_version, rows: out }, null, 1) + '\n', 'application/json');
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { closeDetail(); return; }
  const tag = (e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
  if (e.key === '/') { e.preventDefault(); $('q').focus(); }
  if (e.key === 'j' || e.key === 'k') {
    const vis = visibleRows();
    const idx = vis.findIndex((r) => r.p.slug === state.selected);
    const next = vis[clamp(idx + (e.key === 'j' ? 1 : -1), 0, vis.length - 1)];
    if (next) { state.selected = next.p.slug; renderBoard(); const tr = document.querySelector(`tr[data-slug="${next.p.slug}"]`); if (tr) tr.scrollIntoView({ block: 'nearest' }); }
  }
  if (e.key === 'Enter' && state.selected) openDetail(state.selected);
});

// --- boot
$('ticket').value = String(state.ticket);
$('share').value = String(Math.round(state.share * 100));
$('share-val').textContent = Math.round(state.share * 100) + '%';
$('weeks').value = String(state.weeks);
renderKpis();
renderLedger();
renderIntegrity();
renderEvidence();
renderSelects();
renderTabs();
renderBoard();
const detailSlug = qs.get('detail');
if (detailSlug) openDetail(detailSlug);
