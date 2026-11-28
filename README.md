# Launch Radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/username9912/token-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/username9912/token-radar/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

A token launch radar built on the sealed DefiLlama snapshot of 2026-11-14 (758 protocols).
It ranks the protocols that record no token by implied value, where implied value is the
board's own model claim: launch value if a token launches, times token odds from the peers'
record. It is not a price and not a promise that a token will exist.

## The model

- **Launch value**: a cap curve (ln cap = a + b ln TVL + shrunk category effect) fitted on
  the snapshot's 115 priced tokens. Terms survive only if they lower held-out miss in both
  leave-one-out and walk-forward tests: the fitted curve misses by x3.12 / x2.26 against
  x5.08 / x4.75 for a flat median multiple.
- **Token odds**: a logistic fit on 379 dated stand-alone peers (189 record a token).
  Walk-forward Brier 0.216 against a 0.250 base rate.
- **Ranges**: P25 to P75 and P10 to P90 from leave-one-out residuals, with walk-forward
  coverage printed on the page (50% and 60% against stated 50% and 80%).
- **Farm verdicts**: FARM / MARGINAL / SKIP from net dollars per hour at a stated ticket,
  drop share and horizon, after gas and a 4% a year capital charge. The dashboard re-prices
  every row when the scenario changes.
- **Accounting**: all 758 snapshot protocols sit in exactly one lane on the page, and an
  integrity strip proves the page's table equals `board.json` (FNV-1a checksum).

## Run it

```
node main.ts --input <snapshot.json|directory>
```

Reads `/input/snapshot.json` by default, writes `board.json`, `data.js`, `dashboard/`,
`screenshots/` and `dossier.json` to `/output` (or `MAKEFUN_OUTPUT_DIR`). Node 22,
standard library only, fully offline and deterministic: two runs are byte-identical.

The dashboard (`dashboard/index.html`) is a static page with no network. It refits the
same model in the browser from the snapshot carried in `data.js`.

MIT licensed. Built for the make.fun token-radar-01 bounty.
