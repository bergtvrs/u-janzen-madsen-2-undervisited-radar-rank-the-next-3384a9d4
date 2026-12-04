# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the Make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
by [bergtvrs](https://github.com/bergtvrs/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

Given a snapshot of Roblox games (total visits, favorites, session
length, age, and 14 days of daily visits), it ranks the under-25,000-visit
games most likely to pass 100,000 visits within the next 30 days.

## Method

1. **Robust trend fit, anti-spike.** Each game's daily visits are fitted
   in log space with ordinary least squares, then refitted up to three
   times after dropping days that sit more than ln(2.5) above the fit —
   one-day viral spikes are cut, steady growth survives. The fit gives a
   trend level, slope, last-day residual, and spike count.
2. **13 features** per game: fitted level and clamped slope (plus its
   square), favorite share, session length, age, distance to the 100k
   target, the platform's weekly drift (median 7-day log-slope of the
   established games), zero days, launch slope, last residual, dropped
   spikes, and a new-launch flag.
3. **Ensemble.** A fitted logistic model and a ridge projection of log
   30-day visits are blended 0.7 / 0.3 into one breakout probability.
4. **Monte Carlo list length.** The ranked games are simulated 4,000
   times (seeded PRNG) under the exact scoring rule, and the list length
   k (0–10) with the best expected score is picked — so a week with no
   likely breakout yields an empty list instead of guesses.

Deterministic (seeded randomness only), Node 22 stdlib only, no network,
well under the 2-second cap per case.

## Run

```sh
node main.ts
```

Reads the single `*.in` snapshot from `$MAKEFUN_INPUT_DIR` (default
`/input`) and writes `{"ranked": [...]}` to
`$MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`), creating the output
directory if needed.
