# Mahjong's rating settings: hand-over for hk-games (plan 2026-11-16 Task 43c)

For hk-games Task E22c, the server's deal rating. Written 2026-12-06 from Brian's two answers of
that day (Task 43 inbox) and the refit of queue job 859's 5,600 recorded bot hands at luck weight
2.2. Method and every figure: `docs/study-results/grading-template.md` §1-§4; machine-readable:
`runs/p13_grading/proposal.json`. The shared config was read at hk-games `797eb0d7`
(`shared/ratings.json`, `server/hkgames/elo.py`, `server/hkgames/luck.py`).

Brian, 2026-12-06: scale "b, same rule but can have adjustable config based on nature of the
game"; update "a, and I assume is already luck removed". So the rule is the one every game shares;
mahjong only needs its own values for the settings below.

## The settings mahjong needs

| setting | mahjong's value | in hk-games' shared config today |
|---|---|---|
| session length | **411 walls** (puts the best bot at 3,000 with random at -750) | `deal.sessionDealsByGame.mahjong` = 800: **holds it**, change the number |
| random's rating | -750 | `bots.mahjong.random` = -750: holds it |
| luck weight | **2.2** at every table | `deal.luckWeight` (base 1, slope 0): one rule for all games, capped at 1 by `min(1, ...)` in `server/hkgames/elo.py` `luck_weight`: **cannot hold it** |
| luck term | the distilled value head (`runs/p13_distill/value-distilled.mjnn`, from the drawer's view): each wall draw's value minus its mean over the tiles it could have been, plus the deal against 32 sampled hands, centred over the seats (`mahjong.teach.grading.luck.hand_luck`; about 60 batches of up to 34 forward passes a hand) | `deal.luck.mahjong` = `{level: hard, samples: 1}`, the seat's mean score when a reference bot replays the deal: **cannot hold it** (no method key, no model file, and the term follows the draws, so it is only known when the hand ends) |
| update form | wins and losses: 1 / 0.5 / 0 against each other seat on the luck-adjusted result (points minus 2.2 x luck) | `deal_matchups` + `pairwise_results` on `adjusted_scores`: holds it, once the weight and term above are mahjong's |
| k | **100** (4.93 points a hand at 411 walls) | `deal.k` = 20, one value for all games: **cannot hold a per-game k** |
| provisional k | **400 for a player's first 200 hands** (19.7 points a hand) | no hand-count rule; a new player's step comes from the Glicko deviation (`deal.deviation`, start 350, one setting for all games): **cannot hold it** |
| shown rating | `max(0, rating)` | `deal.shown`: holds it |

The update at k = 100 is Brian's fixed step; hk-games' deal update is Glicko's one-step update,
where `k` only sets the smallest deviation (`sqrt(k * 299.6 / (4 * 0.399))`: 61 at k = 20, 137 at
k = 100, 274 at k = 400). Whether mahjong's k = 400 for 200 hands is kept as a hand count or
expressed through the deviation is hk-games' call to bring to Brian; this repo did not measure the
deviation form.

## Every bot's rating (luck weight 2.2, 411 walls)

| bot here | spec | rating | 95 % range | weight 1, 443 walls (Task 43) |
|---|---|---:|---:|---:|
| random | `random` | -750 | pinned | -750 |
| easy | `efficiency` | -93 (shows 0) | [-334, 159] | -40 |
| medium | `defensive` | 2,206 | [1,972, 2,607] | 2,139 |
| hard | `value` | 2,280 | [2,046, 2,622] | 2,394 |
| expert-old | `pimc:samples=96,candidates=4` | 2,569 | [2,321, 2,894] | 2,594 |
| net-h24 | hour-24 self-play network (`runs/luckless/final.mjnn`) | 2,679 | [2,375, 2,991] | 2,700 |
| net | hour-72 self-play network (`runs/luckless48/final.mjnn`) | 2,824 | [2,583, 3,127] | 2,834 |
| expert | `netsearch` on the hour-72 network, 3 candidates, 128 samples, fast rollouts, belief net (`k3-n128-fast-full`) | 2,999 | [2,796, 3,249] | 3,000 |

`bots.mahjong` today has the levels random, easy, medium, hard and selfplay (big2's numbers as
placeholders). The first four map by name. `selfplay` takes the rating of whichever network the
app ships as `mahjong-selfplay.mjnn` (hour 24: 2,679; hour 72: 2,824); hk-games knows which.
`expert` has no level key yet.

## Figures that change with these settings

* Variance of a seat's result cut by 22.8 % (16.0 % at weight 1), on 27 of 28 pairings.
* Hands for +-100 on a player's rating: about 14,200 (+-300: about 1,600).
* The win-loss update settles above the fitted rating at tables with `random` or `easy` (a strong
  player finishes ahead of `random` on about 80 % of hands where the model says 72 %); Brian
  accepted this drift (option a).

## What hk-games must add

1. A per-game luck weight without the cap at 1 (mahjong 2.2; the other games stay at 1).
2. A per-game luck method: mahjong's distilled-head term, computed after the hand from its
   record, in place of the reference-bot replay.
3. A per-game k (mahjong 100).
4. A provisional rule for mahjong: k 400 for a player's first 200 hands, or its translation into
   the deviation settings (Brian's call).
5. Mahjong's bot ratings and session length (411) in `shared/ratings.json`, and a level key for
   `expert` if the app offers it.

## Grade lines, the best move and accuracy (plan Tasks 46d, 46e and 46f)

Brian, 2026-12-06, after Task 42c: "go for option (a) to swap and make steady picks and prices",
then "option (e) then" for the lines; later the same day, on the expert bot: "honestly the gap is
so small the smaller computational time is more valuable, maybe stick with k2-n64 search for
all" (expert bot, hint, review, EV); and on 2026-12-07, answering Task 46e's lines question:
"any EV related task must use steady". For `shared/puzzle-lines.json` (mahjong) and the review:

| setting | mahjong's value |
|---|---|
| the search | the steady search (Task 46f, as Task 46d built it): `k3-n64-fast-d4`, the network's top 3 moves, 64 rollouts each that stop 4 own turns ahead and read the distilled value head, the belief net dealing. It runs `hint`, `review` and `grade`, one search a decision, and gives every EV the app shows; a played move outside the three candidates is forced in. The `expert` level plays `k2-n64-fast-full` (rating **3,019**, `elo-ladder.md` §7; Task 46e) and prices nothing |
| best move | the steady search's highest mean |
| loss | the best move's EV minus the played move's, so never below 0 |
| lines (great / good / inaccuracy / mistake) | **0.5 / 2 / 6 / 9** points lost; a blunder from 9, derived for the steady search (§5.3). The 15 / 22.5 / 40 / 60 re-derived for `k2-n64-fast-full` (Task 46e) are not used |
| trivial | forced (one legal move) or flat (every scored move loses under 0.2 points or within 1.96 standard errors); no word, in no score |
| accuracy | `100 × exp(−loss / 8.66)` over a hand's graded moves (8.66 = 6 / ln 2, so the inaccuracy line scores 50) |

The engine carries the search and the lines in `crates/app-api/engine-settings.json`;
`runs/p13_grading/proposal.json` has the same line values (`lines`, `accuracy_s`). Figures for
these lines on the steady search: `grading-template.md` §5.3 (17-22 % of each band's graded moves
are "good"; the same word on a new seed 76 %). Figures on the app's `k2-n64-fast-full` search
(`runs/p13_grading/lines-k2.md`, from queue job 951's relabel of 825 hands;
`experiments/grading_lines_k2.py`): the full play-out search flags 90-94 % of decisions flat, its
noise is about 15 points, and the §5.3 rule gives 15 / 22.5 / 40 / 60; under (e) a quarter of
graded decisions read "blunder" and the same word on a new seed drops to 67 % (75 % under the
re-derived lines), so (e) does not fit this search. Brian, 2026-12-07, chose the steady search
for every EV (Task 46f); the puzzle file follows it (Task 44c).

Time: a graded decision on the steady search costs about 1.4 s of CPU in Node WebAssembly (median; 2.3 s at the 95th percentile;
2026-12-07), an estimated 4-7 s on a phone, about 70-110 s to review a hand. The app should run `hint`, `review`
and `grade` in the background so play is not held.
