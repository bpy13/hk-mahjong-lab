# Grade lines, the trivial flag, accuracy and the luck-removed rating (plan Tasks 43, 43b)

Status 2026-12-06: **§1-§4 written from queue job 859** (`hk-43-rating`, 21.5 thread-hours: 5,600
hands of the eight app bots and their luck terms); **§3-§4 refitted at luck weight 2.2 (Task 43c)**
on Brian's two answers of 2026-12-06 (the scale and luck weight: option b; the hand-by-hand update:
option a). Hand-over for hk-games: `docs/study-results/grading-handover.md`. The grade lines, trivial flag and accuracy
(§5) are Task 43b. The mahjong counterpart of big2's `docs/study-results/grading-template.md`.

Brian, 2026-11-28: "elo should be luck removal. The change in elo should be based on decision,
not point won", on a scale "spanning 0 to 3000+ for superhuman level (our expert)". Brian,
2026-12-02: "don't we already have luck removal? I need to see elo shift each game. If it's noisier
then simply shrink the step size", "best bot should still sit around 3000". Brian, 2026-12-03:
"let's go with distilled to handle the luck estimation".

## 1. The luck estimate (`python/mahjong/teach/grading/luck.py`)

Mahjong's chance events are the deal and every wall draw (front draws and the replacement draws
after a kong or a bonus tile; the engine replaces bonus tiles at once, so the draw that counts is
the playing tile that ends in the hand). Claims and discards are decisions and get no term.

Each event's luck is a four-seat vector: the value of the position after the event minus its mean
over everything the event could have brought, as the drawer sees it. The value is the distilled
value head (Task 40e, `runs/p13_distill/value-distilled.mjnn`: visible input only, trained to the
oracle critic's average over re-deals), read from the drawer's view and giving all four seats'
expected final points in one forward pass (`mahjong._core.net_values`).

* **Draw term**: the tiles the drawer could have drawn are the tiles hidden from them just before
  the draw (`drawluck.draw_pool`, the Task 40b pool); the mean is weighted by each tile's count,
  which is the chance of drawing it given what the drawer sees. From the drawer's view the tile
  is uniform over that pool, so the term's mean is exactly zero whatever anyone plays.
* **Start term**: at a seat's first turn its concealed tiles (the first draw included when the
  turn began with one) are compared with 32 hands of the same size cut at random from its tiles
  and the tiles hidden from it (`HkState.with_hand`), everything public unchanged; the sample mean
  stands in for the mean over every hand it could have been dealt. The first draw is folded into
  this term and not counted again. Sampling noise about 0.3 points against a score SD near 55.

Every term is centred over the four seats (the game is zero-sum); centring and the count-weighted
mean are linear, so the expectation stays zero. A seat's luck for the hand is the sum of its
terms; its **margin** is its score minus its luck. Not covered: the faan of a bonus tile drawn
(the head sees it as a declared flower, so its worth is in the next draw's value).

**Why this is unbiased.** The term's expectation is zero conditional on the drawer's view
before each event, for any play by anyone; so a player's expected margin equals their expected
score, equal bots come out equal with seats swapped, and a bot stronger than the network can rate
above it (the network's values only decide how much noise is removed, not who is ahead). Tests:
`python/tests/test_grading_luck.py` (the luck of the possible outcomes sums to zero; over 80
simulated hands under a stand-in value every seat's total averages to zero within noise; each
event is zero-sum).

**Cost.** About 60 draw terms a hand after the four start terms, up to 34 alternatives each, one
forward pass per alternative (1.4 ms unpinned in a batch): 2-3 s a hand pinned, 6.5 s from a
loaded worker shell. Task 40's term (4 self-play hands of the hour-72 network at temperature 1 a
wall) is computed beside it for the comparison.

## 2. The rating (`mahjong.teach.grading.chess`, driver `experiments/grading_rating.py`)

The shared chess-style config (big2 Task 68b): a seat's adjusted result is its points minus its
luck times the luck weight (mahjong 2.2, Brian, 2026-12-06: "b, same rule but can have adjustable
config based on nature of the game"; the shared config's weight is 1); seat `i` beats seat `j` over a session of `N` walls if its summed adjusted result
is higher, so the session win chance is `Phi(sqrt(N) mu / sigma)` and a 400-point gap is a 10 : 1
favourite; random is pinned at -750, the best bot is not pinned. Mahjong uses its own session
length (Brian, 2026-12-02, Task 40 inbox question 1): `N` is set so the best bot sits at 3,000
(a rating's gap to -750 grows with `sqrt(N)`). A player's rating after one hand moves by
`k / sqrt(N)` times the result minus its expectation against each other seat (`deal_update`);
the result is 1, 0.5 or 0 by whether the player's luck-adjusted result beat the seat's.

Games: the eight app bots (random, easy `efficiency`, medium `defensive`, hard `value`, the old
expert `pimc:samples=96,candidates=4`, the hour-24 and hour-72 networks, the new expert
`k3-n128-fast-full`), every pairing (28), 50 walls a pairing, ABAB with four rotations a wall,
every action recorded so the hand replays for its luck terms. Fits: raw points, Task 40's term,
the new term, and the new term's start and draw parts alone. Checks: each bot split into the
rotations where it sits in seats 0 and 2 and those where it sits in 1 and 3 (equal play must come
out equal); mean luck by seat and by bot (zero within noise); the variance cut of the seat
difference per pairing; hands for +-100 (`(1.96 * 299.6 / 100)^2 * N`, from the normal model, and
from each bot's bootstrap range); the hand-by-hand path of `net` and `medium` from 1500 under
k = 20, 100 and 400 (step, jitter of a steady player, hands to halfway).

## 3. Results (`runs/p13_grading/report.md`, queue job 859, 2026-12-06)

5,600 hands on 1,400 walls (28 pairings x 50 walls x 4 rotations), 57 draw terms a hand after the
four start terms; 11.4 thread-hours of play and 10.1 of luck terms (cpu lane, 8 threads, 22:18 to
01:04). The job's own report had a wrong seats-swapped column (one fit with `/A` and `/B` names,
where the B half floats free of the pin: `docs/known-issues.md`); the report stage was rerun from
the same hands with each half fitted apart. Nothing else changed.

### 3.1 Ratings

Luck weight 2.2 (Task 43c; the least-squares weight of these hands, 2.20). The session length that
puts `expert` at 3,000 is **411 walls** (at weight 1: 443; the shared config's 265 would put it at
2,260; raw points would need 519 walls, Task 40's term 758). Random pinned at -750; 95 % ranges by
a bootstrap over walls (200 resamples). The report's `report.md` also lists the start-only and
draws-only fits.

| bot (spec) | rating | 95 % range | weight 1 (443 walls, Task 43) | raw points (265) | Task 40 term (265) | new term (265) | half A | half B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | -750 | pinned | -750 | -750 | -750 | -750 | -750 | -750 |
| easy (`efficiency`) | -93 (shows 0) | [-334, 159] | -40 | -217 | -386 | -222 | -293 | 155 |
| medium (`defensive`) | 2,206 | [1,972, 2,607] | 2,139 | 1,282 | 857 | 1,623 | 2,434 | 2,208 |
| hard (`value`) | 2,280 | [2,046, 2,622] | 2,394 | 1,568 | 1,059 | 1,683 | 2,389 | 2,313 |
| expert-old (`pimc:samples=96,candidates=4`) | 2,569 | [2,321, 2,894] | 2,594 | 1,640 | 1,141 | 1,915 | 2,668 | 2,605 |
| net-h24 (hour-24 network) | 2,679 | [2,375, 2,991] | 2,700 | 1,738 | 1,246 | 2,003 | 2,795 | 2,689 |
| net (hour-72 network) | 2,824 | [2,583, 3,127] | 2,834 | 1,823 | 1,330 | 2,120 | 2,899 | 2,915 |
| expert (`k3-n128-fast-full`) | 2,999 | [2,796, 3,249] | 3,000 | 1,931 | 1,467 | 2,260 | 3,321 | 2,825 |

`expert` shows 2,999 because the session is a whole number of walls. Every rating moved less than
its range against weight 1; `hard` moved most (-114) and now sits 74 points above `medium`.

The ladder is a cliff and a shelf: `easy` to `medium` spans 2,300 points, `medium` to `expert` only
793, so the six bots from `medium` up sit within each other's ranges in neighbouring pairs (the
order is the same as Task 40's ladder and Task 42b's same-position loss). A 400-point gap is a
10 : 1 favourite over a 411-wall session.

**Checks** (weight 2.2). Half A (rotations 0 and 2) and half B (1 and 3), each a pinned fit of
2,800 hands, agree within the halves' ranges (about +-350): the largest gaps are `expert` 3,321 /
2,825, `easy` -293 / 155 and `medium` 2,434 / 2,208. Mean luck by seat is within 1.6 SE of zero at
every seat (+-0.15 points at weight 1), by bot within 2.1 SE (`medium` -0.39 +- 0.19, the rest
smaller; the weight scales a mean and its SE alike); seat means of the raw score are flat
(seats 0 and 2 against 1 and 3: -2.6 +- 1.6 points a hand).

### 3.2 The luck term against raw points and Task 40's term

| term | margin SD (score SD 52.0) | variance cut | pairings where the cut is positive |
|---|---:|---:|---:|
| new term at weight 2.2 (the rating) | 45.7 | **22.8 %** | 27 of 28 (median 21 %, up to 37 %; `easy`-`random` -6 %) |
| new term at weight 1 (Task 43) | 47.6 | 16.0 % | 28 of 28 (7-24 %) |
| draws only, weight 2.2 | 46.2 | 20.8 % | |
| start only, weight 2.2 | 51.4 | 2.2 % | |
| Task 40's term (4 self-play hands a wall) | 58.5 | -26.7 % | 2 of 28 |

The draw terms carry the cut; the start term (the deal against 32 sampled hands) adds little,
because a hand's start value is only weakly tied to its final score. Task 40's term raises the
variance: its 4 sampled self-play hands carry about 45 points of sampling noise a seat (Task 40 §5
already saw +7-13 % on three tables). The least-squares luck weight is 2.2: the distilled head
reads about half of a draw's real swing (the draw-luck study's values ran 12-15 points low).
Brian chose 2.2 (2026-12-06); the refit measures a 22.8 % cut. The one table that loses is
`easy` against `random` (-6 %), where both seats play near randomly and the head's values fit
least. The term's mean is zero at any weight, so the ratings stay unbiased either way.

**Hands for +-100.** Under the session model a rating from `n` hands against known opponents has
half-width `1.96 * 299.6 * sqrt(411) / sqrt(n)`: +-100 needs **14,171 hands**, +-300 needs 1,575
(weight 1: 15,275; raw points: 17,895). The bootstrap ranges above (+-250 at 1,400 hands a bot)
agree.

### 3.3 The per-hand model (what the app's update assumes)

`deal_update` treats one hand as a session of one: the chance of finishing a hand ahead of a seat
`gap` points lower is `Phi(gap / (299.6 * sqrt(411)))`. On the bots' hands (weight 2.2) that holds between
near-equals (within 1-5 points of the share on 17 pairings) and fails at wide gaps: the strong bots
finish ahead of `random` on 75-81 % of hands where the model says 69-73 %, and ahead of `easy` on
70-77 % where it says 65-69 % (a hand against a weak seat is many small wins and a few big losses,
so the win share outruns `mu / sigma`). A rating updated on wins and losses therefore settles where
the win share matches the model, not at the fitted rating: a player of `net`'s strength who played
only `random` would settle near 5,080, only `easy` near 4,940 (fitted 2,834). Each pairing's own
gap on the fit's scale (`mu / sigma`) sits a median 176 points (at most 579) from the fitted gap;
its win-share gap a median 755 (at most 2,248). These three figures are from the weight-1 fit and
were not rerun at 2.2.

### 3.4 A player's rating hand by hand

Two forms at k = 20, 100 and 400 on the bots' own 2,800 hands each (seeded random order, from
1,500 and from the fitted rating), at weight 2.2 and 411 walls: `win_loss` is the shared config's
`deal_update` (1 / 0.5 / 0 against each other seat on the luck-adjusted result, step
`k / sqrt(411)`); `margin` (a trial in the driver, not in the shared module) moves by the adjusted
seat difference over the pooled SD (75.4) minus the gap the ratings predict, at the step that
converges as fast (`0.40 * k / sqrt(411)`).

| player | k | form | step a hand | hands to halfway | settles at (fitted) | jitter SD | largest one-hand move |
|---|---:|---|---:|---:|---:|---:|---:|
| net | 20 | win_loss | 0.99 | not in 2,800 | 2,920 (2,824) | 39 | 1.3 |
| net | 100 | win_loss | 4.93 | 703 | 3,140 | 142 | 7.3 |
| net | 400 | win_loss | 19.7 | 234 | 3,354 | 345 | 31 |
| net | 100 | margin | 1.97 | 941 | 2,673 | 44 | 22 |
| net | 400 | margin | 7.87 | 434 | 2,568 | 197 | 90 |
| medium | 20 | win_loss | 0.99 | not in 2,800 | 2,259 (2,206) | 11 | 1.3 |
| medium | 100 | win_loss | 4.93 | 461 | 2,362 | 30 | 6.8 |
| medium | 400 | win_loss | 19.7 | 190 | 2,404 | 85 | 28 |
| medium | 100 | margin | 1.97 | 2,433 | 1,986 | 21 | 25 |
| medium | 400 | margin | 7.87 | 332 | 1,923 | 95 | 102 |

The win-loss form settles 50-530 points above the fit at these tables (§3.3: the bots' tables
include `random` and `easy`), with bounded steps; the margin form settles 150-280 below it and a
big hand can move a rating 20-100 points. Brian's choice (2026-12-06, option a): win-loss, k = 100
(4.93 points a hand at 411 walls), k = 400 (19.7) for a player's first 200 hands.

## 4. Decided values (`runs/p13_grading/proposal.json`, rating keys) and hand-over

Decided by Brian on 2026-12-06 (Task 43 inbox, applied by Task 43c):

* **Scale** (option b, "same rule but can have adjustable config based on nature of the game"):
  the chess-style model shared by every game, with mahjong's own settings: luck weight **2.2**, a
  **411-wall session** (the length that puts the best bot at 3,000; it moved from 443 when the
  weight changed), random at -750, every bot's rating as in §3.1, `easy` shown as 0.
* **Hand-by-hand update** (option a): wins and losses against each other seat, **k = 100**
  (4.93 points a hand), **k = 400 for a player's first 200 hands** (19.7 a hand); the §3.3 drift is
  accepted. The comparison uses each seat's luck-adjusted result (points minus 2.2 x luck), as
  Brian assumed: the driver's update paths read the adjusted scores.

Hand-over for hk-games Task E22c: `docs/study-results/grading-handover.md` (the settings, and
which of them hk-games' shared rating config cannot hold today).

## 5. Grade lines, the trivial flag and accuracy (Task 43b)

Task 43b, on Brian's rule of 2026-12-05 (the best bot picks the move, the stable search prices it,
loss never below 0; `docs/study-results/mistakes.md` §2.5).
