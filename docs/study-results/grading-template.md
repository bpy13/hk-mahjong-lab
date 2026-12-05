# Grade lines, the trivial flag, accuracy and the luck-removed rating (plan Tasks 43, 43b)

Status 2026-12-06: **§1-§4 written from queue job 859** (`hk-43-rating`, 21.5 thread-hours: 5,600
hands of the eight app bots and their luck terms); two inbox questions of 2026-12-06 (the scale and
luck weight; the hand-by-hand update) wait for Brian. The grade lines, trivial flag and accuracy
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
luck (weight 1); seat `i` beats seat `j` over a session of `N` walls if its summed adjusted result
is higher, so the session win chance is `Phi(sqrt(N) mu / sigma)` and a 400-point gap is a 10 : 1
favourite; random is pinned at -750, the best bot is not pinned. Mahjong uses its own session
length (Brian, 2026-12-02, Task 40 inbox question 1): `N` is set so the best bot sits at 3,000
(a rating's gap to -750 grows with `sqrt(N)`). A player's rating after one hand moves by
`k / sqrt(N)` times the result minus its expectation against each other seat (`deal_update`).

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

The session length that puts `expert` at 3,000 is **443 walls** (the shared config's 265 would put
it at 2,150; raw points would need 519 walls, Task 40's term 758). Random pinned at -750; 95 %
ranges by a bootstrap over walls (200 resamples).

| bot (spec) | rating | 95 % range | raw points (265) | Task 40 term (265) | new term (265) | half A | half B |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | -750 | pinned | -750 | -750 | -750 | -750 | -750 |
| easy (`efficiency`) | -40 (shows 0) | [-306, 201] | -217 | -386 | -201 | -253 | 174 |
| medium (`defensive`) | 2,139 | [1,909, 2,540] | 1,282 | 857 | 1,485 | 2,362 | 2,154 |
| hard (`value`) | 2,394 | [2,167, 2,740] | 1,568 | 1,059 | 1,681 | 2,438 | 2,458 |
| expert-old (`pimc:samples=96,candidates=4`) | 2,594 | [2,370, 2,907] | 1,640 | 1,141 | 1,837 | 2,683 | 2,582 |
| net-h24 (hour-24 network) | 2,700 | [2,440, 3,003] | 1,738 | 1,246 | 1,919 | 2,822 | 2,740 |
| net (hour-72 network) | 2,834 | [2,560, 3,115] | 1,823 | 1,330 | 2,022 | 2,814 | 3,026 |
| expert (`k3-n128-fast-full`) | 3,000 | [2,780, 3,251] | 1,931 | 1,467 | 2,150 | 3,331 | 2,821 |

The ladder is a cliff and a shelf: `easy` to `medium` spans 2,180 points, `medium` to `expert` only
860, so the six bots from `medium` up sit within each other's ranges in neighbouring pairs (the
order is the same as Task 40's ladder and Task 42b's same-position loss). A 400-point gap is a
10 : 1 favourite over a 443-wall session; between `medium` and `expert` that is about 1.2 points a
hand.

**Checks.** Half A (rotations 0 and 2) and half B (1 and 3), each a pinned fit of 2,800 hands,
agree within the halves' ranges (about +-350): the largest gaps are `expert` 3,331 / 2,821 and `net`
2,814 / 3,026. Mean luck by seat is within 1.6 SE of zero at every seat (+-0.15 points), by bot
within 2.1 SE (`medium` -0.39 +- 0.19, the rest smaller); seat means of the raw score are flat
(seats 0 and 2 against 1 and 3: -2.6 +- 1.6 points a hand).

### 3.2 The luck term against raw points and Task 40's term

| term | margin SD (score SD 52.0) | variance cut | pairings where the cut is positive |
|---|---:|---:|---:|
| new term (start + draws) | 47.6 | **16.0 %** | 28 of 28 (7-24 %) |
| draws only | 48.1 | 14.4 % | |
| start only | 51.5 | 1.6 % | |
| Task 40's term (4 self-play hands a wall) | 58.5 | -26.7 % | 2 of 28 |

The draw terms carry the cut; the start term (the deal against 32 sampled hands) adds little,
because a hand's start value is only weakly tied to its final score. Task 40's term raises the
variance: its 4 sampled self-play hands carry about 45 points of sampling noise a seat (Task 40 §5
already saw +7-13 % on three tables). The least-squares luck weight is 2.2: the distilled head
reads about half of a draw's real swing (the draw-luck study's values ran 12-15 points low), so
weight 2.2 would cut about 23 % (from the fit, not rerun) at the cost of the one-rule config. The
term's mean is zero at any weight, so the ratings stay unbiased either way.

**Hands for +-100.** Under the session model a rating from `n` hands against known opponents has
half-width `1.96 * 299.6 * sqrt(443) / sqrt(n)`: +-100 needs **15,275 hands**, +-300 needs 1,698
(raw points: 17,895). The bootstrap ranges above (+-250 at 1,400 hands a bot) agree.

### 3.3 The per-hand model (what the app's update assumes)

`deal_update` treats one hand as a session of one: the chance of finishing a hand ahead of a seat
`gap` points lower is `Phi(gap / (299.6 * sqrt(443)))`. On the bots' hands that holds between
near-equals (within 1-5 points of the share on 17 pairings) and fails at wide gaps: the strong bots
finish ahead of `random` on 78-82 % of hands where the model says 68-72 %, and ahead of `easy` on
75-78 % where it says 65-69 % (a hand against a weak seat is many small wins and a few big losses,
so the win share outruns `mu / sigma`). A rating updated on wins and losses therefore settles where
the win share matches the model, not at the fitted rating: a player of `net`'s strength who played
only `random` would settle near 5,080, only `easy` near 4,940 (fitted 2,834). Each pairing's own
gap on the fit's scale (`mu / sigma`) sits a median 176 points (at most 579) from the fitted gap;
its win-share gap a median 755 (at most 2,248).

### 3.4 A player's rating hand by hand

Two forms at k = 20, 100 and 400 on the bots' own 2,800 hands each (seeded random order, from
1,500 and from the fitted rating): `win_loss` is the shared config's `deal_update` (1 / 0.5 / 0
against each other seat, step `k / sqrt(443)`); `margin` (a trial in the driver, not in the shared
module) moves by the adjusted seat difference over the pooled SD (78.3) minus the gap the ratings
predict, at the step that converges as fast (`0.40 * k / sqrt(443)`).

| player | k | form | step a hand | hands to halfway | settles at (fitted) | jitter SD | largest one-hand move |
|---|---:|---|---:|---:|---:|---:|---:|
| net | 20 | win_loss | 0.95 | not in 2,800 | 2,971 (2,834) | 37 | 1.3 |
| net | 100 | win_loss | 4.75 | 663 | 3,280 | 117 | 7.0 |
| net | 400 | win_loss | 19.0 | 226 | 3,504 | 276 | 29 |
| net | 100 | margin | 1.90 | 994 | 2,684 | 47 | 23 |
| net | 400 | margin | 7.58 | 438 | 2,578 | 214 | 90 |
| medium | 20 | win_loss | 0.95 | not in 2,800 | 2,209 (2,139) | 18 | 1.2 |
| medium | 100 | win_loss | 4.75 | 550 | 2,366 | 53 | 6.5 |
| medium | 400 | win_loss | 19.0 | 200 | 2,480 | 120 | 27 |
| medium | 100 | margin | 1.90 | 2,692 | 1,947 | 23 | 21 |
| medium | 400 | margin | 7.58 | 331 | 1,882 | 83 | 84 |

The win-loss form settles 70-670 points above the fit at these tables (§3.3: the bots' tables
include `random` and `easy`), with bounded steps; the margin form settles 40-260 below it (one
pooled SD where the fit used each pairing's own) and a big hand can move a rating 20-90 points.
k = 20 (the shared config) moves a rating by about a point a hand and does not reach halfway in
2,800 hands; k = 100 reaches halfway in 550-660 hands with a steady jitter of 50-120; k = 400 in
200-230 hands with 120-280.

## 4. Proposal (`runs/p13_grading/proposal.json`, rating keys) and hand-over

Proposed, for Brian (inbox, 2026-12-06): the chess-style model with the new luck term at weight 1,
random at -750, a **443-wall session** (every bot's rating as in §3.1, `easy` shown as 0), the
hand-by-hand update by **wins and losses with k = 100** (4.75 points a hand) after a provisional
**k = 400 for a player's first 200 hands**, and the §3.3 drift accepted (the alternatives: the
margin form; k = 20; the luck weight 2.2). The two inbox questions: "Rate mahjong on a 443-wall
session ... ?" and "Move a player's rating hand by hand by wins and losses ... ?".

Hand-over for hk-games Task E22c once Brian answers: `proposal.json` (`rating.session_walls`,
`k`, `k_provisional`, `update_form`, `sigma_pooled`, every bot's rating and range) and the luck
term's definition (§1: the distilled head on the device, about 60 batches of up to 34 forward
passes a hand, `mahjong.teach.grading.luck.hand_luck`).

## 5. Grade lines, the trivial flag and accuracy (Task 43b)

Task 43b, on Brian's rule of 2026-12-05 (the best bot picks the move, the stable search prices it,
loss never below 0; `docs/study-results/mistakes.md` §2.5).
