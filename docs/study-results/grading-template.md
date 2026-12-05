# Grade lines, the trivial flag, accuracy and the luck-removed rating (plan Tasks 43, 43b)

Status 2026-12-06: **§1-§4 written from queue job 859** (`hk-43-rating`, 21.5 thread-hours: 5,600
hands of the eight app bots and their luck terms); **§3-§4 refitted at luck weight 2.2 (Task 43c)**
on Brian's two answers of 2026-12-06 (the scale and luck weight: option b; the hand-by-hand update:
option a). Hand-over for hk-games: `docs/study-results/grading-handover.md`. **§5 written 2026-12-06 (Task 43b)** from the stable relabelling of
Task 42 and the common pool of Task 42b; a third inbox question (the lines, the trivial rule, the
accuracy scale). The mahjong counterpart of big2's `docs/study-results/grading-template.md`.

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

## 5. Grade lines, the trivial flag and accuracy (Task 43b, 2026-12-06)

Brian's rule (2026-12-05, 2026-12-06): the best move shown is the stronger bot's pick
(`k3-n128-fast-full`); the loss is the stable EV of that pick minus the stable EV of the move played,
never below 0, every EV from the stable search (`k3-n64-fast-d4` with the distilled value head); a
played move at or above the pick is "Best" alongside the pick. Data: Task 42's stable relabelling
(`runs/p13_mistakes_stable/decisions-*.jsonl`, 141,613 decisions of 11 rungs x 150 hands, in the
main checkout `repo\hk-mahjong-lab`) and Task 42b's common pool (`cross.jsonl`, 4,400 positions
with every app bot's pick). Driver: `experiments/grading_lines.py report --src <that folder>`,
output `runs/p13_grading/lines.md`, `lines.json` and the `trivial` / `lines` / `accuracy_s` keys of
`proposal.json`; the line rule, the trivial flag and accuracy are the shared
`mahjong.teach.grading.lines` and `.accuracy` (tests `python/tests/test_grading_lines.py`,
`test_grading_lines_report.py`). No new labelling, no paid calls.

**Answer.** Trivial = forced or flat, 19-29 % of decisions (all flat: no decision with one legal
move was met). Lines under Brian's rule by big2's rule (great = the reference's noise; good and
inaccuracy = the top rung's 10 % and 3 % tails; mistake = `medium`'s 3 % tail; each at least 1.5 x
the one below; rounded to the half point): **0.5 / 1 / 3.5 / 5.5 points** (today 0.3 / 1 / 3 / 8).
Accuracy `100 * exp(-loss / 5.05)`, so a loss on the inaccuracy line scores 50. Under this rule a
grade word repeats on a new seed 86 % of the time (today's lines 82 %). Two things to know:

- **"Good" is a thin band under this rule.** The top rung plays the pick's move or better in 74 %
  of its graded decisions, so its 10 % tail (0.76 points) sits at the reference's own noise (0.6).
  Only 4-7 % of any rung's moves are "good"; 83-88 % are "great" (Best included). The loss against
  the stable search's own best spreads the words more (0.5 / 2 / 6 / 9; 17-22 % good) but repeats
  worse (76 %) because that best move itself changes with the seed (`mistakes.md` §1).
- **The mistake line comes from the 1.5 x rule, not from `medium`.** `medium`'s 3 % tail (3.29) is
  below the top rung's (3.43): its games put less at stake (§5.4), so its tail is shorter. 5.5 is
  1.5 x 3.5, rounded up.

The noise for the great line is the stable search's own (the played move's paired error against the
stable best, median 95 % half-width 0.595 on the moves that lost). The file's `loss_se` against the
pick is the sum of two errors when neither move is the stable best (an upper bound, median 0.847);
taking it as the noise would put the great line at 1 point, above the top rung's 10 % tail
(`docs/known-issues.md`).

**Comparing players.** As `mistakes.md` §2 found, a raw average on a player's own positions does not
rank the rungs (rank correlation of APL with Elo -0.04; accuracy 0.39), because stronger play
reaches richer positions. Two measures do: the loss divided by the position's stake (the mean
stable loss of a random legal move; -0.79), and the same positions for every bot (the common pool:
mean loss -0.74, accuracy 0.90 over the eight app bots). On the pool `easy` loses 0.31 points a
decision more than `net`; `medium` to `stage` lose 0.03-0.09 more; `net-h24` and
`expert-old-belief` are not separable from `net`. For the app this means: a player's accuracy and
APL are per-game descriptions, not a rating; the rating stays Task 43's luck-removed one.

**Proposal (`proposal.json`, Task 43b keys).** `trivial`: forced or flat, no word, in no score.
`lines`: 0.5 / 1 / 3.5 / 5.5. `loss`: Brian's rule, with the display rule (where the played move
scores at or above the pick the app shows each move's stable EV as it is, not a 0 difference; the
word is Best). `accuracy_s`: 5.05. Alternatives in `lines_rule.alternatives`: tenth-point rounding
0.6 / 0.9 / 3.4 / 5.1 (repeat 87.5 %), the great line from the paired bound 1 / 1.5 / 3.5 / 5.5
(90.6 %, 2 % good), today's 0.3 / 1 / 3 / 8 (82.3 %); `lines_stable_best` 0.5 / 2 / 6 / 9 for the
case Task 42c swaps the picker to the stable search. Inbox question of 2026-12-06: "Mahjong grade
lines 0.5 / 1 / 3.5 / 5.5 points ... OK?". Hand-over for hk-games (Task 46, `shared/puzzle-lines.json`
mahjong): `runs/p13_grading/proposal.json` (`lines`, `trivial`, `accuracy_s`, `loss.display`) and
Brian's answer.

### 5.1 Trivial decisions

| Band | Elo | Decisions | Forced | Flat | Trivial | Graded |
|---|---:|---:|---:|---:|---:|---:|
| easy | -461 | 15,687 | 0.0 % | 21.2 % | 21.2 % | 12,367 |
| net-t5.92 | -29 | 15,326 | 0.0 % | 28.5 % | 28.5 % | 10,958 |
| net-t4.47 | 328 | 13,741 | 0.0 % | 26.2 % | 26.2 % | 10,138 |
| net-t3.07 | 938 | 13,301 | 0.0 % | 24.1 % | 24.1 % | 10,099 |
| medium | 957 | 13,013 | 0.0 % | 24.0 % | 24.0 % | 9,896 |
| hard | 1135 | 11,971 | 0.0 % | 21.6 % | 21.6 % | 9,385 |
| expert-old-belief | 1184 | 11,633 | 0.0 % | 20.5 % | 20.5 % | 9,254 |
| expert-old | 1210 | 11,640 | 0.0 % | 20.6 % | 20.6 % | 9,237 |
| stage | 1248 | 12,344 | 0.0 % | 19.8 % | 19.8 % | 9,900 |
| net-h24 | 1355 | 11,452 | 0.0 % | 19.8 % | 19.8 % | 9,187 |
| net | 1400 | 11,505 | 0.0 % | 18.6 % | 18.6 % | 9,363 |

### 5.2 Lines, Brian's rule (loss against the stronger bot's pick, floored at 0)

Noise (median 95 % half-width of a graded non-best move's stable loss): 0.595; the file's paired error against the pick, an upper bound: 0.847. Loss exceeded on a share of each band's graded decisions, and the share at 0 (Best):

| Band | Elo | Best (loss 0) | 10 % | 5 % | 3 % | 1 % | noise | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | -461 | 57.8 % | 0.71 | 1.38 | 2.07 | 4.40 | 0.267 | 0.415 |
| net-t5.92 | -29 | 60.2 % | 1.13 | 2.83 | 4.79 | 12.89 | 0.484 | 0.729 |
| net-t4.47 | 328 | 64.1 % | 1.26 | 3.22 | 5.16 | 12.32 | 0.642 | 0.916 |
| net-t3.07 | 938 | 68.4 % | 1.05 | 2.70 | 4.60 | 11.58 | 0.809 | 1.063 |
| medium | 957 | 68.3 % | 0.80 | 1.99 | 3.29 | 8.13 | 0.726 | 1.034 |
| hard | 1135 | 69.8 % | 0.79 | 2.10 | 3.39 | 7.33 | 0.735 | 0.987 |
| expert-old-belief | 1184 | 71.1 % | 0.71 | 1.73 | 2.93 | 7.39 | 0.699 | 0.979 |
| expert-old | 1210 | 70.3 % | 0.74 | 2.05 | 3.57 | 9.11 | 0.728 | 1.016 |
| stage | 1248 | 72.2 % | 0.78 | 2.17 | 3.63 | 9.34 | 0.909 | 1.230 |
| net-h24 | 1355 | 73.4 % | 0.71 | 1.96 | 3.38 | 9.86 | 0.846 | 1.176 |
| net | 1400 | 73.6 % | 0.76 | 2.07 | 3.43 | 10.54 | 0.896 | 1.216 |

Rule: 0.59 / 0.76 / 3.43 / 3.29; rounded to 0.5 and lifted to 1.5x the line below: **0.5 / 1 / 3.5 / 5.5** (today 0.3 / 1 / 3 / 8).

Word shares over graded decisions, today's lines (0.3 / 1 / 3 / 8):

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 78.4 % | 14.6 % | 5.2 % | 1.5 % | 0.3 % |
| net-t5.92 | 77.5 % | 11.5 % | 6.2 % | 3.1 % | 1.8 % |
| net-t4.47 | 78.3 % | 10.2 % | 6.2 % | 3.6 % | 1.8 % |
| net-t3.07 | 80.9 % | 8.8 % | 5.8 % | 2.9 % | 1.6 % |
| medium | 81.7 % | 9.5 % | 5.4 % | 2.3 % | 1.0 % |
| hard | 82.6 % | 9.1 % | 5.0 % | 2.5 % | 0.9 % |
| expert-old-belief | 83.6 % | 8.8 % | 4.7 % | 2.1 % | 0.9 % |
| expert-old | 83.4 % | 8.5 % | 4.5 % | 2.3 % | 1.2 % |
| stage | 83.7 % | 7.6 % | 5.0 % | 2.5 % | 1.2 % |
| net-h24 | 84.5 % | 7.3 % | 4.7 % | 2.2 % | 1.3 % |
| net | 83.6 % | 7.9 % | 5.0 % | 2.0 % | 1.4 % |

Word shares over graded decisions, these lines (0.5 / 1 / 3.5 / 5.5):

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 85.9 % | 7.1 % | 5.6 % | 0.8 % | 0.7 % |
| net-t5.92 | 82.9 % | 6.1 % | 6.9 % | 1.4 % | 2.6 % |
| net-t4.47 | 83.1 % | 5.4 % | 6.9 % | 1.7 % | 2.8 % |
| net-t3.07 | 85.1 % | 4.6 % | 6.3 % | 1.4 % | 2.6 % |
| medium | 86.2 % | 5.0 % | 5.9 % | 1.2 % | 1.6 % |
| hard | 86.6 % | 5.0 % | 5.4 % | 1.4 % | 1.6 % |
| expert-old-belief | 87.5 % | 4.9 % | 5.1 % | 1.1 % | 1.4 % |
| expert-old | 87.4 % | 4.6 % | 5.0 % | 1.1 % | 2.0 % |
| stage | 87.1 % | 4.3 % | 5.5 % | 1.2 % | 1.9 % |
| net-h24 | 87.8 % | 4.0 % | 5.3 % | 1.0 % | 1.9 % |
| net | 86.8 % | 4.8 % | 5.5 % | 0.9 % | 2.0 % |

Repeatability: the same word on a new seed 82.3 % under today's lines, **86.2 %** under these (6,337 relabelled decisions); under the uniform belief 82.1 % and 86.0 % (5,466).

Alternatives (pooled word shares great / good / inaccuracy / mistake / blunder; same word on a new seed):

| Lines | great | good | inaccuracy | mistake | blunder | Same word |
|---|---:|---:|---:|---:|---:|---:|
| step 0.1: 0.6 / 0.9 / 3.4 / 5.1 | 87.5 % | 2.9 % | 6.4 % | 1.1 % | 2.1 % | 87.5 % |
| great from the paired bound: 1 / 1.5 / 3.5 / 5.5 | 91.1 % | 2.2 % | 3.6 % | 1.2 % | 1.9 % | 90.6 % |
| today: 0.3 / 1 / 3 / 8 | 81.5 % | 9.6 % | 5.3 % | 2.4 % | 1.2 % | 82.3 % |


### 5.3 Lines, loss against the stable search's own best

Noise (median 95 % half-width of a graded non-best move's stable loss): 0.484. Loss exceeded on a share of each band's graded decisions, and the share at 0 (Best):

| Band | Elo | Best (loss 0) | 10 % | 5 % | 3 % | 1 % | noise | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | -461 | 24.8 % | 1.08 | 1.79 | 2.53 | 4.92 | 0.244 | 0.379 |
| net-t5.92 | -29 | 26.4 % | 1.90 | 3.78 | 6.06 | 14.07 | 0.372 | 0.557 |
| net-t4.47 | 328 | 31.6 % | 2.19 | 4.45 | 6.62 | 15.13 | 0.483 | 0.657 |
| net-t3.07 | 938 | 36.5 % | 2.03 | 4.16 | 6.23 | 14.10 | 0.595 | 0.757 |
| medium | 957 | 36.0 % | 1.77 | 3.25 | 4.76 | 9.48 | 0.570 | 0.720 |
| hard | 1135 | 38.8 % | 1.63 | 3.21 | 4.84 | 8.91 | 0.567 | 0.696 |
| expert-old-belief | 1184 | 39.1 % | 1.56 | 3.04 | 4.48 | 9.62 | 0.564 | 0.705 |
| expert-old | 1210 | 39.2 % | 1.70 | 3.48 | 5.25 | 11.45 | 0.590 | 0.681 |
| stage | 1248 | 40.9 % | 1.82 | 3.52 | 5.40 | 10.92 | 0.644 | 0.749 |
| net-h24 | 1355 | 42.1 % | 1.77 | 3.53 | 5.49 | 12.06 | 0.693 | 0.786 |
| net | 1400 | 42.1 % | 1.84 | 3.55 | 5.97 | 13.64 | 0.671 | 0.795 |

Rule: 0.48 / 1.84 / 5.97 / 4.76; rounded to 0.5 and lifted to 1.5x the line below: **0.5 / 2 / 6 / 9** (today 0.3 / 1 / 3 / 8).

Word shares over graded decisions, today's lines (0.3 / 1 / 3 / 8):

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 56.6 % | 32.4 % | 8.7 % | 1.9 % | 0.3 % |
| net-t5.92 | 59.0 % | 23.6 % | 10.8 % | 4.4 % | 2.2 % |
| net-t4.47 | 59.4 % | 22.2 % | 10.7 % | 5.4 % | 2.3 % |
| net-t3.07 | 62.4 % | 20.3 % | 10.3 % | 4.8 % | 2.2 % |
| medium | 61.9 % | 21.7 % | 10.8 % | 4.3 % | 1.3 % |
| hard | 64.7 % | 20.0 % | 9.9 % | 4.2 % | 1.3 % |
| expert-old-belief | 64.9 % | 20.4 % | 9.6 % | 3.7 % | 1.3 % |
| expert-old | 65.3 % | 19.5 % | 9.3 % | 4.1 % | 1.8 % |
| stage | 65.6 % | 18.5 % | 9.9 % | 4.4 % | 1.5 % |
| net-h24 | 65.3 % | 19.0 % | 9.7 % | 4.2 % | 1.8 % |
| net | 64.9 % | 18.9 % | 10.0 % | 4.1 % | 2.1 % |

Word shares over graded decisions, these lines (0.5 / 2 / 6 / 9):

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 73.7 % | 22.1 % | 3.6 % | 0.4 % | 0.2 % |
| net-t5.92 | 71.2 % | 19.2 % | 6.6 % | 1.1 % | 1.9 % |
| net-t4.47 | 70.1 % | 19.0 % | 7.4 % | 1.4 % | 2.0 % |
| net-t3.07 | 72.2 % | 17.6 % | 7.0 % | 1.1 % | 2.0 % |
| medium | 72.0 % | 19.1 % | 6.8 % | 1.0 % | 1.1 % |
| hard | 74.0 % | 17.6 % | 6.1 % | 1.3 % | 1.0 % |
| expert-old-belief | 74.4 % | 17.7 % | 5.8 % | 1.0 % | 1.1 % |
| expert-old | 74.5 % | 16.8 % | 6.1 % | 1.1 % | 1.5 % |
| stage | 74.2 % | 16.9 % | 6.3 % | 1.1 % | 1.4 % |
| net-h24 | 74.1 % | 16.9 % | 6.4 % | 1.0 % | 1.6 % |
| net | 73.2 % | 17.5 % | 6.3 % | 1.1 % | 1.8 % |

Repeatability: the same word on a new seed 66.0 % under today's lines, **75.6 %** under these (6,337 relabelled decisions); under the uniform belief 65.5 % and 74.6 % (5,466).

### 5.4 Accuracy, APL and today's best-or-good share (Brian's rule, s = 5.05)

| Band | Elo | Graded | APL | per-game APL SD | Accuracy | per-game SD | Best-or-good (loss <= good) |
|---|---:|---:|---:|---:|---:|---:|---:|
| easy | -461 | 12,367 | 0.300 | 0.34 | 95.3 | 4.0 | 93.0 % |
| net-t5.92 | -29 | 10,958 | 0.680 | 0.95 | 93.2 | 4.8 | 89.0 % |
| net-t4.47 | 328 | 10,138 | 0.679 | 0.85 | 93.1 | 4.8 | 88.5 % |
| net-t3.07 | 938 | 10,099 | 0.591 | 0.81 | 93.8 | 4.9 | 89.7 % |
| medium | 957 | 9,896 | 0.443 | 0.63 | 94.9 | 4.2 | 91.2 % |
| hard | 1135 | 9,385 | 0.408 | 0.51 | 95.0 | 4.5 | 91.6 % |
| expert-old-belief | 1184 | 9,254 | 0.394 | 0.61 | 95.4 | 4.3 | 92.4 % |
| expert-old | 1210 | 9,237 | 0.494 | 0.97 | 94.9 | 4.7 | 91.9 % |
| stage | 1248 | 9,900 | 0.517 | 1.11 | 94.9 | 5.0 | 91.3 % |
| net-h24 | 1355 | 9,187 | 0.501 | 1.07 | 95.2 | 4.7 | 91.8 % |
| net | 1400 | 9,363 | 0.530 | 0.98 | 95.0 | 4.8 | 91.6 % |

Rating from APL (own positions): Elo = 1015 + (243) x ln(APL), RMS residual 587. Spearman with the rungs' Elo over bands: APL -0.04, accuracy 0.39, best-or-good share 0.26; over single games (one seat of one hand, 6,600): APL -0.11, accuracy 0.13.

### 5.5 Own positions divided by the stake (Brian's rule)

| Band | Elo | Graded | Mean loss | Stake (random move's loss) | Loss / stake (95 % range) |
|---|---:|---:|---:|---:|---:|
| easy | -461 | 12,367 | 0.30 | 0.97 | 0.31 (0.28-0.34) |
| net-t5.92 | -29 | 10,958 | 0.68 | 1.81 | 0.38 (0.34-0.41) |
| net-t4.47 | 328 | 10,138 | 0.68 | 2.61 | 0.26 (0.24-0.29) |
| net-t3.07 | 938 | 10,099 | 0.59 | 3.06 | 0.19 (0.17-0.22) |
| medium | 957 | 9,896 | 0.44 | 2.85 | 0.16 (0.14-0.18) |
| hard | 1135 | 9,385 | 0.41 | 3.10 | 0.13 (0.12-0.15) |
| expert-old-belief | 1184 | 9,254 | 0.39 | 3.28 | 0.12 (0.11-0.13) |
| expert-old | 1210 | 9,237 | 0.49 | 3.45 | 0.14 (0.12-0.19) |
| stage | 1248 | 9,900 | 0.52 | 3.47 | 0.15 (0.12-0.18) |
| net-h24 | 1355 | 9,187 | 0.50 | 3.98 | 0.13 (0.10-0.15) |
| net | 1400 | 9,363 | 0.53 | 3.84 | 0.14 (0.11-0.16) |

Spearman with Elo: mean loss -0.04, loss / stake -0.79.

### 5.6 The common pool (4,400 positions, every app bot's pick; Brian's rule)

| Bot | Elo | Mean loss (95 % range) | Minus `net` (95 % range) | Best | great | good | inaccuracy | mistake | blunder | Accuracy | Loss vs stable best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | -461 | 0.70 (0.62-0.80) | +0.31 (+0.23 to +0.38) | 55.8 % | 77.8 % | 8.7 % | 9.2 % | 2.0 % | 2.3 % | 92.1 | 1.09 |
| medium | 957 | 0.44 (0.39-0.51) | +0.04 (-0.01 to +0.09) | 67.3 % | 85.7 % | 5.7 % | 5.6 % | 1.3 % | 1.7 % | 94.7 | 0.80 |
| hard | 1135 | 0.49 (0.42-0.57) | +0.09 (+0.05 to +0.14) | 67.6 % | 85.9 % | 5.6 % | 5.4 % | 1.4 % | 1.7 % | 94.6 | 0.83 |
| expert-old-belief | 1184 | 0.43 (0.37-0.50) | +0.03 (-0.01 to +0.08) | 68.9 % | 86.9 % | 5.3 % | 5.1 % | 1.3 % | 1.5 % | 95.1 | 0.77 |
| expert-old | 1210 | 0.46 (0.40-0.54) | +0.06 (+0.02 to +0.11) | 68.9 % | 86.7 % | 5.4 % | 4.9 % | 1.3 % | 1.6 % | 95.0 | 0.81 |
| stage | 1248 | 0.45 (0.39-0.52) | +0.05 (+0.02 to +0.09) | 70.2 % | 87.3 % | 4.9 % | 4.8 % | 1.2 % | 1.8 % | 95.1 | 0.79 |
| net-h24 | 1355 | 0.41 (0.36-0.48) | +0.01 (-0.02 to +0.06) | 71.0 % | 88.3 % | 4.4 % | 4.4 % | 1.4 % | 1.5 % | 95.4 | 0.74 |
| net | 1400 | 0.40 (0.34-0.47) | +0.00 (+0.00 to +0.00) | 71.5 % | 88.5 % | 4.5 % | 4.4 % | 1.2 % | 1.5 % | 95.5 | 0.71 |

Spearman with Elo over the eight bots: mean loss -0.74, accuracy 0.90, loss vs stable best -0.83.
