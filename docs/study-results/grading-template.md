# Grade lines, the trivial flag, accuracy and the luck-removed rating (plan Tasks 43, 43b)

Status 2026-12-05: **§1 and §2 (method) written; §3 and §4 wait for queue job 859** (`hk-43-rating`,
about 19 thread-hours: 5,600 hands of the eight app bots and their luck terms). The grade lines,
trivial flag and accuracy (§5) are Task 43b and wait for Brian's answer to the inbox question of
2026-12-05 (which loss the lines are built on). The mahjong counterpart of big2's
`docs/study-results/grading-template.md`.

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

## 3. Results

Pending job 859 (`runs/p13_grading/report.md`).

## 4. Proposal (`runs/p13_grading/proposal.json`, rating keys) and hand-over

Pending job 859. Hand-over for hk-games Task E22c: the session length per game, `k`, the
luck term's definition (needs the distilled head on the device: about 60 batches of up to 34
forward passes a hand) and every bot's rating.

## 5. Grade lines, the trivial flag and accuracy (Task 43b)

Waiting on Brian's answer to the inbox question of 2026-12-05 (default: the loss against the
stable search's own best move, bands compared on the same positions; `docs/study-results/mistakes.md`
§2.5).
