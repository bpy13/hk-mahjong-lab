# The review's EV, third look (Hong Kong mahjong): what the spare hand time buys, and how far 0.90 is

Study of 2026-12-15, by the EV research session. It follows `2026-12-14-review-exact.md` and
uses its words and measures. The owner asked on 15 December: "any way to increase performance
of mahjong EV?" Two more lines of the owner's came the same night: "so maybe can improve the
late game strategy for EV?" and "keep going until it hits 90% within the allowed amount of
time". The orchestrator read the last as: the review's share over every move, measured against
a truth that can be trusted, the late hand included, reaches 0.90, with the review fitting in
the phone's time for one hand. Three ideas came with the first request: spend the unused half
of the hand's time, carry a guess of the hands through the hand (as the Dou Dizhu review does),
and finish the test of weighting by standard error.

## Newest: the network's round in the spare time (Task 58, 15 December)

The review now has a second pass, off by default (`engine-settings.json`, `review.second_pass.on`).
After a decision's review, in the hand's spare time, the network (temperature 1, every seat)
plays the 4-discard round on the first pass's 64 layouts for the human's move and the first
choice, and the result head reads where the round stops. For those two moves this reading takes
the place of the first pass's: liking 0.065, value reads 0.857, results 0.995, the first pass's
512 play-outs to the end 0.022; when the first pass stopped before its play-outs, 0.067, 0.878,
1.012. Every other move keeps its figures, and the cut at the first choice stays. The phone's
queue runs second-pass work only when no first-pass work waits, and a decision whose second pass
has not finished shows the first pass's figures (`crates/search-wasm/js/review-pool.mjs`).
`crates/app-api/src/solver.rs`: `review_second_pass`, `second_pass_search`, `second_pass_from`;
`crates/search`: `NetAtTemperature` and the rollout `NetSampled`. Nothing in hk-games, `ranked`,
the hint, the grade or live play changed. A test pins the first pass to Task 57's answers bit for
bit (hash recorded with Task 57's code); on three benchmark positions at full size `evreview`'s
first-pass rows equal Task 57's rows (`runs/evgap/t57-review.jsonl`).

**Time** (queue jobs 1946 with the second pass and 1947 without, one after the other on the same
package; `experiments/review_phone_timing.mjs second=1`, SIMD build, Node 22, Task 55's 60
benchmark positions; phone = Node x 3, an estimate; data in
`docs/study-results/data/review-timing/simd-review-t58-second.json`, `simd-review-t58-first.json`
and `timing-t58.log`). The harness's played move is the network's fourth choice, so **every**
decision gets the second pass here; in the app only those where the human left the first choice
do, so these times are an upper bound:

| threads | a hand of 23, phone s, median (9 in 10): first pass only | with the second pass | one decision's second pass, phone thread-s, median (9 in 10) |
|---|---|---|---|
| 4 | 33 (34) | **73 (79)** | 7.4 (9.2) |
| **6** | 24 (25) | **55 (60)** | 8.4 (10.5) |

Nine hands in ten stay under 60 s on six phone threads, against the 127 s of the shortest hand
(estimate): the second pass fits, so it was built. The study's guess was 11 phone thread-seconds
a decision (section 4); measured it is 7 to 8. In the paced hands (one decision every 5.5 phone
seconds) every review and every second pass was ready when the hand ended, and the first
review of a decision came as fast as without the second pass (median 1.0 phone s on six
threads both ways): the second pass waits behind the first passes.

**The gates** (the engine's answers on the 856 and the fresh set, every move outside the first
choice read by the second pass, `evreview second_pass=1`; queue jobs 1948 and 1949, rows in
`runs/evgap/t58-review.jsonl` and `t58-review-fresh.jsonl`, reports in `runs/evgap/t58/`). The
study's scorer, K = 3, pair shares of the model humans, Task 57's review against it with the second
pass (the study's forecast in brackets):

| positions | human | Task 57 | with the second pass | gate |
|---|---|---|---|---|
| benchmark (856) | beginner | 0.655 | **0.673** (0.683) | at least 0.655: passes |
| | second choice | 0.738 | **0.762** (0.765) | at least 0.738: passes |
| | club | 0.563 | **0.578** (0.575) | at least 0.543: passes |
| fresh (218) | beginner | 0.677 | **0.720** (0.730) | at least 0.677: passes |
| | second choice | 0.579 | **0.637** (0.643) | at least 0.579: passes |
| | club | 0.375 | **0.438** (0.439) | at least 0.355: passes |

Share over every legal move (90 % range from resampling positions within each set;
`experiments/review_pooled_share.py`): 856 0.637 -> 0.652, +0.014 [+0.000, +0.030]; fresh
0.705 -> 0.738, +0.033 [+0.003, +0.061]; both sets together 0.650 -> 0.668, **+0.018 [+0.006,
+0.032]** (the study's forecast: +0.025).

Before the 48th discard and from it apart (the late part leans on the benchmark's answer key from
the real hidden tiles, which the owner has ruled gives wrong EVs), share over every legal move:

| positions | before the 48th discard | from the 48th discard |
|---|---|---|
| 856 | 0.849 -> 0.869 (+0.020), 686 positions | 0.344 -> 0.351 (+0.007), 170 |
| fresh | 0.711 -> 0.741 (+0.030), 175 | 0.690 -> 0.731 (+0.040), 43 |

The pair shares by part, K = 3: beginner 0.856 -> 0.867 before and 0.403 -> 0.429 from the 48th
(856), 0.698 -> 0.721 and 0.655 -> 0.719 (fresh); second choice 0.844 -> 0.844 and
0.563 -> 0.625 (856), 0.424 -> 0.463 and 0.620 -> 0.684 (fresh); club 0.705 -> 0.688 and
0.324 -> 0.393 (856), 0.133 -> 0.127 and 0.446 -> 0.528 (fresh). Before the 48th discard the
club human loses a little on both sets (-0.017 and -0.006); the gain is mostly late.

Every gate passes, and the setting stays off all the same (orchestrator, 15 December: the owner
has ruled that the benchmark's late answer key, from the 48th discard, gives wrong EVs, so a gate
pass switches nothing on). Turning it on is the owner's call.

## The result head built into the engine (Task 57, 15 December)

The engine's `review` now reads its 4-discard round with the result head (section 8) and
multiplies the value reads and the results reached inside the round apart (section 3).
`crates/search`: a value head can be stored apart from its network (`ValueHead`, read on the
trunk's merged output), and each layout of a leaf search is marked as a value read or a result,
so a move's mean splits into two parts that add up to it. `crates/app-api`: the head ships as
`models/value-result.head` (530 KB, compiled into the engine), the review setting
`"value_head": "result"` names it, and the multipliers are this note's: liking 0.070, value reads
0.761, results 0.618, to the end 0.150 (512 layouts); stopped early 0.085, 0.923, 0.725. The
head was exported from `value-real-ft.mjnn` after a check on 300 positions that its trunk and
policy equal the app network's bit for bit (`crates/search/examples/export_value_head.rs`).
Nothing in hk-games, `ranked`, the hint, the grade or live play changed; a test pins the hint and
the grade bit for bit on a stored position (`crates/app-api/tests/steady_pin.rs`).

**The engine's own answers**, every legal move scored (queue jobs 1934 and 1935, rows in
`runs/evgap/t57-review.jsonl` and `t57-review-fresh.jsonl`; today's are Task 55's rows; reports
in `runs/evgap/t57/`). The study's scorer, K = 3, pair shares of the model humans:

| positions | measure | `review` today | `review` now | the study's forecast |
|---|---|---|---|---|
| benchmark (856) | share over every legal move | 0.610 | **0.637** | 0.637 |
| | beginner | 0.634 | **0.655** | 0.655 |
| | second choice | 0.669 | **0.738** | 0.738 |
| | club | 0.494 | **0.563** | 0.563 |
| fresh (218) | share over every legal move | 0.606 | **0.705** | 0.705 |
| | beginner | 0.556 | **0.677** | 0.677 |
| | second choice | 0.427 | **0.579** | 0.579 |
| | club | 0.286 | **0.375** | 0.375 |

Share over every legal move, now less today (90 % range from resampling positions within each
set; `experiments/review_pooled_share.py`): 856 +0.027 [+0.002, +0.057], fresh +0.099
[+0.060, +0.139], both sets together 0.609 -> 0.650, **+0.041 [+0.017, +0.069]**. The engine
gives the study's figures to the third digit. On the scorer's true-loss share the club human
goes 0.191 -> 0.210 (856) and 0.097 -> 0.114 (fresh).

**Time** (queue jobs 1937, 1939 and 1941 in that order, `experiments/review_phone_timing.mjs`,
SIMD build, Node 22, Task 55's 60 benchmark positions; phone = Node x 3, an estimate; data in
`docs/study-results/data/review-timing/simd-review-t57.json`, `simd-t55-review-t57run1.json`,
`simd-t55-review-t57run2.json` and `timing-t57.log`). Today's package is Task 55's frozen build,
run before and after the new one; the test suite (job 1940) ran beside the first two runs:

| threads | a hand of 23, phone s, median (9 in 10): today, first run | new | today, second run |
|---|---|---|---|
| 1 | 119 (126) | 117 (124) | 117 (124) |
| 4 | 35 (37) | 32 (34) | 31 (33) |
| **6** | 26 (27) | **25 (26)** | 23 (24) |

The new review costs the same: the two runs of today's build differ by more than either differs
from the new one, and the reads are the same in number (the result head skips the policy and
plan outputs, so a read is no dearer). Six phone threads take about 25 s of the 127 s of the
shortest hand (estimate). The PC was less loaded than for Task 55's 59 s.

## The answer in short

**0.90 over every move is not reached. On this benchmark no review that cannot see the hidden
hands can reach it.** What the review reaches within the phone's time:

| discards so far | weight in the measure | today | result head (Task 57) | with the move reader | network round on every move (over the phone's time) |
|---|---|---|---|---|---|
| 0 to 23 | 0.21 | 0.780 | 0.906 | 0.917 | 0.947 |
| 24 to 47 | 0.40 | 0.719 | 0.774 | 0.776 | 0.798 |
| 48 and later | 0.40 | 0.409 | 0.391 | 0.413 | 0.409 |
| every move | | 0.609 | 0.650 | 0.662 | 0.675 |

- **Before the 24th discard the goal is met**: 0.91 against 0.78 today.
- **From the 48th discard the benchmark's truth follows the real hands.** It knows which
  discard another seat wins on; a review knows only the odds. The most a review that cannot
  see the hands can score there is about 0.57 (between 0.52 and 0.95; section 9). The late
  hand is 0.40 of the measure, so the whole share stops near 0.83 even with everything before
  the 48th discard perfect (section 12).
- **A late truth that can be trusted exists for comparing two reviews, not for a share.**
  Play-outs from the real hands (3,048 positions) rank reviews without bias. The share of the
  fair EV a review states late can only be bounded: between 0.45 and 0.82 for the best review
  in phone time, about 0.75 at the best estimate. With that estimate the whole review states
  about 0.80 of a fair truth.
- **From the 24th to the 47th discard the review stands at 0.77** (0.80 with the network round
  on every move). The value read after the short round is the limit there, and the value head
  has what its input gives: more training hands or a wider head add nothing (section 8). By
  play-outs alone 0.90 would take about 270 play-outs to the end a move; the phone's whole
  decision buys about 39 (section 11).
- **The gain found**: a value head trained on the real results of 100,000 self-play hands. In
  the review it adds +0.041 [+0.015, +0.067] over every move; the club pair share goes from
  0.455 to 0.528 (+0.073 [+0.005, +0.129]); the share leaving out the discards won at once
  from 0.745 to 0.804. It costs no phone time. Task 57.
- **The spare time**: the network playing the short round adds +0.025 [+0.013, +0.042] where
  it is used (club pair share +0.021 [-0.023, +0.097]), at about 11 phone thread-seconds a
  decision for the human's move and the first choice, perhaps 4 (estimate). Task 58, timing
  first.
- **What did not pay late**: guesses of the hands learned from the network's own play (one of
  them draws ready hands about as often as the real ones), 512 play-outs to the end, the network's
  own play-outs to the end, and a move reader fitted on readings made with the real hands.
  None moves the late review by more than about 0.02.
- **Weighting by standard error**: finished, negative (section 7).
- Phone times are estimates (PC time times 3); nothing here ran on a phone.

## Words

- **Test set**: the 856 benchmark positions and the 218 fresh ones, 1,074 in all. **Fitting
  set**: the 1,974 new positions of the second look. Multipliers are fitted on the fitting set
  and tested on the test set unless a line says "5-fold" (fitted on four fifths of the test
  set, tested on the fifth, five times) or "pooled" (all 3,048 positions, each set valued with
  the multipliers fitted on the other).
- **Share over every legal move**, **club pair share**, **exact target**: as in the second
  look. The exact target is the network's own play-out from the real hands with the wall
  reshuffled 16 times.
- **Fair EV**: the mean result of a move over all the hands the play so far allows. It is what
  a review that cannot see the hands should state.
- **Discard won at once**: a discard that another seat wins on at once with the real hands.
- **Share leaving out the discards won at once**: the share over every legal move with those
  discards left out, and with the positions left out whose first choice is such a discard. A
  review that does not see the hands cannot know them; this share rates what it can know.
- **4-discard reading**: on each guessed layout the fast bots play until the reviewed seat is
  next to act after at least four discards; then the value head reads the position.
- **Value read**: the value head's number for such a position.
- **Result reached inside the round**: the hand ended inside those discards; the reading is
  the hand's real points.
- **Network round**: the same reading with the network playing every seat (at temperature 1,
  as in the benchmark's own play-outs) in place of the fast bots.
- **Distilled head**: the phone's value head today (Task 40e). **Result head**: the value
  head of section 8, trained on the real results of self-play hands.
- **Engine form**: the review as built (Task 55): liking 0.107, 4-discard reading 0.779 on 64
  layouts, play-outs to the end 0.374 on 512 layouts, cut off at the network's first choice.
- Ranges in brackets are 90 % ranges from redrawing positions, paired where two reviews are
  compared.

## 1. Where the missing share sits

The engine form states 0.609 of the benchmark's differences on the test set. By stage: 0.780
before the 24th discard, 0.719 at 24 to 47, 0.409 from the 48th.

**Discards won at once.** The benchmark's truth starts each play-out from a walk over layouts
that begins at the real one. From the 48th discard that walk does not leave the real layout,
so the truth there is the real hands. Of 8,258 moves on the 856 positions, 57 are discards won
at once. They carry 0.435 of everything the review misses and 0.194 of the benchmark's second
moment. From the 48th discard, 35 of them carry 0.72 of what is missed there. For them the
benchmark's gap to the first choice is -33 points at 48 to 59 discards (the exact target's:
-45); the review states -7. At 24 to 47 discards the benchmark's gap for such discards is -9.2
against the exact target's -25.6: there the benchmark does not follow the real hands.

| | every move | leaving out the discards won at once |
|---|---|---|
| all | 0.609 | 0.745 |
| 0 to 23 discards | 0.780 | 0.781 |
| 24 to 47 | 0.719 | 0.754 |
| 48 to 59 | 0.446 | 0.777 |
| 60 and later | 0.255 | 0.318 |

So what a review can know is rated about 0.75 to 0.78 up to the 60th discard, not 0.41 late.
What is still missing after that sits 20 % before the 24th discard, 50 % at 24 to 47, 17 % at
48 to 59 and 12 % from the 60th. The review's levels are right on average; the missing part is
scatter of about 10 points a move among moves rated 10 to 20 points behind.

**How often a discard is won at once** (`evdanger`, 2,546 positions with discards, 24,784
discards, 192 won at once): 0.1 % of discards before the 24th discard, 1.2 % at 24 to 47, 4.0 %
at 48 to 59, 5.0 % from the 60th. From the 48th discard a discard is won at once 3.4 % of the
time; the app's guess of the hands says 1.2 %, 2.7 times too low. A seat really waits 19.9 %
of the time; the guess says 10.1 %. The guess barely tells which tile is dangerous (skill 0.023
against the stage's rate; the belief model's own head, tenpai x waits, 0.051).

## 2. With the hands known the cheap readings are nearly complete

All 3,048 positions; the readings made from the real hands with reshuffled walls, against the
play-out to the end from the same hands (halves of 8 walls take the play-out noise out).

| | all | 0 to 23 | 24 to 47 | 48 to 59 | 60 and later |
|---|---|---|---|---|---|
| liking + network round + fast play-outs to the end | 0.943 [0.84, 1.06] | 0.704 | 0.977 | 1.09 | 0.944 |
| the same with the fast round | 0.819 | 0.646 | 0.795 | 0.941 | 0.909 |

With guessed hands the best fixed sum states 0.44 of the exact target's differences over all
positions (0.53, 0.58, 0.32 and 0.19 by stage); with the hands known 0.71 with the fast round
and 0.79 with the network round. Before the 24th discard knowing the hands adds nothing (0.53
against 0.54): there the limit is the reading. From the 24th discard the readings are good
once the hands are known.

That does not make the guess of the hands the review's limit against the benchmark. The exact
target rates a review against the real hands, which no review can know: a perfect guess, the
true spread of hands given what was seen, would still fall short of it. The benchmark's truth
plays from layouts that range as widely as the app's guess before the 48th discard (section 6),
so there the limit is the reading; from the 48th discard the benchmark follows the real hands
(sections 1 and 9).

## 3. The value head's scale, and the 4-discard reading split in two

**The scale.** The phone's value head copies the critic of the self-play network, averaged
over 16 uniform re-deals of the hidden tiles (Task 40e). The critic was trained on a squashed
result, sign(p) x ln(1 + |p| / 8), and the head's points are that scale turned back. On 5,000
self-play hands (396,344 positions, 500 hands held out; `experiments/value_real.py`, queue job
1822) the hand's real result moves 1.9 points for each point of the head's value (2.1 for a
head fitted to the critic at the real hidden tiles). Read through a rising curve fitted on the
other hands, the head's squared error against the real result falls by 94 [55, 135] of 3,023.

**Two kinds of number in one reading.** A layout's 4-discard reading is a value read, or a
result reached inside the round. Results are 0.2 % of the readings before the 24th discard,
2.1 % at 24 to 47, 7.2 % at 48 to 59 and 9.6 % from the 60th. They are real points; the value
reads are on the compressed scale. The engine multiplies both by 0.779.

With own multipliers for the two parts, fitted on the fitting set: liking 0.089, value reads
1.111, results 0.550, play-outs to the end 0.332. The ratio of 2 between the two is the head's
compression, found a second way. (A fit on the test set gives 1.049 and 0.191, on all 3,048
positions 1.079 and 0.408.) On the test set, against the engine form, with the distilled head:

| | engine form | split | difference |
|---|---|---|---|
| every move | 0.609 | 0.622 | +0.013 [+0.004, +0.025] |
| 0 to 23 discards | 0.780 | 0.808 | +0.028 [+0.019, +0.037] |
| 24 to 47 | 0.719 | 0.729 | +0.011 [-0.006, +0.028] |
| 48 and later | 0.409 | 0.417 | +0.007 [-0.004, +0.033] |
| club pair share | 0.455 | 0.512 | +0.057 [+0.028, +0.113] |
| leaving out the discards won at once | 0.745 | 0.765 | +0.020 [+0.010, +0.030] |
| squared error to the exact target, 48 and later | 2,097 | 2,058 | -39 [-79, -3] |

It costs no phone time. Not better: the value reads times any factor from 2 to 4 with the
results as they are (flat); own multipliers for each stage (+0.002; fits on a third of the
positions are too noisy). Section 8 goes on from here: a head trained on real results has the
right scale by itself, and the split stays.

The stored readings have three decimals, so one value read in a thousand is a whole number by
chance and counted as a result in this table (the shares above are exact: the same whole number
in two runs of the same layouts with different heads). With the results marked exactly the
split scores the same to the third digit. The engine knows which readings are results and needs
no such rule.

## 4. The spare time: the network plays the round

The benchmark's truth is the network's own play; the fast bots of the 4-discard reading play
another game. Here the network plays the four discards on the same 64 guessed layouts, and its
round takes the place of the fast round. Both parts of the reading have own multipliers as in
section 3, fitted on the fitting set: liking 0.073, value reads 1.049, results 0.790, play-outs
to the end 0.303. On the test set, against the engine form, with the distilled head:

| | engine form | network round | difference |
|---|---|---|---|
| every move | 0.609 | 0.650 | +0.041 [+0.025, +0.059] |
| 0 to 23 discards | 0.780 | 0.836 | +0.056 [+0.037, +0.078] |
| 24 to 47 | 0.719 | 0.760 | +0.042 [+0.020, +0.062] |
| 48 and later | 0.409 | 0.440 | +0.031 [+0.007, +0.081] |
| club pair share | 0.455 | 0.565 | +0.110 [+0.051, +0.218] |
| leaving out the discards won at once | 0.745 | 0.795 | +0.051 [+0.034, +0.069] |
| squared error to the exact target | 2,155 | 2,120 | -36 [-60, -16] |

Fitted 5-fold inside the test set it scores the same: 0.645 (+0.036 [+0.020, +0.057]), club
pair share 0.562, leaving out the discards won at once 0.794.

- **It replaces the fast round.** Both rounds in one sum: 0.651 (+0.001 [-0.002, +0.004] over
  the network round alone).
- **It needs all 64 layouts.** On the 856, 5-fold, against the engine form: +0.020 [+0.004,
  +0.047] on 64 layouts, -0.006 on 32, -0.013 on 16.
- **A longer round pays little.** 8 discards +0.026, 12 discards +0.029 (same set and fit), at
  two to three times the cost. Before the 24th discard 8 discards do add: 0.865 against 0.845.
- **More layouts than 64 would add at most +0.02 to +0.03.** With the play-out noise taken out
  (halves of 32 layouts) the network round states 0.665 to 0.672; by stage 0.855, 0.775 and
  0.454; leaving out the discards won at once 0.82.

Most of this gain was the value head's scale: with the result head the fast round reaches the
same 0.650, and the network round adds +0.025 on top (section 8).

**Phone time: an estimate, nothing here ran on a phone.** The review needs the network round
for two moves only, the human's and the first choice, and only where the human left the first
choice. That is 128 short play-outs of 8.4 network choices and one value read each (counted in
the runs). At the unit cost of Task 55's timing (a value read 3.0 ms in Node, 9 ms on a phone; a
network choice costs the same in these runs) that is about 11 thread-seconds a decision, against
7.6 for the whole review today. The engine's own 4-discard stage runs its reads at about a third
of that unit (0.85 s in Node for the stage), so the real figure may be nearer 4. A hand of 23
decisions takes 59 s on six phone threads today and lasts 127 s or more; six threads do the work
of 3.2 in that timing, so the 68 s left hold about 220 thread-seconds. At 11 thread-seconds the
network round fits when at most 20 of the 23 decisions need it; at 4 it always fits. Task 53's
harness can time it.

## 5. Other uses of the spare time

- **More fast play-outs to the end.** 1,024 in place of 512 add +0.002 (the split 0.622 to
  0.624; with the network round 0.651 to 0.652). With the play-out noise taken out altogether
  the fast readings state 0.625 against 0.597 as run the same way (5-fold, no cut at the first
  choice): unlimited fast play-outs would add less than +0.03.
- **The fast round on 256 layouts in place of 64.** No gain (0.633 to 0.644 against 0.645 for
  the network round on 64, same fit).
- **The network plays to the end on the guessed layouts.** This is the benchmark's own method,
  run on the app's guess of the hands (32 layouts stored for the test set; products of two
  halves of 16 take the play-out noise out). As one reading beside the liking, with unlimited
  layouts, it would state 0.72 [0.57, 0.91] of the benchmark's differences; leaving out the
  discards won at once 0.91; by stage 1.01 [0.76, 1.24], 0.82 [0.64, 1.00] and 0.47 [0.28,
  0.83]. That is about the most a review can state with the app's guess of the hands. But one
  play-out to the end is mostly luck. What a run on a given number of layouts would be expected
  to state, the multipliers fitted for that number:

  | layouts | 32 | 64 | 128 | 256 | 512 | 1,024 | unlimited |
  |---|---|---|---|---|---|---|---|
  | every move | 0.35 | 0.43 | 0.52 | 0.60 | 0.66 | 0.70 | 0.74 |
  | leaving out the discards won at once | 0.43 | 0.53 | 0.65 | 0.75 | 0.83 | 0.87 | 0.92 |

  (Arithmetic on the test set's moments, fitted on the same positions; the 5-fold figure for
  unlimited layouts is the 0.72 above.) It takes 256 layouts to match today's review. A
  play-out to the end takes 51 network choices on average (66 before the 24th discard, 27 from
  the 48th) against 8.4 for the round. For two moves on 256 layouts that is about 240
  thread-seconds a decision at the unit cost of section 4, an estimate; a whole hand has about
  760 on six threads. It does not fit. Section 11 tries it from the 48th discard alone, where
  a play-out is shortest.
- **What that run shows is the room above the value read.** On the same layouts, as single
  readings with the noise taken out, the network's round with a value read states 0.59 [0.48,
  0.72] (leaving out the discards won at once 0.72) and the play-out to the end 0.72 (0.91). In
  the full sum of section 4 the fast play-outs to the end make up part of that: 0.67 (0.82). A
  value head that read the rest of the hand as well as a play-out does would close the rest,
  nearly all of it before the 48th discard. Section 8 tries.

## 6. The guess of the hidden hands

The app's guess: a small network gives, for each other seat and tile kind, the chance of
holding 0 to 4 copies. Each seat gets 16 candidate hands drawn from those chances kind by
kind and keeps one, by a weight that prefers hands close to ready (`crates/search/src/world.rs`).
Nothing in it ties the kinds together beyond that preference, so it cannot say "this seat
waits on the 3-6 of bamboo".

**The app's sampler, varied.**

- **Workers' Tasks 52 to 52d**: a sampler that starts without the real layout did not reach
  the real layout's weight at 40, 160, 640 or 2,560 steps a turn (far above phone size), and a
  hand reading trained again scored level by its gate.
- **Another model in the same sampler** (`models/belief-order.mjnn`, which names the waiting
  seat better: skill 0.32 against 0.20), tilt 1.0: every move 0.550 against 0.600 for the
  app's, fitted the same way (-0.050 [-0.079, -0.026]). Still worse with the play-out noise
  taken out (-0.040 [-0.071, -0.014]).
- **A stronger preference for ready hands** (tilt 1.6 in place of 0.8): 0.570 (-0.030 [-0.047,
  -0.014]); level with the noise taken out (-0.008). It does state the danger better (late
  deal-in 2.1 % against 1.2 %, real 3.4 %).
- **Both samplers in one sum**: +0.000. **More candidate hands**: no gain on the danger gate.
- **A calibrated deal-in chance swapped into the stored readings** (fit on the fitting set):
  no measurable change in the review's error (-0.4 to -1.5 of 2,155 [-15, +13]). The fix is
  worth about 1 point a risky discard: real, but below what 213 late test positions resolve.

**A guess learned from the network's own play** (`experiments/hand_real.py`, `hand_model.py`,
`hand_ready.py`). In self-play of the app's network the real hidden hands are a fair draw of
what the player to act could not see. So a model fitted to them from the player's own input
row is a fair guess, with no sampler and no weights. The data: 100,000 self-play hands, 2.47
million decisions, none sharing a deal with the test or fitting positions. The model draws the
three hands one count at a time, seat by seat and kind by kind, each count given the counts
drawn so far, so every draw is a whole legal layout.

- **Model a** (a quarter of the data): the real three hands cost 44.2 nats held out, against
  47.0 for the same model drawing one kind at a time. Its drawn hands differ from the real
  ones in 0.568 of their tiles and from each other in 0.557 (a fair guess has the two equal).
  From the 48th discard its layouts state a deal-in chance of 1.7 % (real 3.1 %, the app's
  guess 1.2 %) and a waiting seat 12.6 % of the time (real 19.7 %, the app's guess 9.8 %).
- **Model c** (all the data): 42.9 nats. Four times the data moved it by 1.3 nats, so the
  model is near what its input gives. Its drawn hands are still ready too rarely late: 17 %
  at 48 to 59 discards and 25 % from the 60th, against 20 % and 35 % for the real hands.
- **Model d** (a quarter of the data; a readiness class for each seat is drawn first, then a
  hand of that class): ready nearly as often as the real hands (20 % and 32 %); drawn hands
  0.476 from the real ones and 0.462 from each other from the 60th discard.

In the review, on equal footing (64 layouts, the result head of section 8, play-outs to the
end on the same 64 layouts):

| | every move | 0 to 23 | 24 to 47 | 48 and later |
|---|---|---|---|---|
| the app's guess | 0.641 | 0.901 | 0.770 | 0.375 |
| model a | 0.633 (-0.008 [-0.035, +0.015]) | 0.885 | 0.733 | 0.399 (+0.024 [-0.022, +0.064]) |
| model d | 0.656 (+0.015 [-0.016, +0.046]) | 0.877 | 0.733 (-0.037 [-0.060, -0.005]) | 0.464 (+0.089 [+0.031, +0.133]) |
| the app's guess to the 48th discard, model d from it | 0.674 (+0.034 [+0.001, +0.067]) | 0.900 | 0.760 | 0.470 (+0.095 [+0.022, +0.152]) |

**The late gain of model d is not confirmed.** Pooled over all 3,048 positions against the
play-outs from the real hands, its squared error a position is lower than the app's guess's by
12.2 [-27.8, +4.9] of about 2,130, and from the 48th discard (611 positions) by 30.0 [-91.9,
+37.9]. With the roles of the two sets swapped it shows no gain at any stage (+3.2 [-17.0,
+24.2] over all). So +0.09 on 213 late positions shrinks to a gain the larger set cannot tell
from zero. It is not handed to the workers.

**The same readings on the benchmark's own kind of layouts.** The grids of the first look hold
the readings on 64 layouts of the app's guess and on 64 layouts of a walk over the benchmark's
range (another stream than the benchmark's halves). On the 856 positions, 5-fold, the
distilled head; the app's guess, then the walk's layouts:

| | 0 to 23 | 24 to 47 | 48 and later |
|---|---|---|---|
| fast round and play-outs to the end | 0.782, 0.754 | 0.716, 0.651 | 0.351, 0.714 |
| network round and play-outs to the end | 0.825, 0.834 | 0.756, 0.755 | 0.378, 0.746 |

Before the 48th discard the benchmark's own layouts do not lift the review: a better guess has
nothing to add there, and the limit is the reading. From the 48th discard they double the
score, because the walk stays at the real hands (section 9). A walk's 64 layouts are
correlated, so its figures before the 48th discard are floors for separate draws.

So the second idea, a guess carried through the hand, does not pay here in phone size. Why it
paid in Dou Dizhu and not here is not measured; a likely reason is the size of what is hidden:
there two hands and no wall, here three hands and the wall, over 60 tiles until the 48th
discard.

## 7. Weighting by standard error

Finished, negative (fit on the fitting set, test on the test set).

- Shrinking each reading by its own standard error: the best spread on the fitting set is no
  shrink at all; a fixed spread of 8 scores -0.017 [-0.039, +0.005] over every move.
- Showing a move above the first choice when it leads by 2 to 4 standard errors: every move
  -0.001 to -0.002, club pair share -0.05 to -0.16. No cut at all: -0.005, club -0.37.
- Own multipliers for each stage: -0.008; late squared error +57 [+13, +106].

## 8. A value head trained on real results

The phone's value head copies the self-play critic averaged over 16 uniform re-deals of the
hidden tiles (Task 40e). A uniform re-deal gives the other seats hands the play would not have
left them. The hidden tiles of a self-play position are themselves a fair draw of what the
play allows, so the hand's real result is a label that needs no re-deal
(`experiments/value_real.py`). The trunk stays frozen; only the head is fitted, by squared
error in points.

- **5,000 hands** (396,344 positions, 500 hands held out). The real result moves 1.9 points for
  each point of the distilled head's value: its scale is squashed and curved. Read through a
  rising curve the distilled head's squared error against the real result falls by 94 [55, 135]
  of 3,023. A head fitted to the results themselves overfits at once at this size and ends
  level with the curve.
- **100,000 hands** (`runs/evgap/value-real-100k`: 986,473 positions, one decision in eight
  kept, 10,000 hands held out). **The result head**: a head of the phone's shape (512 to 256
  to 4), fitted first to the critic at the real hidden tiles put on the scale of real results,
  then tuned on the real results themselves at a small rate; the best held-out epoch is kept.
  On the held-out hands its squared error against the real result is lower than the distilled
  head's through its curve by 56.6 [44.4, 68.9] of 2,744; by stage 27, 56, 63 and 147.
- **In the review's fast round**, on the same 64 layouts and the same play, only the value
  read differs. Multipliers fitted on the fitting set, tested on the test set:

  | review (fast 4-discard round) | every move | 0 to 23 | 24 to 47 | 48 and later |
  |---|---|---|---|---|
  | engine form | 0.609 | 0.780 | 0.719 | 0.409 |
  | distilled head through its curve | 0.626 | 0.828 | 0.733 | 0.413 |
  | result head | 0.650 | 0.906 | 0.774 | 0.391 |
  | result head before the 48th discard, distilled head through its curve from it | 0.656 | 0.914 | 0.772 | 0.404 |

  The result head against the distilled head through its curve: +0.024 [+0.004, +0.042] over
  every move. A switch of heads at the 36th, 48th, 54th or 60th discard scores 0.648, 0.656,
  0.656 and 0.649: not worth a second head in the engine.
- **In the network round** (section 4) the result head scores 0.675 over every move; 0.947,
  0.798 and 0.409 by stage. Multipliers: liking 0.065, value reads 0.857, results 0.995,
  play-outs to the end 0.022. With this head the value reads are on the scale of real points
  (0.86 against 1.0 for results) and the fast play-outs to the end add nothing more.

**The forms set by set** (`data/review-late/forms.json`; pair shares of the model humans):

| | every move | beginner | second choice | club | leaving out the discards won at once |
|---|---|---|---|---|---|
| **856 benchmark positions** | | | | | |
| engine form | 0.610 | 0.634 | 0.669 | 0.494 | 0.764 |
| result head, value reads and results apart | 0.637 | 0.655 | 0.738 | 0.563 | 0.810 |
| the same with the move reader (section 10) | 0.649 | 0.670 | 0.751 | 0.583 | 0.824 |
| result head, network round on every move | 0.659 | 0.683 | 0.765 | 0.575 | 0.832 |
| **218 fresh positions** | | | | | |
| engine form | 0.606 | 0.556 | 0.427 | 0.286 | 0.677 |
| result head, value reads and results apart | 0.705 | 0.677 | 0.579 | 0.375 | 0.783 |
| the same with the move reader | 0.719 | 0.678 | 0.562 | 0.381 | 0.795 |
| result head, network round on every move | 0.748 | 0.730 | 0.643 | 0.439 | 0.828 |

Multipliers of the result head's form: liking 0.070, value reads 0.761, results 0.618,
play-outs to the end 0.150 (512 layouts); stopped before the play-outs to the end: 0.085,
0.923, 0.725. Paired against the engine form on both sets together:

| | result head | with the move reader | network round on every move |
|---|---|---|---|
| every move | +0.041 [+0.015, +0.067] | +0.053 [+0.029, +0.084] | +0.066 [+0.037, +0.099] |
| 0 to 23 discards | +0.126 [+0.094, +0.161] | +0.137 | +0.167 |
| 24 to 47 | +0.055 [+0.026, +0.076] | +0.058 | +0.080 |
| 48 and later | -0.018 [-0.051, +0.024] | +0.004 | -0.001 |
| club pair share | +0.073 [+0.005, +0.129] | +0.091 [+0.044, +0.151] | +0.094 [-0.000, +0.189] |
| leaving out the discards won at once | +0.059 [+0.035, +0.083] | +0.072 | +0.086 |
| squared error to the exact target | -18.5 [-44.8, +12.1] | -27.1 [-55.1, +0.4] | -40.7 [-73.0, -8.5] |

On each set alone the result head's gain over every move holds: +0.027 [+0.004, +0.059] on the
856 and +0.099 [+0.065, +0.144] on the fresh set. Against the play-outs from the real hands
its gain is confirmed before the 24th discard (-41.8 [-71.1, -13.3] in squared error) and not
mid-hand (+13.5 [-30.9, +59.5]), where the benchmark is the more precise judge (section 9).
The network round against the result head's fast round: +0.025 [+0.013, +0.042] over every
move, club pair share +0.021 [-0.023, +0.097].

**More hands or a wider head would add little** (job 1932; the same fit on parts of the
90,000 fitting hands, each head scored on the same 98,943 held-out positions; gain in squared
error against the real result over the distilled head through its curve, of 2,744):

| hands | 5,600 | 11,200 | 22,500 | 45,000 | 90,000 |
|---|---|---|---|---|---|
| all stages | +36.2 | +40.8 | +45.3 | +53.8 | +56.4 [+43.9, +68.0] |
| 0 to 23 discards | +22.6 | +23.9 | +24.4 | +26.8 | +27.1 |
| 24 to 47 | +30.5 | +39.7 | +44.3 | +52.9 | +55.4 |

The last doubling added 2.6. A head fitted from scratch scores +54.6 at 256 wide and +56.2 at
1,024 wide; three times the rate +56.0. The head reads the trunk's merged output, 512 numbers
for the whole position. It has what that output gives.

So the value read was the limit before the 48th discard, and a head trained on real results
mends most of it at no phone cost: before the 24th discard the review goes from 0.78 to 0.91
(0.95 with the network round), at 24 to 47 from 0.72 to 0.77 (0.80). From the 48th discard it
does not help.

## 9. What the late figure is worth

**Two truths.** The benchmark's truth B plays out from layouts of a walk that starts at the
real layout. The exact target T plays out from the real hands themselves, with the undrawn wall
reshuffled 16 times. A review cannot see the hands. What it should state is the fair EV: the
mean of T over all the hands the play so far allows. Write M for it, and H for the rest of T,
the part only the real hands explain.

**What can be measured.** Three products, each summed over the moves of a position and
averaged over positions, with the play-out luck taken out by halves:

- A1, the exact target with itself: the fair EV's second moment m plus the second moment of H.
- A2, the exact target with the benchmark's truth: m plus the part of H the walk keeps.
- A3, the benchmark's two halves with each other.

For a review x that never sees the hands, the product of x with T equals the product of x with
M on average: the real hands are a fair draw. So the share of the fair EV that x states is
(2 E[xT] - E[x x]) / m. Both terms on top are measured without bias. Only m is not known. It
lies between two bounds:

- **below**, by the best review: E[xT] squared over E[x x], for any review without layout noise
  (R in the tables);
- **above**, by A2, if the walk keeps a positive part of H.

The share against the benchmark, the measure of the earlier studies, is the same top over A3.

| | 0 to 23 | 24 to 47 | 48 and later | all |
|---|---|---|---|---|
| A2 / A1 | 0.715 [0.49, 1.26] | 0.802 [0.66, 1.01] | 0.841 [0.67, 0.97] | 0.796 [0.68, 0.94] |
| A3 / A1 | 0.745 | 0.938 | 0.880 | 0.869 |
| A3 / A2 | 1.04 [0.85, 1.30] | 1.17 [0.94, 1.36] | 1.05 [0.93, 1.14] | 1.09 [0.99, 1.19] |
| exact target's second moment a position (A1) | 532 | 878 | 1,803 | 918 |

A3 is above A2 at every stage: the walk's two halves agree with each other more than the walk
agrees with the real hands' target. So the benchmark's truth is not a clean fair EV at any
stage. It carries something of the real layout that the exact target averages out (the real
order of the undrawn wall) and, late, most of the real hands (the workers' study of 12
December, section 6: 0.78 of what the real hands add from the 48th discard, 0.08 to 0.13
before). The two truths do agree on average: the benchmark's gaps are 0.975 [0.85, 1.15] of
the exact target's, and at every stage and rank of move the difference lies inside its range.

**The late test.** If the walk covered the hands the play allows, m would be near A2, 0.84 of
A1 late, and a review that states 0.34 of A1 would be weak. If the walk stays at the real
hands, m is much smaller and the same review is near the top. To tell the two apart the
network played every legal move to the end on 64 layouts of two guesses that never see the
real hands: the app's guess, and the learned guess (model a of section 6). 213 late test
positions; layout noise taken out by halves.

| late, 213 positions | share of A1 stated (R) | slope | the guess's own second moment |
|---|---|---|---|
| the app's guess | 0.464 [0.29, 0.73] | 0.90 [0.75, 1.09] | 0.576 of A1 |
| the learned guess | 0.399 [0.23, 0.66] | 0.86 [0.67, 1.03] | 0.544 of A1 |

The two guesses are built in different ways and their EVs correlate 0.945 [0.90, 0.99]. Both
state under half of A1, and the product of each with the exact target is 0.47 to 0.52 of A1.
For a perfect guess that product would be m itself. So the best estimate is that the fair EV
is about half of the exact target late (m about 0.5 A1), not 0.84: the late walk stays at the
real hands. Model d, whose hands are ready as often as the real ones and lie as far from the
real hands as from each other, says the same: the range of hands the play allows is broad late.
Two guesses can share a blind spot, so this is an estimate, not a proof. What holds either way:
m lies between 0.46 and 0.84 of A1 late.

**What follows.**

- No review that never sees the hands can score above m / A3 against the benchmark late: about
  0.57 if m is 0.5 A1, between 0.52 and 0.95 over the range of m. The late 0.41 of the earlier
  tables is a floor by a factor near 1.75.
- Against the fair EV the same reviews stand higher. The table gives what each states of A1
  ("as it is": 2 E[xT] - E[x x] over A1), the floor of its share of the fair EV (that over
  A2 / A1), and, late, the share if m is 0.5 A1.

  | review | every move: as it is | floor | 48 and later: as it is | floor | if m is 0.5 A1 |
  |---|---|---|---|---|---|
  | engine form | 0.476 | 0.597 | 0.339 | 0.403 | 0.68 |
  | result head (Task 57) | 0.496 | 0.623 | 0.356 | 0.424 | 0.71 |
  | result head and the move reader | 0.505 | 0.634 | 0.376 | 0.448 | 0.75 |
  | result head, network round on every move | 0.520 | 0.653 | 0.386 | 0.458 | 0.77 |

  Over the whole range of m the best review in phone time states between 0.45 and 0.82 of the
  fair EV late. Before the 48th discard the floors are 0.89 to 0.90 at 0 to 23 discards and
  0.69 to 0.73 at 24 to 47 for the three forms with the result head.
- **Two reviews can be compared late without knowing m.** For reviews that never see the
  hands, the difference of their squared errors to the exact target equals the difference of
  their squared errors to the fair EV on average. That is the late measure this study trusts:
  squared error to the exact target, pooled over the 611 late positions that have it.
- **A share late needs m**, and m needs layouts drawn afresh from all the hands the play
  allows. The workers' samplers did not get there in Tasks 52 to 52d; a walk that proposes
  whole hands from the learned model of section 6 is the route not tried. It would pin the
  late share. It would not raise it.

## 10. A move reader fitted on readings made with the real hands

The reading made on the real hands with the undrawn wall reshuffled, averaged over positions
that look alike to the player, is the reading a perfect guess of the hands would give on
unlimited layouts. A small head can learn it from what the player sees and state it in one
pass, with no layouts.

- **Tools**: `evpos` lists decisions of self-play hands; `evgrid labels=` reads each legal
  move on the real layout with the undrawn wall in several orders (value reads after the fast
  round, results reached inside the round, the fast play-out's end); `experiments/move_real.py`
  fits the reader on the network's frozen trunk and reads positions with it.
- **Data**: 327,468 decisions of 47,352 self-play hands, two wall orders each; one hand in
  twenty held out. No decision shares a wall with the test or fitting positions (checked).
- **The reader must read the per-tile features**, as the network's own move head does. A
  reader on the trunk's merged output states 0.32 of the real-hand value reads; the per-tile
  reader 0.59 (the first 55,000 decisions).
- **Held out** (16,448 decisions, wall-order noise taken out by halves), the reader on all the
  data states 0.651 of the real-hand value reads: 0.785 before the 24th discard, 0.775 at 24
  to 47, 0.556 at 48 to 59, 0.433 from the 60th. Of the results reached inside the round it
  states 0.055: who wins a discard at once cannot be read without the hands.
- **Alone with the liking** (one pass, no layouts, no play-outs) it scores 0.604 over every
  move, level with the engine's whole review today; 0.868, 0.701 and 0.369 by stage; club pair
  share 0.362.
- **Added to the result head's form** (multipliers: liking 0.054, value reads 0.579, results
  0.483, play-outs to the end 0.130, the reader's value reads 0.262, its results 0.248):
  +0.012 [+0.003, +0.023] over every move; from the 48th discard +0.023 [+0.011, +0.048], club
  pair share +0.057 [+0.014, +0.133], squared error to the exact target -36 [-81, -2]. Pooled
  over all 3,048 positions its squared error is about 2 of 2,130 under the result head's
  form, and 8 under it from the 48th discard: too little to tell from zero there. So its late
  gain holds against the benchmark and is not confirmed on the larger set of real hands.
- **Doubling the data** (three parts to six) raised the reader's own held-out share from 0.60
  to 0.65 and left the review where it was (0.663 and 0.662).

On a phone it would cost one more head on the trunk the review already evaluates. The engine
has no head of this shape; it is not handed to the workers for +0.01.

## 11. The benchmark's own noise, and the network's play-outs late

**One half of the benchmark as a review of the other.** Each half is 128 layouts with every
legal move played to the end once a layout. Scored like a review, at its best scale, a half
states 0.771 [0.717, 0.819] of the other: 0.577 before the 24th discard, 0.812 at 24 to 47,
0.883 from the 48th (where the two halves share the real hands). So the benchmark's own
method at half size is under 0.90 at every stage. By play-outs alone 0.90 would take about
840 play-outs to the end a move before the 24th discard, 270 at 24 to 47 and 150 from the
48th; 0.80 would take 375, 120 and 70. The phone's whole decision buys about 39 play-outs by
the network, for all moves together (estimate). The review in phone time (0.92, 0.78, 0.41)
is far above the half early, a little under it mid-hand, and far under it late.

**The network plays to the end, from the 48th discard only.** There a play-out is shortest
(27 network choices). 213 late test positions, 64 layouts of the app's guess, 5-fold; added
to the result head's form:

| late, 213 positions | share against the benchmark | squared error to the exact target | club pair share |
|---|---|---|---|
| result head's form | 0.391 | 2,081 | 0.398 |
| with the network's play-outs to the end on 64 layouts | 0.408 | 2,050 | 0.368 |
| on 32 layouts | 0.387 | 2,076 | 0.312 |
| on 16 layouts | 0.370 | 2,126 | |

On 64 layouts for two moves that is about 31 phone thread-seconds a late decision (estimate):
+0.017 late, +0.007 over every move, and nothing for the compared pair. Not worth the spare
time.

## 12. Against the goal of 0.90

| | every move | 0 to 23 | 24 to 47 | 48 and later | club pair share | leaving out the discards won at once |
|---|---|---|---|---|---|---|
| weight of the stage in the measure | | 0.207 | 0.398 | 0.395 | | |
| the review today (engine form) | 0.609 | 0.780 | 0.719 | 0.409 | 0.455 | 0.745 |
| result head, no extra phone time (Task 57) | 0.650 | 0.906 | 0.774 | 0.391 | 0.528 | 0.804 |
| the same with the move reader (section 10) | 0.662 | 0.917 | 0.776 | 0.413 | 0.546 | 0.817 |
| result head, network round on every move (over the phone's time) | 0.675 | 0.947 | 0.798 | 0.409 | 0.549 | 0.831 |
| one half of the benchmark as a review of the other (sees the real hands late) | 0.771 | 0.577 | 0.812 | 0.883 | | |
| the most a review that cannot see the hands can score, all before the 48th discard perfect | 0.83 (0.81 to 0.98) | 1 | 1 | 0.57 (0.52 to 0.95) | | |

- **Before the 24th discard the goal is met**: 0.91 with the result head, 0.78 today.
- **Over every move it is not met, and on this benchmark it cannot be met without seeing the
  hands.** With the review as it stands before the 48th discard (0.92 and 0.78), 0.90 over
  every move needs 1.0 from the 48th discard. With everything before the 48th discard perfect
  it still needs 0.75 there. The most a review that cannot see the hands can score there is
  0.57 at the best estimate (section 9). The row above takes the benchmark as a fair truth
  before the 48th discard; the measured products put its two halves a little closer to each
  other than to a fair EV there too (A3 over A2 1.04 and 1.17, ranges including 1), which
  would lower the top to about 0.76.
- **Against a fair truth late** the share cannot be pinned (section 9). With the best estimate
  (m half of A1 late: late shares 0.71 to 0.75, and the late hand weighing 0.27 in place of
  0.40) the review in phone time states about 0.79 to 0.80 over every move; over the whole
  range of the late bounds, 0.67 to 0.82. Then the middle of the hand is what holds it under
  0.90: it weighs 0.48 and stands at 0.78.
- **The middle of the hand** (24 to 47 discards): 0.77, and 0.80 with the network round on
  every move. The benchmark's own layouts do not lift it (section 6); more layouts and more
  play-outs do not (sections 4 and 5); a head trained on more hands or a wider one would not
  (section 8). Nothing tried in phone time adds more than 0.02 there.
- **From the 48th discard** nothing tried in phone time moves the review by more than about
  0.02: learned guesses of the hands, ready hands drawn as often as the real ones, 512
  play-outs to the end, the network's own play-outs to the end, the move reader.

What is left, none of it a study run in phone size:

- **A value read with more input than the trunk's merged output** (the per-tile features, as
  the move reader reads them), or a stronger network. The gain is not known; it is new engine
  and training work.
- **A sampler that covers the hands the play allows late.** It would say what the late review
  is worth (section 9); it would not raise it.
- **A review that reads the real hands** is a different measure: hindsight. With the hands
  known the cheap readings state 0.94 of the play-out from the real hands (section 2), and
  from the 48th discard that is close to what this benchmark rates. It would call a discard an
  error because of tiles the player could not know. The review runs after the hand, so the app
  could show such a line beside the EV; whether it should is the owner's call. Nothing here
  builds it.

## 13. For the workers

Two tasks are in the plan (`docs/plans/2026-11-16-self-play-network.md`).

- **Task 57: the review reads the result head, with own multipliers for value reads and for
  results reached inside the round.** Liking 0.070, value reads 0.761, results 0.618,
  play-outs to the end 0.150 on 512 layouts; stopped before the play-outs to the end 0.085,
  0.923, 0.725. The head is read by the review only; `ranked`, the hint, the grade and live
  play keep the distilled head. No extra phone time. Study figures on the 856 and on the fresh
  set: every move 0.637 and 0.705 (today 0.610 and 0.606), beginner 0.655 and 0.677 (0.634 and
  0.556), club 0.563 and 0.375 (0.494 and 0.286).
- **Task 58: in the hand's spare time the network plays the 4-discard round for the human's
  move and the first choice.** Timing first, with Task 53's harness; it is built only if a
  hand still fits. Liking 0.065, value reads 0.857, results 0.995, play-outs to the end 0.022;
  stopped 0.067, 0.878, 1.012. Study figures on the 856 and on the fresh set: beginner 0.683
  and 0.730, second choice 0.765 and 0.643, club 0.575 and 0.439.

Not handed over: the move reader (+0.01, needs a new head in the engine); the ready-hands
guess (late gain not confirmed); a second value head from the 48th discard (+0.006); the
network's play-outs to the end late (+0.007 at 31 thread-seconds a late decision).

## 14. Limits

- **The benchmark late.** From the 48th discard its truth follows the real hands, so shares
  there are floors for a review that guesses, and "leaving out the discards won at once" is the
  fairer reading. How much of a floor is an estimate (section 9): the fair EV's size late lies
  between 0.46 and 0.84 of the exact target's.
- **The middle of the hand.** The two truths do not agree on every comparison there: the
  result head gains against the benchmark and shows no gain against the play-outs from the
  real hands, and the learned guesses are the other way round. The exact target has one real
  layout a position, so it is the noisier judge before the 48th discard.
- **Small sets.** The fresh set has 218 positions and the late test 213. The club human's pair
  share on the fresh set (0.29 today) rests on few pairs. The expert-like human leaves the
  first choice so rarely that a handful of positions set its pair share: on the fresh set it
  falls from 0.81 to 0.47 with the result head, on the 856 it rises from 0.14 to 0.19. Neither
  says much.
- **Fits.** The multipliers come from 1,974 positions (989 for the network round). A fit on
  half of them moves the share over every move by 0.01 to 0.02.
- **Phone times are estimates.** Nothing here ran on a phone. The network round's cost comes
  from unit costs of Task 55's timing in Node, times 3.
- **The result head** was fitted on self-play of the network at temperature 1. The positions
  the review reads follow fast-bot or network rounds on guessed layouts: other positions. It
  helps there all the same (section 8).
- **The app would run the network round for two moves**, the human's and the first choice. The
  shares over every move here use it for every move; the pair shares are what the app's review
  would show.
- **Results told from value reads by whole numbers** (section 3): exact enough here; the engine
  knows which is which.
- **A mistake of the study's own.** Six more parts of reader data were queued with the wrong
  hand range and replayed hands already made. They were cancelled after seven minutes; no
  figure here uses them.

## 15. Files

- `crates/evcheck/src/bin/evdanger.rs`: how often a discard is won at once, with the real hands
  and by the guess (section 1). `crates/evcheck/src/bin/evgrid.rs`: options `draws=` and `tilt=`
  for the guess, `layouts_dir=` for layouts from files (section 6), `labels=`, `labels_net=`
  and `pack=` for readings on the real layout (section 10); the network round is `net_belief=1
  net_layouts=64`. `crates/evcheck/src/bin/evpos.rs`: decisions of self-play hands.
- `experiments/value_real.py` with `value_real_job.ps1` and `value_branch_job.ps1`: self-play
  hands with real results, value heads fitted on them, the curve, and the branch pairs (sections
  3 and 8). `experiments/value_curve.py` with `value_curve_job.ps1`: the result head's learning
  curve.
- `experiments/hand_real.py`, `hand_model.py`, `hand_ready.py` with `hand_real_job.ps1`: the
  learned guess of the hands (section 6).
- `experiments/move_real.py` with `move_real_job.ps1` and `evpos_job.ps1`: the move reader
  (section 10).
- `docs/study-results/data/review-late/forms.json`: every form's multipliers and its figures on
  each set, the multipliers for an answer stopped before the play-outs to the end, and the
  result head's learning curve.
- The scorers: `scripts/analysis/ev-gap/mj_late/` in the Dou Dizhu repo, with a README that says
  which script answers what.
- Run outputs: `runs/evgap/` (not in git). The result head is
  `runs/evgap/value-real-100k/head-ft.pt`; the whole network with that head is
  `value-real-ft.mjnn` beside it.
