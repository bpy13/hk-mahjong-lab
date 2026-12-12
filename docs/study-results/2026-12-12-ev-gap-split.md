# Why the hint picks well and states the EV differences badly: mahjong's part of a three-game study (2026-12-12)

The owner's question, 2026-12-12: "investigate the gap in generating an accurate EV, despite the
solvers are strong enough to predict good moves. ... The core problem is that the EV requires
simulations and is intrinsically a spread, so matching the EV is not that easy, in comparison to
aiming to win as much as possible which can be clearly verified". And, the same day: "make sure
the session knows this is a problem common to all 3 games".

The study covers Dou Dizhu, Big 2 and Hong Kong mahjong with the same measurements. The shared
report is in the Dou Dizhu repo: `docs/study-results/2026-12-12-ev-gap.md`. This note holds
mahjong's numbers, the new tool, and the work that follows for this repo.

It also runs the measurement this repo's own study asked for
(`docs/study-results/2026-12-12-ev-accuracy.md`, section 5, and option (c) of its entry in
`docs/inbox.md`): the steady search on the benchmark's own layouts, and with the network in
place of the fast bots. The choice between the inbox's options stays the owner's.

Every number is measured in this study unless it is marked *given* (from an earlier report in
this repo), *reading* (an interpretation) or *not measured*. Ranges in square brackets are 90 %
ranges from drawing the positions again. Two tables draw apart, so the same range can differ
in its last digit between them.

## Words

- **Hint**: `solver::ranked` at the "steady" setting `k3-n64-fast-d4`: the pick and two more
  moves, each with an EV in points.
- **Listed moves**: the two moves a hint shows beside the pick.
- **Difference**: a listed move's EV minus the pick's EV.
- **Layout**: one way the unseen tiles can lie: the three hidden hands and the order of the
  wall.
- **Tiles**: which layouts a method averages over. The card games' reports call it the hand
  guess.
- **Valuation**: how a method values one move in one layout. A **play-out** plays the hand to
  its end. The hint plays 4 discards and lets the value network read the position there (the
  **leaf**).
- **Benchmark**: `evcheck run`, the main set: 800 positions, two walks of 128 layouts each
  from the real wall, every legal move played to the end with the network in every seat.
- **Share**: how much of the benchmark's differences between listed moves the shown numbers
  account for. 1 is exact. 0 is what "equal" for every listed move scores. Below 0 misleads.
- **Miss**: 1 minus the share. **Its own spread** is the part of a miss that the estimate's
  own standard errors state. More layouts, drawn and valued the same way, remove that part
  and no other.
- **Settled**: a difference over 2 of its own standard errors.
- **EV error a move**: how far a move's own shown EV is from the benchmark's, root mean
  square, in points.

## The answer for mahjong

1. **The pick is good.** Against the best of its own listed moves it loses 0.45 points a
   position [0.24, 0.68]. A typical listed difference is 10.33 points.
2. **The shown differences are about half right.** The hint as built scores +0.45 [0.32, 0.58].
   "Equal" for every listed move scores 0. By stage it scores +0.53 before the 24th discard,
   +0.54 from the 24th to the 47th and +0.37 after.
3. **The EV itself is further off, and most of that error is common to a position's moves.** A
   shown EV is off by 13.82 [12.51, 15.26] points and reads +3.75 [2.94, 4.51] too high. 89 % of
   the squared error is common to the three moves, so it cancels in a difference. A stated
   difference is off by 7.69 [5.72, 9.80] points.
4. **The leaf valuation is the larger miss.** Take the benchmark's tiles in place of the hint's.
   The hint's valuation still leaves +0.37 [0.26, 0.53] of the squares beyond its own spread,
   and +0.28 [0.19, 0.42] with the network playing the 4 discards. Its spread is only 0.02, so
   more layouts do not remove the miss.
5. **The tiles are the second miss, and only late.** Value both sets of tiles by the benchmark's
   own play-outs. From the 24th to the 47th discard the hint's tiles leave +0.05 [-0.12, 0.25]
   of the squares beyond the spread. After the 48th they leave +0.60 [0.29, 0.89], against +0.08
   [0.03, 0.19] for the benchmark's tiles. With the hint's own valuation the right tiles raise
   the late share from 0.37 to 0.66 (gain +0.29 [-0.12, 0.57]). That stage holds 55 % of the
   squares.
6. **The fast bots are a small part.** The network in their place, up to the same leaf, adds
   +0.06 [0.03, 0.10] on the hint's tiles and +0.09 [0.05, 0.14] on the benchmark's.
7. **The "13 points" are the same leaf valuation, seen as a level.** With the benchmark's tiles
   and the network playing to the leaf, a shown EV is still off by 11.60 points and reads +3.76
   too high. 92 % of that is common to a position's moves and cancels in a difference. The rest
   is point 4.
8. **The benchmark's tiles at the hint's size, played out to the end, score 0.82 once each
   difference is pulled toward zero.** The range is [0.72, 0.87], and the gain over the hint as
   built is +0.37 [0.18, 0.53]. With the hint's own valuation the same tiles score 0.61, and
   0.70 with the network playing to the leaf. The cost is the walk that draws the tiles, 34.2 s
   of one PC thread a position, and 16.2 s for the play-outs: 127 times the hint's own call.
   That does not fit a phone.
9. **Play-outs to the end are right, and too noisy as stated.** They are the benchmark's own
   valuation. On the benchmark's tiles 64 of them score 0.49 as stated: 0.44 of the squares is
   their spread and 0.07 lies beyond it. One layout's spread is 5.3 times a typical difference.
   The pull toward zero takes most of that spread's cost out (point 8). It does not repair the
   tiles: on the hint's own tiles the pulled play-outs score 0.43.
10. **On the phone, a number only when it is settled.** Then its sign is right in 94 % of the
    cases the benchmark settles, on 16 % of the listed moves. No pull toward zero helps the hint
    as built: it understates its differences.
11. **The same holds in the other two games**, with two differences. With the right hands and
    play-outs, what is left in every game is spread. The card games' hints miss in the hand
    guess, at every stage: layouts drawn from what the rules allow almost never include the
    likely ones. Mahjong's hint misses in the leaf valuation first, and in its tiles only late.
    And mahjong's play-outs spread more widely, so its numbers need the pull toward zero where
    the card games' gain little from it. The shared report has the tables.

## 1. What was run

A new tool, `crates/evcheck/src/bin/evsplit.rs`, with the job script
`experiments/evsplit_job.ps1`. For each position of the main set it values the hint's three
moves in two sets of 64 layouts:

- **the hint's tiles**: the 64 worlds the steady search draws from its belief sampler, with
  its weights, clipped as the app clips them;
- **the benchmark's tiles**: 64 layouts from a walk over the benchmark's range. The walk
  starts at the real wall, as the benchmark's two walks do, on random numbers of its own. It
  burns 3,000 steps, then keeps a layout every 100 steps: 9,400 steps.

Each move in each layout is valued four ways:

- **the hint's valuation**: fast rule bots play 4 discards, then the value network reads the
  leaf;
- **the network to the leaf**: the same leaf, with the benchmark's play model playing the 4
  discards;
- **fast bots to the end** of the hand;
- **the network to the end**: the benchmark's own play-out.

796 of the 800 positions are scored. The other 4 have a legal win and are left out, as in the
repo's study. All 796 have a record of this tool.

Two checks are built into the run. The tool's copy of the hint equals the app's own call in
every position (largest gap 0.00 points). And the benchmark's valuation on the benchmark's tiles
reads the EV +0.06 [-0.36, 0.48] points too high: no bias against the benchmark.

**A decision inside a claim window** (122 of the 796 scored positions). A layout of the
benchmark starts before anyone has declared, so a seat ahead of the player may be asked first.
The tool lets those seats declare as the benchmark does, then values the player's move. In 9 %
of these positions some layout has a seat declaring ahead; the mean share of such layouts is
0.04.

A first version of the tool gave the player's move to the seat asked first. Ten positions
stopped on an impossible move, which exposed it. Its leaf and fast-bot values on the
benchmark's tiles were wrong in window decisions. The tool was fixed and ran every window
decision again. Turn decisions were never affected: the fixed tool reproduces the first-version
record of position 61 field for field. A record of the fixed tool carries `"tool": 2`, and the
scoring script does not use a first-version record of a window decision.

The scores come from one script shared by the three games,
`scripts/analysis/ev-gap/split_games.py` in the Dou Dizhu repo. Its output for this repo is
`gap-three-mahjong.txt` there.

## 2. The listed differences

| | Listed moves, positions | Typical difference (RMS) | Median size | Share of all listed squares | The benchmark's own noise, share of the squares | One layout's spread, in typical differences |
|---|---|---|---|---|---|---|
| All | 1,495 in 796 | 10.33 | 2.31 | 100 % | 11.8 % | 5.3 |
| 0-23 discards before | 629 in 327 | 4.02 | 2.09 | 6 % | 44.3 % | 14.2 |
| 24-47 | 581 in 310 | 10.24 | 2.31 | 38 % | 10.3 % | 5.4 |
| 48+ | 285 in 159 | 17.60 | 3.12 | 55 % | 6.6 % | 2.8 |
| Turn decisions (which tile to throw) | 1,346 in 674 | 9.92 | 2.25 | 83 % | 12.5 % | 5.4 |
| Claim decisions (take a discard or pass) | 149 in 122 | 13.45 | 3.56 | 17 % | 8.4 % | 4.7 |

- Differences are in points. The squares are the squared differences: the share weighs a
  move by them.
- The squares sit in few moves. The largest 5 % of the moves hold 83 % of them.
- Early differences are small, and the benchmark's own noise is 44.3 % of their squares. So
  early shares have wide ranges.
- One layout's spread is 5.3 times a typical difference. Worked out from that: rightly drawn
  layouts, each valued by one play-out, need to number 28 to score 0, 56 to score 0.5 and 282 to
  score 0.9.
- The pick loses 0.45 points a position to the best of its own listed moves. A listed move is
  better beyond the benchmark's noise in 7 % of the positions.
- The network's own liking for a move carries little of the differences: correlation +0.25,
  share +0.09 at its best scale.

## 3. Who gets the differences right

Share [90 % range]; 1,495 listed moves in 796 positions; the gain is over the hint as built.

| Estimate | Share | Gain |
|---|---|---|
| The hint as built | +0.45 [0.32, 0.59] | |
| The benchmark's tiles, the hint's valuation | +0.61 [0.44, 0.73] | +0.16 [-0.06, 0.38] |
| The hint's tiles, the network to the leaf | +0.51 [0.37, 0.66] | +0.06 [0.03, 0.09] |
| The benchmark's tiles, the network to the leaf | +0.70 [0.57, 0.80] | +0.25 [0.06, 0.45] |
| The hint's tiles, fast bots to the end | -0.23 [-0.75, 0.04] | -0.68 [-1.23, -0.38] |
| The benchmark's tiles, fast bots to the end | +0.20 [-0.25, 0.43] | -0.25 [-0.75, 0.06] |
| The hint's tiles, the network to the end | -0.07 [-0.47, 0.17] | -0.51 [-0.92, -0.29] |
| The benchmark's tiles, the network to the end | +0.49 [0.19, 0.66] | +0.05 [-0.31, 0.30] |
| The benchmark's tiles, 16 layouts: the hint's valuation / the network to the leaf / the network to the end | +0.47 / +0.57 / -0.93 | |
| The benchmark's own first 64 / 16 / 1 layouts | +0.48 / -1.02 / -30.86 | |

The two parts, each cell a share:

| Valuation | The hint's tiles | The benchmark's tiles | Gain from the tiles |
|---|---|---|---|
| The hint's valuation | +0.45 | +0.61 | +0.16 [-0.06, 0.38] |
| The network to the leaf | +0.51 | +0.70 | +0.19 [-0.02, 0.39] |
| Fast bots to the end | -0.23 | +0.20 | +0.43 [0.24, 0.65] |
| The network to the end | -0.07 | +0.49 | +0.56 [0.36, 0.78] |

By stage (each cell: the hint's tiles, the benchmark's tiles):

| Discards before | Share of the squares | The hint's valuation | The network to the leaf | The network to the end |
|---|---|---|---|---|
| 0-23 | 6 % | +0.53, +0.42 | +0.55, +0.42 | -2.74, -2.18 |
| 24-47 | 38 % | +0.54, +0.57 | +0.63, +0.65 | +0.08, +0.51 |
| 48+ | 55 % | +0.37, +0.66 | +0.42, +0.76 | +0.14, +0.79 |

The gain from the benchmark's tiles with the hint's valuation, by stage: -0.11 [-0.27, 0.01] /
+0.03 [-0.11, 0.16] / +0.29 [-0.12, 0.57].

By kind of decision:

| | Turn decisions | Claim decisions |
|---|---|---|
| Listed moves, positions | 1,346 in 674 | 149 in 122 |
| The hint as built | +0.45 [0.31, 0.62] | +0.45 [0.23, 0.53] |
| The benchmark's tiles, the hint's valuation | +0.67 [0.49, 0.79] | +0.33 [0.14, 0.44] |
| The benchmark's tiles, the network to the leaf | +0.74 [0.57, 0.83] | +0.52 [0.32, 0.65] |
| The benchmark's tiles, the network to the end | +0.47 [0.11, 0.65] | +0.58 [-0.07, 0.79] |

**How much of a miss is spread.** The miss is 1 minus the share. An estimate's own spread is
the sum of its squared standard errors over the benchmark's squares. More layouts, drawn and
valued the same way, would remove that part and no other.

| Estimate | Miss | Its own spread | Beyond the spread |
|---|---|---|---|
| The hint as built, every scored position (scatter between 8 runs) | 0.55 | 0.04 [0.03, 0.05] | +0.52 [0.37, 0.64] |
| The hint as built (the tool's copy) | 0.55 | 0.03 [0.02, 0.04] | +0.53 [0.38, 0.65] |
| The benchmark's tiles, the hint's valuation | 0.39 | 0.02 [0.01, 0.03] | +0.37 [0.26, 0.53] |
| The hint's tiles, the network to the leaf | 0.49 | 0.03 [0.02, 0.04] | +0.46 [0.30, 0.62] |
| The benchmark's tiles, the network to the leaf | 0.30 | 0.02 [0.01, 0.03] | +0.28 [0.19, 0.42] |
| The hint's tiles, fast bots to the end | 1.23 | 0.76 [0.53, 1.15] | +0.48 [0.32, 0.65] |
| The benchmark's tiles, fast bots to the end | 0.80 | 0.48 [0.34, 0.76] | +0.32 [0.20, 0.52] |
| The hint's tiles, the network to the end | 1.07 | 0.74 [0.52, 1.13] | +0.33 [0.11, 0.53] |
| The benchmark's tiles, the network to the end | 0.51 | 0.44 [0.31, 0.68] | +0.07 [0.01, 0.15] |

Beyond the spread, by stage. The first two columns show a leaf valuation on the benchmark's
tiles: its own miss. The last two value the hint's tiles and the benchmark's by the
benchmark's own play-outs: the tiles' miss alone.

| Discards before | The hint's valuation, the benchmark's tiles | The network to the leaf, the benchmark's tiles | Play-outs to the end, the hint's tiles | Play-outs to the end, the benchmark's tiles |
|---|---|---|---|---|
| 0-23 | +0.57 [0.40, 0.88] | +0.57 [0.33, 1.15] | -0.38 [-2.22, 0.13] | +0.25 [-0.36, 1.49] |
| 24-47 | +0.41 [0.26, 0.61] | +0.33 [0.20, 0.51] | +0.05 [-0.12, 0.25] | +0.02 [-0.08, 0.16] |
| 48+ | +0.32 [0.18, 0.58] | +0.21 [0.11, 0.42] | +0.60 [0.29, 0.89] | +0.08 [0.03, 0.19] |

- **The leaf valuation is the larger miss.** On the benchmark's own tiles the hint's valuation
  still leaves +0.37 [0.26, 0.53] of the squares beyond its spread, and +0.28 [0.19, 0.42] with
  the network playing to the leaf. The value network read 4 discards on is not the play-out
  value, between moves as well as in level. More layouts would not help.
- **The tiles are the second miss, and only late.** After the 48th discard the right tiles raise
  the share from 0.37 to 0.66 (gain +0.29 [-0.12, 0.57]). Valued by the benchmark's own
  play-outs, the hint's tiles leave +0.60 [0.29, 0.89] beyond the spread there and +0.05 [-0.12,
  0.25] in the middle of the hand.
- With a leaf valuation the right tiles gain +0.16 [-0.06, 0.38] and +0.19 [-0.02, 0.39] over
  the whole hand. The ranges reach zero or near it: few moves hold the squares. With play-outs
  to the end the late gain is settled (+0.65 [0.36, 1.00]).
- **The fast bots are a small part.** The network in their place adds +0.06 [0.03, 0.10] on the
  hint's tiles and +0.09 [0.05, 0.14] on the benchmark's.
- **Play-outs to the end are the right valuation and too noisy as stated.** They are the
  benchmark's own valuation. 64 of them score 0.49 on the right tiles: 0.44 of the squares is
  their spread and 0.07 lies beyond it. In the middle of the hand they score +0.08 on the hint's
  tiles and +0.51 on the benchmark's. Most of that gap is spread: beyond their spread the two
  miss +0.05 [-0.12, 0.25] and +0.02 [-0.08, 0.16]. The hint's clipped weights leave its 64
  worlds worth 42. Pulled toward zero the play-outs score 0.82 (section 6).
- **16 layouts are too few** for the leaf valuation as well (+0.47 against +0.61).
- Claim decisions (take a discard or pass): the hint as built scores +0.45, the benchmark's
  tiles +0.33 with the hint's valuation and +0.52 with the network to the leaf (few moves; the
  ranges overlap, so no gain from the tiles shows there).

## 4. The EV itself: the "13 points"

The repo's study leads with the EV error a move: 12.88 points over every legal move, reading
5.96 too high (*given*, 856 positions). The same measure here, on the hint's three moves (2,291
moves in 796 positions; the last column is the error of a stated difference between listed
moves):

| Estimate | EV error a move | Reads too high by | Common to a position's moves | Error of a difference |
|---|---|---|---|---|
| The hint as built | 13.82 [12.51, 15.26] | +3.75 | 89 % | 7.69 |
| The benchmark's tiles, the hint's valuation | 12.45 [11.43, 13.48] | +2.72 | 91 % | 6.45 |
| The hint's tiles, the network to the leaf | 13.25 [11.94, 14.66] | +4.65 | 89 % | 7.24 |
| The benchmark's tiles, the network to the leaf | 11.60 [10.72, 12.43] | +3.76 | 92 % | 5.66 |
| The hint's tiles, the network to the end | 12.15 [10.77, 13.62] | +2.28 | 73 % | 10.67 |
| The benchmark's tiles, the network to the end | 7.45 [6.91, 7.98] | +0.06 | 68 % | 7.36 |

By stage, the hint's valuation on the hint's tiles and then on the benchmark's:

| Discards before | EV error a move | Reads too high by | Error of a difference |
|---|---|---|---|
| 0-23 | 9.40, 9.23 | +2.29, +2.08 | 2.77, 3.07 |
| 24-47 | 14.59, 14.35 | +3.86, +3.43 | 6.97, 6.72 |
| 48+ | 19.18, 14.27 | +6.66, +2.68 | 13.94, 10.25 |

By kind, the hint as built: turn decisions are off by 13.49 points a move (+3.60 too high),
claim decisions by 16.05 (+4.82 too high). A stated difference is off by 7.39 and 10.00 points.

- **The 13 points are an error of the level.** 89 % of the squared error is common to the three
  moves of a position. It cancels in a difference.
- **The tiles are part of it only late.** After the 48th discard the benchmark's tiles cut the
  error from 19.18 to 14.27 points and the excess from +6.66 to +2.68. Before the 48th discard
  they change little.
- **The fast bots are not part of it** (13.82 against 13.25 with the network to the leaf).
- **What stays is the leaf.** With the benchmark's tiles and the benchmark's play model up to
  the leaf, the EV is still off by 11.60 points and reads +3.76 too high. The value network read
  4 discards on is not the play-out value. The repo's study measured the same network on whole
  positions: 13.96 points, +3.53 too high (*given*). The part of this error that is not common
  to a position's moves is the leaf valuation's miss between listed moves (section 3).
- **Play-outs to the end remove the level error and not the difference error.** On the
  benchmark's tiles their EV is off by 7.45 points and reads +0.06 [-0.36, 0.48] too high.
  *Reading*: that is mostly the noise of 64 play-outs. One play-out has a spread of 44 points
  (*given*), so 64 leave about 5.5. Between two moves less of that noise cancels (68 % common),
  so a difference is off by 7.36 points.

## 5. What the method costs

One PC thread, seconds a position (median / mean / 90 %):

| Part | Seconds |
|---|---|
| The hint's own call | 0.4 / 0.4 / 0.5 |
| The walk that draws the benchmark's 64 layouts | 34.2 / 34.8 / 50.7 |
| The hint's valuation on 64 layouts | 0.4 / 0.4 / 0.5 |
| The network to the leaf on 64 layouts | 3.5 / 3.4 / 4.5 |
| Fast bots to the end on 64 layouts | 0.1 / 0.2 / 0.2 |
| The network to the end on 64 layouts | 16.2 / 17.1 / 28.4 |

- With the hint's valuation the walk is the whole added cost: 86 times the hint's own call.
  Play-outs to the end add 16.2 s, which makes 127 times. The walk makes a median 16,468 network
  calls a position and accepts 14 % of the proposals it weighs.
- Its 64 kept layouts are 64 distinct sets of drawn tiles (median). A kept layout differs from
  the real wall in 89 % of the hidden drawn tiles. So the walk leaves its start.
- The hint's 64 worlds are worth 34 by their own weights (42 as the app clips them). Those
  weights correct the sampler toward its belief network, not toward the play. What the worlds
  are worth under the play is *not measured*: a world holds the hidden hands but not the order
  the tiles were drawn in, which the benchmark's weight needs.
- The app allows a hint 8 s, its own limit. The hint already takes a median 4.4 s on the
  phone (*given*, an estimate). The walk is far outside that.
- A walk from a cold start (not the real wall) was *not run*. A live hint cannot start at the
  real wall.

## 6. The display rule and the pull toward zero

**The display rule.** Show a difference only when it is over 2 of its own standard errors.
"Sign right" counts the shown moves whose sign the benchmark itself settles.

| | The hint as built | The benchmark's tiles, the hint's valuation | The benchmark's tiles, the network to the end |
|---|---|---|---|
| Sign right, every number shown | 0.71 | 0.78 | 0.76 |
| Sign right, settled numbers only | 0.94 | 0.87 | 0.95 |
| Moves that keep a number | 16 % | 37 % | 12 % |
| Share with the rule (as shown) | +0.43 (+0.45) | +0.62 (+0.61) | +0.72 (+0.49) |
| The benchmark lies within 2 standard errors of the stated number | 87 % | 86 % | 93 % |
| The same, for moves with at least a typical difference | 39 % | 30 % | 89 % |

- The rule works on the hint as built: a settled number has the right sign in 94 %. Few moves
  keep a number.
- The error bars are not honest for the large differences, with either set of tiles, as long
  as the leaf valuation is used. Its own error does not show in the scatter between layouts.
- Play-outs to the end have honest error bars and settle few moves.

**The pull toward zero.** A noisy estimate overstates differences, and a factor below 1
repairs that. The factor is fitted on half the positions and scored on the other half.

| The hint as built, every scored position | |
|---|---|
| Share as stated | +0.45 [0.32, 0.58] |
| One factor for the whole hand: the factor, the share, the gain | 1.29, +0.46, +0.02 [-0.03, 0.05] |
| One factor a stage: the factors, the share, the gain | 2.17 / 1.27 / 1.24, +0.44, -0.00 [-0.09, 0.05] |

- Every factor is above 1: the hint understates its differences. No pull helps it.
- On the benchmark's tiles with the hint's valuation a pull loses (-0.03 with one factor).

**The pull on play-outs to the end.** Each difference is pulled by its own size in standard
errors. The constants are fitted on half the positions and scored on the other half.

| 64 play-outs to the end | As stated | One factor for every move | Pulled by its size in standard errors | Gain of the last |
|---|---|---|---|---|
| The benchmark's tiles | +0.49 | +0.67 [0.52, 0.74] | +0.82 [0.72, 0.87] | +0.32 [0.21, 0.51] |
| The hint's tiles | -0.07 | +0.32 [0.17, 0.46] | +0.43 [0.28, 0.61] | +0.50 [0.30, 0.88] |

- **Right tiles, play-outs to the end and the pull score 0.82.** On the same positions that is
  +0.37 [0.18, 0.53] above the hint as built, +0.21 [0.11, 0.32] above the hint's valuation on
  the same tiles and +0.12 [0.04, 0.20] above the network playing to the leaf. It is the highest
  share in this run.
- With each stage's own constants it scores +0.42 [0.07, 0.53] / +0.78 [0.63, 0.87] / +0.86
  [0.73, 0.92], and +0.80 over the hand. Before the 24th discard its gains over the two leaf
  valuations are not settled (+0.12 [-1.03, 0.36] and +0.12 [-1.06, 0.39]).
- The pull is strong: a difference of 1 / 2 / 4 standard errors keeps 0.12 / 0.36 / 0.69 of
  its size.
- It costs 16.2 s a position for the play-outs, against 0.4 s for the hint's leaf valuation, on
  top of the walk's 34.2 s.
- On the hint's own tiles the same pull gives 0.43 [0.28, 0.61]: about the hint's own share
  (0.45). The pull repairs the spread and not the tiles.
- The constants come from this one position set. A second set would test them.

## 7. Is the benchmark sound

No exact count is possible in mahjong, so three weaker checks (`bench_checks.py mahjong` in
the Dou Dizhu repo, output `gap-bench-mahjong.txt`):

- The benchmark's two walks end as far from the real tiles as from each other: mean hand
  distance 0.508 against 0.513.
- They are nearer the real tiles by 5 % or more in 26 % of the positions and farther in
  16 %. That is a mild lean in a minority.
- The walks accept a median 14.5 % of the steps they weigh. Layouts 32 apart are as far from
  each other (0.484) as two walks are.
- The benchmark's own noise is 11.8 % of the listed squares. The shares above are scored with
  its two walks as two independent parts, which keeps that noise out.
- This study's walk is a third walk on its own random numbers. Its 64 layouts with the
  benchmark's valuation read the EV with no excess (section 1).

## 8. What this means for the open question, and work that follows

The inbox asks: keep the search, train an EV network, measure the cause first, or switch to a
one-round look-ahead. This run is the measurement of option (c).

- For the differences between listed moves there are two causes. The larger is the leaf
  valuation: on the benchmark's own tiles the value network read 4 discards on still misses 0.37
  of the squares (0.28 with the network playing to the leaf). More layouts do not remove it.
- The second is the belief model's tiles after the 48th discard: +0.29 of share there and +0.16
  over the hand, by the best estimate. That stage holds 55 % of the squares.
- The play-out bots are a small cause: +0.06 to +0.09 of share.
- The "13 points" are the same leaf valuation, seen as a level. 89 % of that squared error is
  common to a position's moves and cancels. The rest is the larger cause above.
- A one-round look-ahead (option d) reads the same value network through the same belief
  model, and scores the same 0.42 (*given*). Nothing here separates it from the search.
- An EV network on careful labels (option b) was not tested here. In Dou Dizhu and Big 2 a
  network's number alone scores about 0 between listed moves (the shared report, section 4).
- *Reading*: the run points at how the search values a leaf, not at the search. Off the phone
  the leaf can be dropped: play-outs to the end on the right tiles score 0.82 once pulled toward
  zero. Whether a leaf further on, a refit value head or a mix with play-outs repairs it at the
  hint's cost is *not measured* (item 1 below).

Work that follows, each for a worker to plan (none is built here):

1. **The leaf valuation.** It is the larger part of the miss between listed moves. On the
   benchmark's own tiles the hint's valuation leaves 0.37 of the squares beyond its spread, and
   0.28 with the network playing to the leaf. More layouts do not remove it, and it needs no
   better tiles. *Not measured*: whether a leaf further on (8 or 12 discards), a refit value
   head or a mix with play-outs repairs it. `evsplit` can score each on the benchmark's tiles.
   Done when a leaf valuation leaves under 0.1 beyond its spread there, at a cost the hint can
   pay.
2. **Make the belief model right late in the hand** (the repo's open belief item). This study
   prices it. After the 48th discard the right tiles raise the share from 0.37 to 0.66 (gain
   +0.29 [-0.12, 0.57]), and that stage holds 55 % of the squares. `evsplit` gives the ceiling:
   its cell "the benchmark's tiles, the hint's valuation". Done when the hint's late share is
   inside that cell's range.
3. **Off the phone, value the hint's moves on 64 layouts from the walk** (server hint, stored
   puzzles, review, labels). `evsplit` is the reference. Play-outs to the end, each difference
   pulled toward zero by its size in standard errors, score 0.82 at 51.6 s a position on one PC
   thread. The hint's valuation scores 0.61 at 34.6 s. The network playing to the leaf scores
   0.70 at 37.7 s. Done when a second position set confirms the pull's constants.
4. **Run the walk from a cold start, and shorter.** Start at a world of the belief sampler in
   place of the real wall. Done when the share is known at 9,400 steps and at a tenth of
   that.
5. **Play-outs to the end at 64 layouts need the pull toward zero** where a difference is shown.
   As stated they score 0.49 on the benchmark's tiles and -0.07 on the hint's. Pulled by their
   size in standard errors they score 0.82 and 0.43.
6. **The value network's level.** On the benchmark's tiles the leaf valuation reads 2.72 and
   3.76 points too high (fast bots, then the network, to the leaf) and is off by 12.45 and 11.60
   points. Most of that cancels between moves; the rest is item 1. It matters most where one EV
   is shown as a number of its own.
7. **The display rule** costs nothing and is ready to build: a number between listed moves
   only when it is settled.
8. *Unverified*, for a worker to check: in a claim window the app's hint starts from a state
   that already holds the declarations of the seats ahead. How the belief sampler treats them
   was not examined.

## 9. Not run

- A leaf further on, a refit value head, or a mix of the leaf and play-outs (item 1 of
  section 8).
- A walk from a cold start, and a shorter walk.
- What the hint's 64 worlds are worth once weighed by the play.
- An EV network trained on careful labels (the inbox's option (b)).
- Every legal move: the tool values the hint's three moves only. The repo's study covers
  every legal move.
- Phone timings: the times here are one PC thread.
- The 60 positions of the "big" set.

## 10. How to reproduce

Build with rustup's cargo first on `PATH` (the repo's `CLAUDE.md`), tuned to the PC, and
freeze the binary so a later rebuild does not change a queued job:

```powershell
$env:RUSTFLAGS = '-C target-cpu=native'; $env:CARGO_TARGET_DIR = 'target\native'
cargo build --release -p mahjong-evcheck --bin evsplit
Copy-Item target\native\release\evsplit.exe runs\evgap\evsplit2.exe
```

Queue it through the PC's job queue with `experiments/evsplit_job.ps1` (its header gives the
command). This study ran positions 60 to 859 in four parts (`step=4 offset=0..3`) into
`runs/evgap/split-0` to `split-3`, and the window decisions again with the fixed tool
(`only=window`) into `runs/evgap/split-w`: about 27 thread-hours of queue time in all, 17.1 of
them in the records in use. The same command continues a stopped run.

Score it from the Dou Dizhu repo (`<mj>` is this repo):

```
python scripts/analysis/ev-gap/split_games.py mahjong <mj>/runs/evcheck/main <mj>/runs/evgap/split-0 <mj>/runs/evgap/split-1 <mj>/runs/evgap/split-2 <mj>/runs/evgap/split-3 <mj>/runs/evgap/split-w
```

Checks run on the tool before the push: `cargo fmt --check`, `cargo clippy -p mahjong-evcheck
--all-targets --no-deps -- -D warnings`, `cargo test --workspace` (the tool has 5 tests of its
own). Clippy without `--no-deps` stops on two older warnings in `crates/hk/src/position.rs`,
which this change does not touch. The Python and web suites were not run by hand: no Python
or web file changed.
