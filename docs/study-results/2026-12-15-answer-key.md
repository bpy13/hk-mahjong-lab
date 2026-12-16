# The answer key made again, without the real hidden tiles (Hong Kong mahjong)

Study of 2026-12-15, by the EV research session. It follows `2026-12-15-review-late.md` and
uses its words and measures. The owner asked on 15 December for the answer key to be reworked:

> "the benchmark should be based on many combinations of plausible hidden tiles, not just the
> current one. Please refer to other games: in late game there should be only a few plausible
> combinations realistically speaking"
>
> "I expect the benchmark to be tested against previous best version to see if it truly does
> perform better. Please also check if that has been done for other games, even though we know
> it's not done for mahjong"
>
> "under the correct mahjong EV, I expect the 0.9 benchmark to be reached"

The same day he had ruled the late key wrong: "using the hidden tiles gives wrong EV as I've
already previously told you".

## The answer in short

TODO(results)

## Words

- **Answer key** (benchmark, truth): for one decision, the mean points of every legal move when
  the network plays every seat to the end of the hand.
- **Public facts**: what the player to move has seen. Own tiles, every discard, every meld, and
  every chance to call that a seat let pass. Not among them: whether a discard came from the
  hand or was the tile just drawn (the **drawn-tile mark**, 摸打 or 入章). The owner ruled on
  2026-11-20 that nobody can tell (section 2).
- **Layout**: one way the hidden tiles can lie: the three other hands and the order of the wall.
- **Weight** of a layout: the chance that the three other seats, holding those tiles, play
  exactly as they were seen to play (the network at temperature 1, the benchmark's own player).
  A fair key draws layouts in proportion to their weights.
- **Fair EV**: a move's mean result over the layouts drawn that way. It is what a review that
  cannot see the hands should state.
- **Half**: the key is made twice from separate draws, half A and half B. A review is scored
  against both, so the key's own noise drops out, as long as the halves share nothing but the
  public facts.
- **Share**: 1 - sum((A - X)(B - X)) / sum(A B) over every legal move but the network's first
  choice, all numbers taken as gaps to that first choice; X is the review's figure.
- **Old key**: the stored key of `evcheck run` (`runs/evcheck/main`, `big`, `fresh`).
  **New key**: the one this study makes (`evkey run`).
- **Exact target**: the network's play-out from the real hands with the wall reshuffled 16
  times (the stored `runs/evgap/x4-*` files). It reads the real hands on purpose. It is no key;
  it serves here as a yardstick, because its mean over hands is the fair EV.
- **Test set**, **fitting set**, **today's review**, **result head**, **second pass**: as in
  the third look. Today's review is Task 55's form, the result head came with Task 57, the
  second pass with Task 58.
- Ranges in brackets are 90 % ranges from redrawing positions, paired where two things are
  compared.

## 1. What the old key did

Two things read the real hidden tiles. Both are sourced from the code and the stored files.

**The stored key's walk started at the real wall.** `evcheck run` samples whole walls by a
random walk: swap two hidden tiles, keep the swap by the ratio of the weights. The walk starts
at the real wall (`record_walk`), takes 5,000 steps, then keeps a layout every 100 steps. Both
halves start at that same wall. The key's own record of how far it moved, over the 1,074 scored
positions:

| discards | positions | other hands' tiles that differ from the real ones | that differ between the two halves |
|---|---:|---:|---:|
| 0 to 23 | 447 | 0.61 | 0.62 |
| 24 to 47 | 414 | 0.48 | 0.48 |
| 48 and later | 213 | 0.36 | 0.37 |

Late in the hand almost two thirds of the other seats' tiles in a layout were still the real
ones. The first study (`2026-12-12-ev-accuracy.md`, section 6, 13 December) had already found
that this walk does not cover the late range: a walk moved 20 free steps away from the real
layout was still 6.7 units of log weight under it after 9,400 steps, and from the 48th discard
the key's EV carried 0.78 of what the real hands add to the app's reading (0.08 before the 48th
discard). So late in the hand the old key was the fair EV plus a part that only the real hands
explain, and both halves carried that same part.

**The late study's yardstick was a play-out from the real hands.** The third look
(`2026-12-15-review-late.md`) scored late reviews against the exact target: the real hands
played out with the wall reshuffled 16 times. Its mean over many hands is the fair EV, but for
one hand it is the result of the tiles that were really there. The owner ruled that out as a
benchmark.

**No sampler without the real start had passed.** Task 52 built one (`seq.rs`) and judged it by
the weight its layouts gave the real layout. None passed in four tries, up to 3.2 hours a
position. That gate itself read the real deal, so it does not show that no fair sampler can be
built; it shows that this one could not reach the weight of the real layout.

## 2. The new key: every other seat's tiles drawn from the public facts

The weight of a layout is a product of factors, one for each choice a seat was seen to make.
Each factor reads only that seat's own tiles at that moment. So the weight splits by seat. What
one seat held and drew can be judged from its own play, without knowing the other two hands.
The seats are tied only by the count of each tile.

For one seat the sampler (`crates/evcheck/src/hands.rs`) works backward from now.

1. It draws a **final hand**: the seat's concealed tiles at the decision.
2. It fills in the seat's hidden draws backward in time. The tile a draw brought is one of the
   tiles held just after it. Tiles the seat gave up later go back into its hand on the way.
3. It prices every choice on the way with the network: each discard, each call, each pass.
   These are the same factors the trusted replay (`Record::replay`) finds for a whole wall.

One fair hand a try costs too many tries late in a hand. So the sampler carries a
**population** of 128 hands through the seat's story at once, newest choice first. After each
choice the hands are counted by that choice's factor and drawn again by their counts. Then each
hand is moved by small steps that leave the target unchanged: one tile exchanged, the tile of
one draw changed, two kinds changing places. A table of likely hands seeds the population; its
pull is taken off again step by step, so at the end only the seat's own weight is left. Each
seat gets two such runs. A run also states the whole weight it found, and the runs are put
together by that.

**Three seats together.** Hands drawn seat by seat ignore that the seats share the tiles. The
join takes one hand of each seat and counts the triple by how often the three lie together in
the unseen tiles. Every triple of the three populations is summed, so the draw of triples is
exact for the hands given. A triple is then written into a whole wall, the rest of the wall in
random order, and every legal move is played to the end on it by the network.

**Nothing reads the real hidden tiles.** Before any sampling the tool replaces the hidden part
of the real wall with a layout made from public facts (`Record::free_layout`). The only real
tiles used are the player's own and the ones the record marks as seen. A test builds a second
record with the same public story and other hidden tiles; the sampler's output is the same,
bit for bit (`nothing_reads_the_hidden_tiles`).

**The two halves** use separate populations and separate wall orders. They share the public
facts and nothing else.

**The drawn-tile mark is not read.** The engine's record says of every discard whether it was
the tile just drawn. The old key took that mark as a public fact, and so did the first version
of this one. The owner had ruled otherwise on 2026-11-20 (`docs/inbox.md`):

> "but you're not supposed to be able to tell if a discard was just drawn or came out of the
> hand. It shouldn't be relevant."
>
> "at a real table you can also deliberate put the drawn tile in your hand, mix it up and hit
> out the same tile and no one would be able to tell if it's just drawn, so it's completely
> irrelevant, especially in this mobile app setting"

So the key now drops the mark from the record (`Record::without_marks`, the default of
`evkey run`; `marks=1` brings the old behaviour back). A hidden hand may then have thrown any
tile it held at that moment, the drawn one or another.

One thing follows from the network. The benchmark's playing network does read the mark: its
input blocks `passed` and `history` carry it for every discard (read from the network files,
`value-distilled.mjnn` and `value-real-ft.mjnn`). When a layout changes which tile a seat drew,
it changes the marks the other seats saw, and with them their factors. The weight no longer
splits by seat. The sampler therefore works in two steps (`hands::reweigh`):

1. The seats' populations are drawn as before, priced on one fixed set of marks. They only
   **propose** hands. Four times as many triples are joined as layouts are wanted.
2. Every proposed triple is written into a whole wall and weighed in full by the trusted
   replay (`Record::log_weight`), with the marks that this wall itself gives. The layouts are
   then drawn from the proposals by the ratio of the full weight to the proposal's price. Each
   kept layout is played on the very wall that was weighed.

The ratio is nearly flat, because this network leans little on the mark. Over 22 positions of
6 to 30 discards the spread of the log ratio had a median of 0.04 and a largest value of 0.31;
at a position of 57 discards it was 0.22 and 0.19 in the two halves, and 122 of 128 proposals
counted in full. So the second step costs little precision. Its price is one full replay a
proposal, about a third more network calls a position.

Three tests cover it (`crates/evcheck/tests/hands.rs`). A test network that reads the mark
strongly is weighed by the replay and not by the lines. The real marks change nothing in the
sampler's output. And the layouts follow the same target as the old whole-wall walk run on the
mark-free record, within 4 standard errors on four statistics.

This matters outside the key too. The playing network's own inputs break the ruling, and so do
the review's value network and any reader built on its trunk. That is listed for the owner in
section 10; nothing in this study changes those networks.

**Where the plausible hands are few.** A seat's concealed hand has 1, 4, 7, 10 or 13 tiles (13
less 3 for each meld). With one tile there are at most 34 possible hands. The key lists every
one of them and counts each by its whole weight: `Seat::exact` sums every story of a hand, and
`Seat::listed` hands the list to the join in place of a population (option `list_max=1`, the
default). Such a seat is not sampled at all. The play does narrow it to a few hands: in a
population of 128 a one-tile seat shows 2 different hands at the median, 7 at most.

**When the list costs too much.** Without the drawn-tile mark every hidden draw of a seat may
have been any tile the seat then held, so the stories behind one final tile multiply. The sum
of `Seat::exact` visits one state for each index of the seat's play and hand it could have
held there, and each state costs a network call or more. `Seat::exact_size` counts those
states without the network (an upper bound: nothing prunes). The one-tile seats of the late
positions queued for the key:

| position | states without the mark | with the mark |
|---:|---:|---:|
| 129 | 146,000 | 17,700 |
| 330 | 4.3 million | 5,700 |
| 45 | 6.6 million | 233,000 |
| 434 | 6.9 million | 173,000 |
| 545 | 13.6 million | 262,000 |
| 103 | 20.7 million | 87,000 |

About 0.7 network calls a state (with the mark the runs made 190,600 calls for 545's 262,000
states and 110,500 for 434's 173,000), at about 2.5 ms a call on one thread, puts 545 at about
6.5 hours a half and 103 at about 10. The first late part of the key had run 7 to 8 hours on
545, 45 and 434 without ending. So the key now counts first and lists a seat only up to
`list_cap` states (1,000,000 by default; an option of `run` and of `exact`); past it the seat
is sampled like the others. Of the six, 129 is under the cap; with the mark all six are. In
the key as made, 129 is listed and 103 and 330 are sampled. The first late part, made before
the cap, lists 545, 45 and 434 in full; it had run 11 hours on them without ending, so the
next late part makes the three again with the seat sampled, and each exact file replaces the
sampled one when it ends. A position's file says which (a sampled seat's `listed` reads
`failed` and `over`, with the count reached), and every score names the positions sampled
past the cap.

The sampler against the exact list where both exist: section 3, check 3, with the mark (17
seats, as close as fair draws). Without the mark (`evkey cmd=exact marks=0`, `key/exact-m0`,
16 runs of 128 a seat), 10 of the 18 one-tile seats among the bench's 712 positions from the
24th discard pass the cap and 8 are listed (18,000 to 539,000 states). On those 8 the sampler's hands sit near the exact
chances, a little further than fair draws: one run's distance (half the sum of the absolute
differences) is 0.082 against 0.073 for fair draws of the same size, and 16 runs pooled 0.024
against 0.018; one seat of the 8 is past the fair 95% line. Judged by the spread between runs,
6 of the 44 hands with an exact chance of 2% or more (13.6%) lie more than two spreads from it,
against 5.6% expected with 16 runs; the worst is one hand drawn 1.4% of the time against 2.3%
exact. Past the cap, 545, 45
and 434 are made with the seat sampled (`key/m0-cap`) and set against their exact lists: if a
version's late share moves by more than about 0.01, the figures for 103 and 330 are
provisional.
TODO(m0-cap against the exact lists)

From four tiles on the hands cannot be listed. One seat has tens of thousands of possible
hands, each with many orders of arrival, and the three seats multiply. They are not few after
the play either. From the 48th discard a population of 128 holds this many different hands
(26 positions, both halves, two runs a seat):

| concealed tiles | runs | different hands among 128, median | one run in ten has fewer than |
|---|---:|---:|---:|
| 1 | 12 | 2 | 1 |
| 4 | 52 | 52 | 15 |
| 7 | 84 | 74 | 16 |
| 10 | 88 | 119 | 50 |
| 13 | 76 | 127 | 85 |

So in mahjong "a few plausible combinations" holds for a seat with one hidden tile, about one
position in fifty past the 24th discard. Everywhere else the hands are sampled, and the three
seats together are sampled from all triples of the three populations (a median of 720,000
triples that count, a half). Dou Dizhu and Big 2 hide two or three hands and no wall, which is
why their late layouts can be listed (section 7).

The settings of the key: population 128, two runs a seat, two halves of 128 layouts each, the
network at temperature 1 for the weights and for the play-outs, as in the old key. Positions
where a win is legal or only one move is legal are not made; the scorer leaves them out.

## 3. Checks that the new key is right

Each check below names what it can catch. The first seven were run on the key that still read
the drawn-tile mark; the sampler is the same, and the mark-free step has its own check (8).

1. **Every factor equals the trusted replay.** `evkey cmd=diff` compares each factor of the
   joined layouts with `Record::replay`. Nine positions of 46 to 73 discards: 576 layouts,
   31,790 factors, none differs. The check found a real fault on the way (a discard marked
   wrongly in one code path, 7 to 38 factors a position off); that was fixed before any key
   file was made.
2. **Nothing reads the hidden tiles.** The test in section 2: other hidden tiles under the same
   public story give the same output, bit for bit.
3. **The sampler against the exact list.** Seventeen seats with one concealed tile, 16 runs
   each, against every hand's exact chance. One run is 0.055 away (total variation) where a
   fair sample of that size is 0.053 away; 16 runs pooled 0.013 against 0.013. The summed
   chi-square is 104 on 94 degrees of freedom.
4. **The weights against the real hands, no sampler involved.** If the weights are right, the
   real hand of a seat is one fair draw from its exact list. For the same 17 seats the real
   hand's mean log share is -1.050 where a fair list gives -1.060 (z +0.07). The real hand is
   the list's most likely hand in 0.588 of the seats against 0.557 expected. This test reads
   the real hands on purpose and is no part of the key.
5. **The real hands among the layouts.** `evkey cmd=rank`, 51 late positions outside every key,
   153 seats. Fair layouts put the real hand at a mean place of 0.5 on any measure. Found:
   likelihood 0.520, most tiles of one suit 0.538, pairs 0.502, honours 0.483. One measure
   misses: how much a hand shares with the layouts' mean hand, 0.411 (z -3.3). The hands of one
   run are more alike than fair draws, because they descend from few ancestors. Each half has
   its own runs, so this is noise the two halves do not share. The real hand is also a little
   more likely than the layouts' mean, by 0.33 units of log weight with two runs a seat and
   0.50 with one. A lean of one whole unit would move the key's second moment by -1.4 %
   [-11 %, +10 %] (`tilt.py`), so this lean is small beside the key's noise.
6. **One run a seat against two.** 19 late positions made both ways: the products of the two
   keys' gaps agree (0.963 [0.757, 1.172] and 1.024 [0.806, 1.261] of each key's own). Late
   positions keep two runs; before the 48th discard one run is used.
7. **The danger it states comes true.** The sampled hands say how often each discard is won at
   once by another seat. On the 47 late discard decisions that have hands (349 discards, 16
   real wins on the discard):

   | | stated | real | skill |
   |---|---:|---:|---:|
   | key's hands, win on the discard | 0.040 | 0.046 | +0.42 [+0.23, +0.59] |
   | the app's own guess of the hands | 0.015 | 0.046 | +0.05 [-0.04, +0.18] |
   | key's hands, a seat is waiting | 0.206 | 0.199 | +0.61 [+0.47, +0.73] |
   | the app's own guess | 0.104 | 0.199 | +0.10 [-0.06, +0.26] |

   Skill is 1 less the squared error over that of stating the plain rate. Where the key states
   a chance of 0.3 or more (13 discards, mean 0.58) the real hand won on 8 of them (0.62). The
   app's own guess rates 8 of the 16 real wins under 0.02. The real hands are a fair draw given
   the public facts, so this is a direct test of the part that decides the late EV.
8. **The mark-free step.** The first five full-size files (26 to 63 discards) kept 466 to 505
   effective proposals of 512 in a half; the log ratio spread by 0.10 to 0.31. The three tests
   of section 2 cover the code.
9. **Against play-outs from the real hands.** For a fair key the product of its two halves
   equals its product with the real-hands play-outs. Pooled over the late stage (85 positions)
   the ratio is 0.995 [0.76, 1.42] (section 4).

Two limits were found. With fewer than about 18 tiles left in the wall the three seats' hands
must use up the unseen tiles together, and hands drawn one seat at a time may not fit: one
bench position (79 discards, 5 tiles left) fails. Eight of the 213 late positions are that
late; on the old key they carry 0.002 of the late sum. And a population of 128 can settle on a
few hands for a seat that plays a rare hand; two runs then differ, which the two halves show as
noise (the heaviest late position in section 5 is such a case).

## 4. Is it a better truth than the old key?

Yes, on three counts. All figures are from the 48th discard on, 85 positions with both keys,
the heavy list and the sample of the rest pooled by their true numbers.

**The old key held part of what only the real hands tell.** The yardstick is the exact target
T: play-outs from the real hands. Its mean over hands is the fair EV, and on top of that it
carries the part that only the real hands explain. A fair key can share with T only the fair
part.

| late stage, pooled | old key | new key | old less new |
|---|---:|---:|---:|
| product with T, as a share of T's own second moment | 0.77 [0.52, 1.02] | 0.53 [0.37, 0.77] | +0.24 [+0.03, +0.38] |
| the key's own second moment, same share | 0.85 [0.54, 1.15] | 0.53 [0.35, 0.92] | +0.32 [-0.06, +0.57] |
| two halves' product over the product with T (fair: 1) | 1.10 [0.97, 1.27] | 0.995 [0.76, 1.42] | |
| the two halves agree (1 = no noise) | 0.90 | 0.86 | |

The public play explains about half of what the real hands decide late (0.53). The old key
shared a quarter more with the real-hands result than a fair key can. That is the wrong part
the owner named, measured.

**Started without the real wall, the old method does not find plausible hands.** `evkey
cmd=walk` is the old walk with each half started from a layout made from public facts. On 24
late positions its layouts weigh e^-49 on average after the old key's full run. The new key's
layouts weigh e^-11, the real layouts e^-4 to e^-12. The stored old key's layouts weighed e^-5
to e^-13 only because the real wall was given. The fair-start walk's EVs agree with the new
key's within noise (squared distance 0.04 [-0.15, 0.38] of its second moment), so the two
methods that read no real tile state the same answer, and the new one reaches likely hands.

**Its halves are separate.** Both halves of the old key started at the same real wall. At the
heaviest late position the old key's halves disagree outright: the push that the network makes
is won by another seat in 259 of 512 layouts of one half and in none of the other. The new
key's halves state 44 % and 62 % there.

How far apart are the two keys? The squared distance between them is 0.23 [0.10, 0.32] of the
old key's second moment. The new key's second moment is 0.62 of the old one's at these
positions.

## 5. The review versions scored again

TODO(results)

## 6. Against the goal of 0.90

The goal is 0.90 on every move, within the phone's time for one hand. After the first figures
the owner set the order (16 December): the 0.03 left between the late reading and 0.90 matters
far less than the 0.35 between it and today's review. So this section is about the late
decisions, from the 48th discard, where today's review loses most. The figures are on the new
key's late heavy list (40 positions) unless said otherwise; the rest of the late stage is still
being made (section 5). Two positions carry most of what separates the designs: 53, and 545,
which the key draws past the listing cap (section 2).

**The reading reaches 0.90 when its layouts are drawn as the key draws them.** One half's
layouts, read the way the late reading reads (every move played out by the network, four
rounds), score 0.90, 0.87 and 0.90 against the other half with 32, 64 and 128 layouts; pulled
to today's review by their own noise, 0.92, 0.93 and 0.95. The reading never sees the half it
is scored on. In the middle stage the same reading scores 0.94 and 0.93 (today's review 0.87).
So the reading is not what stands between today's review and 0.90: the layouts are. The key
draws them in 1,000 to 6,800 PC seconds a late position (section 8), about a thousand times
what a phone can spend.

**What a phone can spend.** A hand leaves about 618 phone thread-seconds spare and has about 7
late decisions (section 8): 88 a decision if all are read, 206 if three are.

**Layouts from the samplers** (section 8; one run each, two runs of 32 or 64 layouts):

| layouts drawn by | network round, 2x32 / 2x64 | pulled to today's review by the runs' gap | phone thread-s a read |
|---|---:|---:|---:|
| the key's other half (one run, 32 / 64) | 0.90 / 0.87 | 0.92 / 0.93 | (the key's cost) |
| 32 lines, the key's network (`n32b`) | 0.73 / 0.73 | 0.79 / 0.80 | 312 |
| 32 lines, the small network (`sn32`) | 0.72 / 0.73 | 0.76 / 0.78 | 100 to 130 |
| 16 lines, the key's network (`liteb`) | 0.59 / 0.56 | 0.73 / 0.74 | 181 |
| today's review | 0.64 | | 6 |

TODO(results: the seed replicates of `liteb` and `n32b`)

**Layouts from a hand-drawing network.** `experiments/hand_model.py` learns to draw the three
other hands from the public facts. It learns from 100,000 hands of the network's own play at
temperature 1, where the hidden hands are exactly what a fair key draws: the network plays every
seat, as in the benchmark. So it learns the key's target without any weighing. It reads no
drawn-tile mark. Model d first draws whether each seat is ready, then the hands, tile kind by
tile kind; it learned from a quarter of the hands. Its draws take about 1 PC thread-second a
position for 256 layouts. The reading of 2x32 of them takes 7.2 PC seconds (14 phone
thread-seconds; 9 in 10 under 22, from the reading's own times), plus 1 to 4 for the draws;
2x64 about 30. All seven late decisions of a hand fit.

| late, 55 positions (heavy 40, 15 of the rest) | 2x32 | 2x64 | 2x128 |
|---|---:|---:|---:|
| network round on model d's layouts | 0.665 | 0.708 | 0.700 |
| the same, pulled to today's review by the runs' gap | 0.660 | 0.676 | 0.679 |
| today's review | 0.637 | | |

Paired against today's review, network round 2x64 gains +0.071 [+0.009, +0.139]; 2x32 +0.028
[-0.046, +0.103]. On the heavy list alone: 0.69, 0.71, 0.70. More layouts stop helping at 64:
what is left is how the network draws, not how many draws. At position 53 the key puts one
seat ready on tile 15 at 0.41 and 0.55 (its two halves) and on tile 32 at 0.78 and 0.52. Model d
says 0.11 and 0.13, 0.21 and 0.23; 16 lines say 0.99 and 0.00, 0.00 and 0.00. Model d sees part
of the danger, every time; the samplers see all of it or none.

**Weighing the network's draws by the play does not work.** The key weighs each layout by how
well it explains the seats' play. Weighing model d's draws the same way would keep its best
ones. But a layout's weight depends on when each seat drew each of its tiles (its back-story),
which nobody sees. `evkey cmd=weigh` tried it on positions 45, 53 and 545: 16 draws, 8
back-stories each, filled in at random as the key's samplers would. Back-stories of one layout
differ by 33 to 51 nats (the spread's median at the three positions), and the best of them
beats the second by 19 to 26. So the weights' effective number is 1.0 of 16. A fair weight sums
over the back-stories, which is what the key's samplers do, a step at a time, at their cost.

**Samplers started from the network's draws.** `evkey run guide_draws=` makes each seat's
sampler start from model d's draws instead of the tables (section 2), and lets the network's
weighing finish the job. Without the option the key's files are the same bit for bit. On four
late positions with `liteb`'s settings (one half of 16 layouts) the different hands joined rose
at 45 from 1 to 1,463 and at 51 from 1 to 1,025, where the tables let the join settle on one;
the samplers took the same or less time. TODO(results: `phone-m0-ldg` and `phone-m0-n8bdg`)

TODO(results: model e, model c, where 0.90 stands)

## 7. The same question for the other games

The owner asked whether each game's key was tested against its previous best version. This is
what each repo's own notes and code say (read on 15 December; "sourced" where a file says it).

**Dou Dizhu.** The key has three tiers by the number of ways the hidden cards can be split.
Up to 10,000 splits every split is listed (exact). From 10,001 to 100,000 the engine lists them
(exact). Above 100,000 splits, the largest class with 812 positions, the key is a walk that
starts at the real deal (sourced: `crates/eval/src/rangeev.rs`, "A Metropolis walk that starts
at the real deal"). Tests on record: the walk against the exact list scores 0.989 up to 2,000
splits and 0.858 from 2,001 to 10,000, where "the walk gets stuck"; from 10,001 to 100,000 the
walk's own mean scores 0.57 [0.22, 0.82] against the 355 exact answers. Walks from a random
start against walks from the real deal: a lean to the real deal of +0.30 [0.09, 0.47] at 2,001
to 10,000 splits, and +0.004 [-0.012, 0.021] above 10,000. So the exact tiers replaced the walk
where it was shown to be wrong, and above 100,000 splits one test found no lean. No test there
compares the walk with an exact answer, because none exists. Review versions: the 13 December
gain was not paired; the 14 December version was paired against the one before
(+0.129 [+0.065, +0.199]). Its settings were chosen on the positions it was scored on. No test
in play.

**Big 2.** The key lists every layout when there are at most 200,000 (327 of 1,008 positions).
Otherwise it is a walk from the real deal with no steps before the first layout: the first
layout is the real deal itself (sourced: `crates/evcheck/src/lib.rs`, 681 of 1,008 positions).
Tests on record: on the 327 listed positions the walk agrees with the list (RMS 0.25 against
0.26 expected). A random start was tried once, on 120 walked positions: the lean to the real
deal was +0.002 [-0.009, 0.010]. No test asks whether a newer key is a better truth than an
older one. The review versions (Tasks 76, 78, 79) were scored with separate ranges, never
paired against the previous best. No test in play.

**13 cards.** There is no play before the decision, so the 39 hidden cards are equally likely
in every arrangement and the key never reads the real ones. It samples 20,000 tables a hand.
There is no exact answer to compare with; the checks are that the two halves agree and that
300 hands run again on a new seed give the same best split in 91.2 % of hands. Versions: some
were paired against the previous best (hk-v2 against hk-v1; Task 7.2 with 95 % ranges), others
were not (hk-v3, Task 7.14). Play matches exist (100,000 duplicate deals for hk-v2).

**In one line.** Mahjong was the only key that leaned on the real hidden tiles where it
mattered and had no test of it. Dou Dizhu and Big 2 still start their walks at the real deal in
their largest classes, each with one test that found no lean there. Only Dou Dizhu's last
version and parts of 13 cards were paired against the previous best.

## 8. Cost, how to run it, files

**Commands**, from the repository's root. The guide's tables first, then
the key, then the scorer:

```text
python experiments/hand_model.py tables --out runs/evgap/hand-real --tag c
    --positions runs/evcheck/positions.jsonl --to runs/evgap/key/tables-c-bench.jsonl --ids 0:860
cargo build --release -p mahjong-evcheck --bin evkey
target/release/evkey cmd=run net=runs/evcheck/pkg/value-distilled.mjnn
    positions=runs/evcheck/positions.jsonl tables=runs/evgap/key/tables-c-bench.jsonl
    out=runs/evgap/key/m0-bench to=860 threads=8
python experiments/evkey_score.py key=runs/evgap/key/m0-bench
    parts=experiments/evkey_parts_bench.json
    rows=today:runs/evgap/t55-review.jsonl,head:runs/evgap/t57-review.jsonl base=today
```

`evkey` skips positions already written, so the same command resumes. `positions=` may name a
file with fewer rows (the heavy lists were made that way). `marks=1` makes the first version of
the key, which read the drawn-tile mark. The other commands of `evkey` (`diff`, `rank`,
`exact`, `pop`, `probe`, `walk`, `carry`) are the checks and experiments of sections 3, 4 and
6; its head comment lists their options.

**The scorer** (`experiments/evkey_score.py`) reads key files and rows files and nothing else.
It pools each stage's heavy list and the sample of the others by their true numbers
(`experiments/evkey_parts_bench.json`, `evkey_parts_fresh.json`), prints each version's share
with its range by stage and over every move, and with `base=` each version's share less the
base version's on the same redraws. The old key appears nowhere in it; it only decided on which
positions the new key was made first.

**What it costs.** On the PC, one thread a position, the key's late positions took 1,000 to
6,800 s each to draw the hands and 20 to 210 s to play every move out (the 39 positions of the
first night: 118,188 s drawing, 13,953 s playing). Drawing is nine tenths of the cost.

**Batched network passes.** The network's pass now takes several inputs at once
(`SuitCnn::forward_batch`, `Model::log_probs_batch`): each weight is read once a batch instead
of once an input. The outputs are the same bits as one input at a time, and tests pin that at
each level below (`crates/search/tests/cnn_io.rs`, `crates/evcheck/tests/hands.rs`, the test in
`evgrid`).

| where | what goes through together | gain on the PC, one thread |
|---|---|---|
| the network alone, 8 / 32 inputs | | x2.6 / x2.8 natively; x1.8 / x1.9 in WebAssembly with SIMD |
| a seat's sampler (`Seat::look`, `look=8`) | each line's next 8 factors it lacks | x1.68 (position 521: 57.0 s to 34.0 s) |
| the whole-wall weighing (`Record::log_weights`) | every candidate wall; a factor that walls share is asked once | 6,135 single calls a half to about 170 |
| the readings (`evgrid batch=1`) | every layout's play-out, move by move | x2.2 (fast bots x1.8, network round x2.3) |

Of `look` 1, 4, 8, 16 and 32, 8 was the fastest: a larger look prices factors that the line
then does not need (7 % more calls at 8, 33 % at 32).

**Time on the PC and on a phone** (estimate: nothing here ran on a phone). Today's review was
timed both ways on the same 60 positions: in WebAssembly on the PC (Task 57's timing) it takes
1.1 times its native time per move it scores (`runs/evgap/t57-review.jsonl`), and the lab counts
a phone as 3 times WebAssembly on the PC. So a phone takes about 3.3 times the native PC time of
the same work. Batching gains less in WebAssembly than natively: about x1.4 for the samplers and
x1.7 for the readings (from the per-call gains above). The 16-line design's own runs give its
native time on 83 late positions (two runs of hands drawn without the mark, weighed again on
whole walls, 32 layouts a run read with today's reading):

| one read late decision | mean | median | 9 in 10 under |
|---|---:|---:|---:|
| PC, one thread, before the batching | 104 s | 95 s | 144 s |
| PC, one thread, batched | 46 s | 41 s | 70 s |
| phone, one thread | 181 s | 161 s | 276 s |
| phone, one thread, the small network below in the samplers (projection) | 96 s | 86 s | 141 s |

Today's review takes 1.9 s a late decision on one PC thread, and 24 s for a hand's 23 decisions
on six phone threads. A hand lasts 127 s or more and has about 7 decisions from the 48th discard.
On six phone threads, with today's review: the key's network in the samplers takes 115 s a hand
for 3 read late decisions (it fits, barely, on average) and 236 s for all 7 (it does not); the
small network (projection) 72 s and 136 s. The late decisions come in the hand's last third, so
their reads end after the hand unless they start as each decision is made. An earlier estimate
from counted network calls (6.7 ms a call on a phone, Task 58's timing; about 11,850 calls a read
decision) gave 79 phone seconds a decision, half of the above: it left out the samplers' work
outside the network, a third of their PC time. The other way round, the samplers' network calls
may run at the bare network's WebAssembly ratio (1.7 times native, measured above) rather than
the review's 1.1: then a read costs about 240 phone thread-seconds and 3 reads take 144 s, over
the shortest hand. Reading only the top 40 % of late decisions by today's own gaps keeps most of
the gain (section 6).

**A small network for the samplers** (`experiments/sampler_student.py`, `evkey run seat_net=`).
The samplers only propose hands; the whole wall is then weighed again by the key's network
(`hands::reweigh_by`), so a cheaper network in the samplers changes the cost and how many
proposals are wasted, not what the key aims at. The small network learns the key network's move
chances (KL divergence over the legal moves) on 16,000 hands of the network's own play. It reads
no drawn-tile mark: those inputs are zeroed in training and their first-layer weights at export,
and a check changes every mark and finds the same output bits. Its cost:

| network | WebAssembly with SIMD, calls a second at 8 a batch | against the key's network |
|---|---:|---:|
| the key's network, 128 channels x 6 blocks | 473 | x1 |
| 96 channels x 4 blocks | 1,101 | x2.3 |
| 64 x 3 | 2,306 | x4.9 |
| 48 x 2 | 4,659 | x9.8 |

The 64 x 3 network, trained in 8 minutes on the graphics card on the key network's move
chances in 1.19 million decisions of 16,000 hands of its own play, has 692,657 weights
(2.8 MB). On 62,355 held-out decisions its move chances differ from the key network's by a KL
divergence of 0.063 (9 decisions in 10 below 0.148), and it picks the same first move 93.3 % of
the time. Changing every drawn-tile mark leaves its output bits the same, and the engine's copy
matches the training copy within 1.5e-5. It fits its training decisions closer (0.031) than the
held-out ones, so more data would help.

As a proposer it fails. The key's network, weighing each whole wall again, keeps few of the
small network's walls: their effective number is a median of 10 to 17 of 128 (one half in ten
under 3), against 123 when the key's network proposes with the same settings. Each of about 45
discards of the three seats adds its divergence, 0.06 on average, so about 2.7 nats separate
the proposals from the target and about 7% of them survive, as seen. On the stand-in key
(the one with the mark), 16 lines with it score 0.50 late (two runs of 32 layouts, pulled to
today's review by the runs' gap) and 64 lines 0.45, against 0.69 for 16 lines with the key's
network (`liteb`). To keep half of the proposals, the divergence a discard would have to fall
to about 0.015, four times lower than now. The small network as the samplers' only weight
(`reweigh=0`, as `liteb` does with the key's network; it then reads no drawn-tile mark at all)
does no better. With 16, 32 and 64 lines it scores 0.45-0.48, 0.65-0.67 and 0.57-0.59 late on
the stand-in key (two runs, pulled to today's review by the runs' gap). It is cheaper, though.
In one job on five late positions, 32 lines with it took 0.45 of `liteb`'s sampler time, both
with batched network calls (batching gains `liteb` x1.69 there). With the runs' own times, 16,
32 and 64 lines cost about 0.3, 0.45 and 0.8 of `liteb`'s sampler: about 70, 100 and 150 phone
thread-seconds a read against 181. If the small network gains less on the phone than on the PC
(x4.9 against x8.8 a call), add up to a quarter. So within the phone's time 32 lines read 5 or
6 of a hand's 7 late decisions, where `liteb` reads 3. They still score lower: 0.62 on the top
75 % and 0.65 on all, against 0.68 for `liteb` on the top 40 % by today's gaps. (The runs' own
seconds vary with the queue's load: the same five positions took 1.4 times longer in `liteb`'s
run than in that job. So the phone times are a guide; the ranking holds.) The small network is out, as proposer and as the samplers' own weight.

**Files** (in the main checkout's `runs/evgap/key`, not in git): `m0-bench` and `m0-fresh` hold
the key without the mark; `bench` holds the first version with the mark (late positions only);
`heavy-<stage>-ids.json` are the heavy lists. `code-11` is the frozen program that made the
first files; `code-15` adds the batched network passes (the same files bit for bit on four late
positions, both with and without the mark), and `code-16` the listing cap (the same files
wherever no seat passes it). Without the mark, `code-11` made the heaviest late positions and
the heavy middle ones; `code-16` makes every other part (checked against `code-11` on an early
and a middle position: the same hands, weights and values, only the work counts differ). A key
file has the old key's shape, so the earlier scorer reads it too. New in a half:
`hands` (the three other hands of every layout), `seats` (what each seat's sampling cost and
found) and `reweigh` (the mark-free step: proposals, effective number, spread).

## 9. For the workers

TODO(results)

## 10. Limits

- **The playing network reads the drawn-tile mark.** The owner ruled on 2026-11-20 that no bot
  input may tell a drawn tile from a hand tile. The benchmark's playing network
  (`value-distilled.mjnn`), the review's value network (`value-real-ft.mjnn`) and the move
  reader built on that trunk all take the mark through the input blocks `passed` and `history`.
  The key no longer reads it, and the network leans on it little (section 2), but the networks
  themselves break the ruling. A network without those marks needs a new training run; that is
  the owner's call and no part of this study. The rules text (`docs/rules/hk.md` §4.5) still
  says every player sees the mark.
- **The key is the network's own play.** A layout's weight is the chance that the network, at
  temperature 1, plays as the seats were seen to play, and the play-outs are that network's.
  So the key is the fair EV for a table of such players, as the old key was meant to be.
- **A few positions carry the sums.** On the old key the ten heaviest late positions held 78 %
  of the stage's second moment. Ranges are therefore wide, and a version's late share can hang
  on two or three decisions (section 5 names them).
- **The key is made on part of the benchmark**: every heavy position and a sample of the others,
  pooled by their true numbers. The heavy lists were chosen by the old key's sums and the
  versions' errors on it; the old key decides only where the new key is made first.
- **The last tiles of the wall.** With under about 18 tiles left the three hands are not always
  joined (section 3). Those positions carry almost none of the sums.
- **Rare hands.** For a seat that plays a rare hand a population of 128 can settle on a few
  hands, and two runs then differ. The halves show this as noise; more runs a seat reduce it.
- **Noise of the key itself.** One half of 128 layouts scores about 0.7 against the other half
  late. The scorer removes this noise from a version's share, but not from its range.
