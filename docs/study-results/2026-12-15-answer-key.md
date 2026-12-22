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

- **23 December: late, on a quieter key, the phone's figures still fail the pass mark's 70 %
  within 5** (section 17). The late positions were keyed again with two more seeds: four to
  six halves a position instead of two. On the 80 late positions never used for tuning, in the
  benchmark's own mix, the phone's figure misses the key's by a typical 9.3 points (6.0 to
  12.9). 62 % of its figures are within 5 (56 to 68 %), and 63 to 65 % against a key with no
  noise. On two halves the share read 52 %: ten points of it were the key's own noise. One run
  of the key's own sampler reaches 63 % on the same count, and on the positions that are not
  hard the phone is as close as such a run (6.3 points against 7.5). One hard position (53)
  holds 47 % of the squared miss, and its four halves agree. Under the fallback adopted with
  the mark, the review shows no EV figures from the 48th discard. The owner ruled on 22
  December that an EV never shows a margin, so the stated range of section 15 is a measure
  and no display. A decider with the key's beliefs would gain at least about 1.2 points a
  late decision over the network's first choice; the phone's EV takes none of it.
- **22 December: the highest EV is not a better decider than the network's first choice**
  (section 16). The owner asked whether the EV could make the decisions itself. On the 204
  key positions (plan key) the move with the phone's highest EV is the key's best move in
  31 % of positions against 34 % for the network's first choice, and by the key it is worth
  0.05 points a decision less (90 % range -0.33 to +0.23). Play-outs to the end decide worse
  than the first choice (-0.50), and so do the review's figures as built for Tasks 55 and 57
  (-0.35 and -0.40). A margin (leave the first choice only when the EV leads it by one
  standard error) reads +0.18 (-0.02 to +0.37), and +0.24 on the held-out half: promising,
  not established. The key's two halves name the same best move in only 19 %, 34 % and 45 %
  of positions by stage, and these positions resolve about 0.3 points a decision; the matches
  of plan Task 39 put a search that decides between the network's best two or three moves
  under a tenth of a point a decision ahead. Nothing here supports naming a move above the
  network's first choice in the hint.
- **18 December: how close the phone's figures are to the key, move by move** (section 15).
  The owner asked that the review's EV figures resemble the key's in level, not only rank the
  moves alike. The reading a phone can afford was fixed on a tuning half of the positions and
  read once on the other half: hand guesses by model i, a small copy of the network playing
  every seat, and a planned-next-discard pass in `evgrid` before the 48th discard. On that
  held-out half, in the benchmark's own mix of positions, it misses the final key's figure by a
  typical 3.3 points before the 24th discard, 5.2 in the middle and 10.4 late; 79 %, 72 % and
  46 % of its figures are within 5 points. Early and middle pass the pass mark, late fails it.
  With every key position counted once the misses are 4.1, 7.0 and 11.7 and only the early
  stage passes: the key holds every hard position and one in seven of the others. The pass
  mark does not say which count it means. On the phone the pass levels Puzzle 1's 二筒 and 四筒
  (39.7 and 39.9; before, 39.7 and 23.4) and Puzzle 3's 白, 南 and 七索. Late, the limit is the
  hand guesses, and one position (53) holds a quarter to a half of the squared miss: these
  positions are too few for a firm late verdict. What is left is mostly a shift of all the
  moves of a position together: a move's gap to the best move is within 5 points of the key's
  in 86 %, 89 % and 69 % of moves (early, middle, late).
- **18 December, later: late, the pass mark's 70 % sits at the limit of this key, and a range
  stated around each figure holds** (section 15). Late the key's two halves disagree twice as
  much as their layouts suggest, because the layouts of one run are alike. An exact figure
  would be within 5 points of the key's middle in 79 to 85 % of late moves (held-out half, all
  204 positions), and a reading with no bias and the phone's own sampling error in 67 to 74 %.
  The phone has 46 to 54 %. Before the 48th discard the same count leaves room: 89 to 97 %
  against the phone's 72 to 79 %. A range stated around each figure, its numbers fitted on the
  tuning half, holds the key's figure in 93 %, 87 % and 89 % of held-out moves where it says 9
  in 10. It is about 7 points either way before the 48th discard and 14 after it.
- **18 December, evening: positions never used before agree with these** (section 15). 85
  benchmark positions that no closeness work had touched were keyed and read once, with the
  design and the range's numbers as fixed; what would count as agreement was written down
  first. Eight of nine comparisons with the old positions fall inside the new ones' ranges.
  The phone's figure misses the key's by a typical 4.5 points before the 24th discard and 4.9
  in the middle; 72 % and 68 % of its figures are within 5. Late, 58 % are within 5, and the
  typical miss cannot be measured: on these positions the key's two halves disagree by more
  than the phone misses. The stated range holds the key's figure in 84 %, 82 % and 92 % of
  moves where it says 9 in 10.
- **17 December: the key graded a move by the network's next discard too; the plan key puts
  that right** (section 13). In Puzzle 1 of the puzzle page (position 502) the key put 四筒 12.6
  points under 二筒, and 18.0 once five more sets of play-outs were added. With the seat's next
  discard put right the three good moves are level: 七萬 52.6, 二筒 50.6, 四筒 50.3 (二筒 less 四筒
  +0.4, standard error 1.8). In Puzzle 3, 白 led 南 by 35.5 and now leads it by 0.6 (2.4). The
  plan key is whole since 18 December. Carry-forward was 5.1 % of the key's gaps (90 % range
  2.3 to 8.6 %), and concentrated: a move's value changes by 5 points or more in 17 of the 204
  positions and by 20 or more in 6, and the best move changes in 19. On the plan key today's
  review scores 0.707 for every move, Task 59's late reading 0.787 and Task 60's 0.795 (means
  of three runs; 0.735, 0.806 and 0.820 on the key of 16 December). The order of the versions
  is unchanged. One late position (53) carries 0.06 of those scores: without it they are 0.769,
  0.849 and 0.853.
- **A score also carries play-out noise** (section 13). On the key of 16 December it is 0.04 for
  every move and 0.23 for the early stage alone (one standard deviation). The plan key pools
  the key's own play-outs with the new ones, and the first choice of the sampled early and mid
  positions got four more sets: its noise is 0.016 for every move and 0.042 to 0.046 early.
  The difference between two reviews carries far less (0.003 to 0.008), so their order stands.
- **The new key reads no hidden tile.** For each decision it draws whole layouts in proportion
  to how likely they make the other seats' play (section 2). Where a seat's possible hands are
  few it lists them all; it samples only past 1,000,000 (3 of 85 late positions). A walk
  started without the real wall gives the same answer (section 4).
- **It is a better truth than the old key** (section 4). The old key shared a quarter more with
  the real hands' result than a fair key can: the wrong part the owner named. Both its halves
  also started from the same real wall.
- **The review versions on the key of 16 December, all 204 positions** (sections 5 and 12;
  the plan key's scores stand in the second point above). Every move: today's review
  0.735, Task 57's result head 0.754, Task 58's second pass 0.772. The head gains before the
  24th discard (+0.119 [+0.070, +0.165]) and nothing clear after it. The second pass adds
  nothing clear (+0.019 [-0.002, +0.041] on the head), so it stays off. Task 59's late reading
  lifts every move to 0.806 (mean of three runs), and each run beats both the head and today's
  review. The heavy lists alone had suggested 0.85.
- **0.90 is out of reach within the phone's time** (section 12). The best a phone can afford
  scores about 0.82 every move (0.80 on the plan key): Task 59's reading started at the 24th
  discard, on 64 layouts in both stages, in less time than Task 59 (Task 60 builds it). More
  layouts barely help: the readings level off near 0.86 in the middle and 0.75 late.
- **What 0.90 would take** (sections 6 and 12): layouts as good as the key's. On the key's own
  layouts the same reading scores about 0.89 every move, and 0.91 with the late mix. Most of the
  gap is late: 0.87 to 0.92 there on the key's layouts, against 0.74 on the layouts a phone can
  draw (model i, the best of the samplers and hand-drawing networks tried). In the middle it is
  0.88 against 0.83 to 0.85. The key spends 1,000 to 6,800 PC seconds drawing the layouts for
  one late position, 40 to 250 times a phone's budget for a decision.
- **The other games** (section 7). Dou Dizhu and Big 2 still start their walks at the real deal
  in their largest classes; one test each found no lean there. Only Dou Dizhu's last version and
  parts of 13 cards were paired against the previous best.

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
provisional. At 434 the exact list ended (25 hands for the seat; the sampled file reached the
cap of 1,000,000 states first). With the sampled file in place of the exact one, every late
share in sections 5 and 6 moves by 0.003 or less, and the paired gains by 0.001 or less. At 45
the exact list ended too (16 December); with the sampled file in its place every late share on
the whole key (section 12) moves by 0.004 or less, and every move by 0.001 or less. The exact
list of 545 was lost: after 25 hours the queue ended its job during a game to free memory, and
the restart found the sampled file in place. A second listing of 545, at other settings, still
runs. So 103, 330 and 545 stay sampled past the cap, and this test marks no figure provisional.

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

On the new key, from the 48th discard: 85 positions, the 40 heavy and 45 of the other 130,
pooled by their true numbers. Four of the 45 have one seat drawn past the listing cap (section
2): 45, 103, 330 and 545.

| late, new key | share | less today's review (Task 55) | less Task 57 |
|---|---:|---:|---:|
| today's review (Task 55) | 0.616 [0.362, 0.833] | | |
| Task 57: the result head | 0.571 [0.294, 0.813] | -0.045 [-0.099, +0.012] | |
| Task 58: the second pass | 0.565 [0.286, 0.800] | -0.051 [-0.108, +0.006] | -0.006 [-0.040, +0.026] |

Neither later version helps late: both sit a little under today's review, inside their ranges.
On the old key both were judged over every move, and their gains came before the 48th discard
(Task 57: 0.78 to 0.91 before the 24th, 0.41 to 0.39 from the 48th). The result head learned
from the results of self-play hands, not from any key, so nothing in it leans on the old key's
error. On the new key's heavy lists its early and middle gains hold (below). Task 58's second
pass stays off.

**An early look before the 48th discard.** The key's heavy lists are done in every stage (30
positions before the 24th discard, 30 from the 24th to the 47th); the samples of the other
positions are still being made. On the heavy lists alone, each stage by its own sums:

| heavy lists only | before the 24th | 24th to 47th | from the 48th | every move |
|---|---:|---:|---:|---:|
| today's review (Task 55) | 0.773 | 0.865 | 0.635 | 0.757 |
| Task 57: the result head | 0.909 | 0.901 | 0.572 | 0.772 |
| less today's review | +0.135 [+0.083, +0.182] | +0.036 [+0.001, +0.066] | -0.062 [-0.121, -0.008] | +0.015 [-0.018, +0.047] |
| Task 58's second pass, less the head | +0.002 [-0.028, +0.033] | +0.012 [-0.013, +0.040] | -0.007 [-0.042, +0.027] | +0.003 [-0.015, +0.021] |
| the head, and Task 59's late reading (model i, 2x64) | 0.909 | 0.901 | 0.767 | **0.849** |
| less today's review | | | +0.132 [+0.036, +0.255] | +0.092 [+0.048, +0.144] |

So the result head keeps its gains before the 48th discard, and the second pass adds nothing
clear anywhere. With the head before the 48th discard and Task 59's late reading after it,
every move scores 0.85 on the heavy lists, within the phone's time. With the key's own layouts
read late instead (0.87 to 0.90 on the late heavy list, section 6), it would score 0.89 to
0.90. The whole key (section 12) puts these figures lower: the sampled positions score worse
than the heavy ones, and every move with Task 59 falls to about 0.81.

## 6. Against the goal of 0.90

The goal is 0.90 on every move, within the phone's time for one hand. After the first figures
the owner set the order (16 December): the 0.03 left between the late reading and 0.90 matters
far less than the 0.35 between it and today's review. So this section is about the late
decisions, from the 48th discard, where today's review loses most. The figures are on the new
key's whole late stage (85 positions, as in section 5) unless said otherwise. Two positions
carry most of what separates the designs: 53, and 545, which the key draws past the listing cap
(section 2).

**On layouts drawn as the key draws them, the reading scores 0.85 to 0.87.** One half of the
key's layouts feeds the reading, and the other half's truth scores it: the reading never sees
the half it is scored on. The reading plays each move four discards ahead with the network, then
reads the network's value. On all 85 late positions it scores 0.85, 0.85 and 0.87 with 32, 64
and 128 layouts; today's review scores 0.62. The gains are 0.24, 0.23 and 0.26, each interval
above zero. Mixed with a fast play-out to the end and pulled to today's review by its own noise,
it scores 0.87, 0.91 and 0.92. The heavy list (40 positions) gives 0.90, 0.87 and 0.90, and
0.92, 0.93 and 0.95 mixed and pulled. In the middle stage (30 heavy positions) the reading
scores 0.93, 0.94 and 0.93; today's review scores 0.87 there. So the reading is not what stands
between today's review and 0.90: the layouts are. (On the whole middle stage, with the sample of
the other positions, the reading on the key's own layouts scores 0.87 to 0.88: section 12.) The
key draws them in 1,000 to 6,800 PC seconds a late position (section 8): 40 to 250 times what a
phone can spend on one decision.

**What a phone can spend.** A hand leaves about 618 phone thread-seconds spare and has about 7
late decisions (section 8): 88 a decision if all are read, 206 if three are.

**Layouts from the samplers** (section 8). One run of a sampler is a draw of luck: at 545 and
53 one run finds the dangerous hand and the next does not. So each design ran 11 times on the
eight heaviest late positions, the other positions kept from its first run. Two runs of 32
layouts, the mix pulled to today's review by the runs' gap:

| layouts drawn by | first run | mean of 11 runs (spread) | phone thread-s a read |
|---|---:|---:|---:|
| 32 lines, the key's network (`n32b`) | 0.728 | 0.653 (0.050) | 312 |
| 16 lines, the key's network (`liteb`) | 0.691 | 0.627 (0.031) | 181 |
| 32 lines, a small student network (`sn32`) | 0.732 | 0.651 (0.087) | about 120 |
| today's review | 0.616 | | 6 |

The first runs of `n32b` and `liteb` were their luckiest; the runs of `sn32` spread from 0.49
to 0.81. On average the samplers gain 0.01 to 0.04 over today's review, at 20 to 50 times its
cost.

**Layouts from a hand-drawing network.** `experiments/hand_model.py` learns to draw the three
other hands from the public facts. It learns from 100,000 hands of the network's own play at
temperature 1, where the hidden hands are exactly what a fair key draws: the network plays every
seat, as in the benchmark. So it learns the key's target without any weighing. But models a
to g read the other seats' drawn-tile marks through the inputs `passed` and `history`
(section 8, found on 16 December): their figures show what better layouts are worth, not a
review the owner's ruling allows. The blind models (`--blind`) read none. Model d first draws whether each seat is ready, then the hands, tile kind by
tile kind; it learned from a quarter of the hands. Its draws take about 1 PC thread-second a
position for 256 layouts. The reading of 2x32 of them takes 7.2 PC seconds (14 phone
thread-seconds; 9 in 10 under 22, from the reading's own times), plus 1 to 4 for the draws;
2x64 about 30. All seven late decisions of a hand fit.

| late, 85 positions | 2x32 | 2x64 | 2x128 |
|---|---:|---:|---:|
| network round on model d's layouts | 0.673 | 0.704 | 0.694 |
| less today's review (0.616) | +0.057 [-0.010, +0.125] | +0.088 [+0.028, +0.155] | +0.078 [+0.028, +0.136] |

On the heavy list alone: 0.69, 0.71, 0.70. More layouts stop helping at 64:
what is left is how the network draws, not how many draws. At position 53 the key puts one
seat ready on tile 15 at 0.41 and 0.55 (its two halves) and on tile 32 at 0.78 and 0.52. Model d
says 0.11 and 0.13, 0.21 and 0.23; 16 lines say 0.99 and 0.00, 0.00 and 0.00. Model d sees part
of the danger, every time; the samplers see all of it or none.

**Model d everywhere, a sampler where the stakes look high.** Read every late decision with model
d, and the decisions where model d's own gaps between moves are largest (a public trigger: the
sum of its squared gaps) with a sampler instead. With the sampler on the top 20 % of decisions,
the mean of 11 runs is 0.713 with `liteb`, 0.724 with `n32b` and 0.714 with `sn32`, against
0.704 for model d alone; on the top 30 %, 0.686, 0.724 and 0.700, with a spread of 0.03 to
0.09. A sampler on top adds 0.01 to 0.02 at most. The hand-drawing network's layouts carry the gain.

**Where model d falls short.** Over 54 late positions and their 381 legal discards, take the
share of layouts in which some seat could win at once on the discard. Model d's draws miss
the key's share by 0.039 on average (correlation 0.66). Its own danger output, which says the
same thing without drawing, is no better (0.045, correlation 0.52). Where the key says 0.2 or
more (31 discards, 0.42 on average), both say about 0.15. Model d puts about as many seats
ready as the key (0.23 to 0.24 a seat against the key's 0.18 to 0.26). But where the key has a seat ready in half
its layouts or more (30 positions), model d has it ready in 0.59 of its layouts against the
key's 0.78, and spreads the seat's wait over more tiles. Tilting model d's draws toward ready
hands does not help: the miss grows from 0.041 to 0.052 as the tilt grows. So what model d
lacks is which tiles a ready seat waits on. The key gets that from how each seat played, discard
by discard; the hand-drawing network has to learn it from examples.

**Layouts the play rules out.** A seat that could have won on a tile thrown since its last
discard would have declared it: the network always takes a legal win (3 faan or more). So such
a layout is impossible, from the public facts alone. The key has none (19,456 layouts on 76
late positions). Of model d's draws 1.5 % are such layouts (22,016 on 86 positions), over 10 %
at three positions. Drawing those again is a cheap filter; it is not what separates model d
from the key.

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
the samplers took the same or less time. Yet over 11 runs `ldg` (`liteb`'s settings started
from model d's draws) averages 0.629 late (spread 0.031, 0.563 to 0.666), level with `liteb`'s
0.627: starting from the model's draws does not lift the sampler. In no run does it miss much
less than today's review at position 53 or 545 (at best 0.086 of the key's spread against
0.092, at 545), where some runs of the other samplers do. A design of 8 lines started the same
way is still running.

**More data fits better but does not read better.** Model e is model d's design trained on all
100,000 hands, where model d had a quarter. It fits the real hands better (held out, the 48th
to 59th discard: 32.8 nats after two of its three passes, model d at most 34.4). Yet its reading scores
0.672 with 2x64 layouts and 0.695 with 2x128 (+0.060 [-0.035, +0.155] and +0.083 [-0.019,
+0.183] over today's review), level with model d. Both read the drawn-tile mark.

**The blind model reads as well.** Model eb is model e's design and hands with the drawn-tile
mark zeroed (`--blind`). It fits the real hands 0.30 nats worse late (28.83 against 28.53, held
out), yet reads at least as well:

| late, 85 positions | 2x32 | 2x64 | 2x128 |
|---|---:|---:|---:|
| network round on model eb's layouts | 0.645 | 0.707 | 0.710 |
| less today's review (0.616) | +0.033 [-0.085, +0.166] | +0.095 [+0.006, +0.197] | +0.098 [+0.011, +0.193] |

So the review needs no drawn-tile mark to gain late. A sampler on the decisions where model
eb's own gaps are largest adds nothing: 0.68 to 0.72 on the top 10 to 40 % of decisions (11
runs each of `liteb`, `n32b` and `sn32`), against 0.707 alone. Model eb's reading is the late
step that Task 59 builds (section 9).

**More hands do not lift it either.** Model h is model eb's design on four times the hands
(400,000: the first 100,000 and 300,000 more played on the graphics card). It fits the real
hands 1.6 nats better late (27.22 against 28.83, held out), yet reads 0.703 with 2x64 layouts
(+0.091 [-0.018, +0.197] over today's review) and 0.666 with 2x128. At 2x64 models d, e, eb, g
and h read 0.67 to 0.71, whatever their fit. Model i is model h at half the width, so half the
file (15 MB against 31). It fits as well (27.00 nats late) and reads as well: 0.703 with 2x64
(+0.091 [-0.040, +0.219]) and 0.709 with 2x128. Task 59 uses it.

**Two positions hold most of the gap.** Model eb's late reading misses 0.293 of the key's own
spread (it keeps 0.707). Position 53 alone accounts for 0.141 of that, and 545 for 0.036; the
other 83 positions together add about 0.12. The reading on the key's own layouts (64 a half)
misses 0.156: 0.056 at 53, under 0.005 at 545 and about 0.10 on the rest. So on all but these
two positions the hand-drawing network already reads about as well as the key's own layouts.
At 53 the network's first choice throws 7p, and the key ranks throwing G 94 points better: in
the key one seat holds a flush in dots waiting on 7p or 8p (7p deals in 0.48 of the time), and
another waits on G (0.65). Model eb puts 0.11 on 7p and 0.20 on G. At 545 one seat has a single
tile left: the key says 7p (153 of 256 layouts), model eb says the white dragon (109).

**Where the models fall short: who is ready.** Against the key, every model puts too little
danger on the player's throws: model eb 0.029 a throw, where the key has 0.041 (the share of
layouts in which some seat wins at once on the tile, over 532 throws at 72 late positions). And
it misjudges which seat is ready. Its ready rate for a seat differs from the key's by 0.122 on
average, twice the key's own noise (0.059 between its two halves of 128 layouts). At position
600 the key holds two seats ready, at 0.89 and 0.91: one with pairs of the honours it never
threw, one with a flush in bamboos. Model eb holds them ready at 0.36 and 0.16. The key's
certainty comes from the whole run of a seat's choices, which no model reads as sharply. Three
cheap repairs fail. Dropping the layouts the play rules out moves eb from 0.707 to 0.711.
Weighing each layout by the network's chance of each seat's last discard (that turn rebuilt
from the layout) barely moves readiness: 0.272 to 0.256 on the five worst positions. And
tilting the layouts toward ready seats, until their danger matches the model's own danger
output, puts the wrong seats in and scores 0.667.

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

**Section 6's options** (research, not the shipped review). `evkey run guide_draws=<dir>` starts
each seat's sampler from a hand model's draws (`hand_model.py sample` files) instead of the
tables; `guide_point=` and `guide_eps=` set how much of the guide holds the drawn hands as
they are. `rescue_below=` and `rescue_seat=` widen the rescue, and `seat_lines=1` writes what
each seat's lines found. `evkey cmd=weigh` weighs a hand model's draws by the play over
`fills=` random back-stories. `hand_model.py train --device cuda` fits on the graphics card,
about nine times faster than two busy CPU threads; `--min-disc N` fits on the decisions from
the N-th discard on. `--blind` reads no other seat's drawn-tile mark (below). `--more <chunk
folders> --group K` fits on more hands than fit in memory, `K` chunks at a time, watching the
same held-out rows; `--best late` keeps the checkpoint best on the rows from the 48th discard
on. `hand_real_gpu.py` makes the same training rows as `hand_real.py` with the hands played on
the graphics card in lockstep (2,000 hands in 37 s on two threads, against 67 minutes for
100,000 on seven); its network's moves match the Rust export within 2e-5.

**The hand models and the drawn-tile mark.** A hand model reads the network's whole input row,
and that row's `passed` and `history` blocks carry whether each of the other seats' discards was
the tile just drawn. The owner ruled that nobody can tell this (2026-11-20). Rebuilding each of
the 1,200 benchmark positions twice from the same public facts, once with the other seats'
marks flipped, changes 382 of the row's 4,881 inputs, all within a list of 489; the 933 base
features never change. Models a to g read those inputs, so their figures here are not
admissible as they stand. With `--blind` the model multiplies those 489 inputs by zero; a test
pins that its outputs then do not move with the marks. On the same hands and schedule the blind
model's held-out late figure is 28.83 nats against 28.53 for model e: blindness costs 1 %.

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
6 of a hand's 7 late decisions, where `liteb` reads 3. On the stand-in key they scored lower:
0.62 on the top 75 % and 0.65 on all, against 0.68 for `liteb` on the top 40 % by today's gaps.
(The runs' own seconds vary with the queue's load: the same five positions took 1.4 times longer
in `liteb`'s run than in that job. So the phone times are a guide.) The corrected key and 11
runs each change the ranking: 32 lines with the small network as the samplers' own weight
(`sn32`) score 0.651, level with `n32b` (0.653) and above `liteb` (0.627), at about 120 phone
thread-seconds a read against 312 and 181 (section 6). So as the samplers' own weight the small
network is the cheapest at the same score. As a proposer for the key's network it stays out.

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

Task 59 in `docs/plans/2026-11-16-self-play-network.md` builds the late reading of section 6.
From the 48th discard the review reads every legal move with the network's 4-discard round, on
2x64 layouts drawn by the blind hand-drawing network (model i; model eb, twice the size, reads
the same) with the missed-win filter. It must keep a late share of at least 0.687 on the new
key and fit the phone's time for one hand.
Before the 48th discard nothing changes. Task 58's second pass stays off: it adds nothing late
(section 5), and nothing clear on the whole key either (section 12).

Task 60 starts the same reading at the 24th discard, on 64 layouts in both stages, without the
cut before the 48th (section 12). It must lift the middle at least 0.03 over the head (mean of
three runs), score at least Task 59's every move on the same seeds, and fit the phone's time.

Section 13 changes the key's method (17 December). Until the plan key is whole, the gates above
stay on the key of 16 December; they will be stated again on the plan key.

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
  The seat's own later moves were the network's as well, so a move also paid for the network's
  next discard; section 13 puts that discard right.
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

## 11. Task 59: the late reading built in the engine (16 December)

Task 59 builds section 6's late reading in the app engine, off by default
(`review.late.on: false` in `crates/app-api/engine-settings.json`). From the 48th discard the
review reads every legal move with the network's 4-discard round, at temperature 1 in every
seat, read by the review's value head. It plays the round on 128 layouts drawn by model i in
half precision (7.6 MB). A move's EV is the round's value reads plus its results, less the first
choice's, cut at 0. Before the 48th discard the review answers as before, bit for bit (a test).

**The draw in Rust** (`crates/search/src/hand_model.rs`, `WorldSampler::Hand`). It ports the
PyTorch draw with the readiness step and 8 tries a hand. A layout is drawn again, up to 4 times,
while a seat could have won on a tile thrown since its last discard (section 6's filter, from the
game's own passed-win rule). Against PyTorch on position 53, the log chance of 12 fixed layouts
agrees within 3.9e-6 (model i, full precision) and 2.5e-6 (half precision). The mean of every
one of the 102 counts over 10,000 draws agrees within 2.6 and 2.4 standard errors. A small
random model in git pins the same in the test suite (2.7e-6, 2.2). A draw takes about 2.5 ms on
one PC thread and 2.7 ms in WebAssembly with SIMD: 0.35 s for a decision's 128 layouts.

**The score** (rows: `runs/evgap/t59-review-late-cut.jsonl`, `-uncut.jsonl`; `evreview hand=`
on the 85 late key positions and 43 other late positions, Task 57's rows elsewhere):

| late, new key (85 positions) | share | less today's review |
|---|---:|---:|
| today's review (Task 55) | 0.612 [0.367, 0.830] | |
| Task 57: the result head | 0.569 [0.304, 0.812] | -0.043 [-0.099, +0.014] |
| Task 59, cut at the first choice | **0.780** [0.585, 0.915] | **+0.168** [+0.059, +0.294] |
| Task 59, not cut | 0.773 [0.581, 0.911] | +0.161 [+0.045, +0.289] |

The gate was 0.687; the cut form is kept. It beats section 6's 0.703 for the same model and
the same 128 layouts. It differs in two ways: the cut at the first choice and the filter of
impossible layouts (and the draws' own luck). Which gains most was not measured. Position 545 is now read well: its miss falls from
16,084 to 2,988 against the key's 19,247 (both halves' product). Position 53 still misses most:
19,722 against today's 24,383, and the reading keeps the first choice where the key prefers
the green dragon. (Today's review scores 0.612 here against 0.616 in section 5; the cause was not checked.)

**Phone time.** The estimate first, from the measured costs. A late decision took 22 s on one
busy PC thread (median 23, nine in ten under 39), about twice section 8's figure. At the study's
3.3 phone seconds to a native second, that is about 50 to 75 phone thread-seconds a late
decision. A hand's 7 late decisions then take about 350 to 525, and its 16 earlier ones about
100: about 75 to 105 s on six phone threads. So a median hand likely fits the 127 s, but the
nine-in-ten figure may come close to it. The measured timing (Task 53's harness, four and six
threads, `-Hand`) waits for queue job 2196; it is the condition for switching the setting on.

**Phone time, measured (17 December, queue job 2239).** Task 53's harness
(`experiments/review_phone_timing.mjs`, WebAssembly with SIMD, 60 hands of 23 decisions, 10 per
band, every late decision read this way; phone = Node x 3). Its unit check read 2.18 ms a value
read (job 2196: 1.97 ms), so the PC was not loaded. Job 2236 ran on a loaded PC (14.1 ms a value
read) and is not counted (`runs/review-timing-t59/*-job2236-loaded.*`).

| threads | decision, median (phone) | hand, median (phone) | hand, nine in ten (phone) | late reading, phone thread-s a decision |
|---:|---:|---:|---:|---:|
| 4 | 0.81 s (2.4 s) | 39.5 s (118.6 s) | 50.2 s (150.5 s) | 45.2 |
| 6 | 0.64 s (1.9 s) | 29.9 s (89.5 s) | 39.2 s (117.7 s) | 37.4 |

The hand model's draws cost 1.12 ms a layout, 0.14 s of a late decision's 128 layouts; the
round's reading is the rest. On six phone threads nine hands in ten finish under the 127 s
limit (117.7 s), so the setting is now on (`review.late.on: true`); on four threads they do not
(150.5 s). The engine reads late only when the app also loads the hand model
(`runs/evgap/hand-real/hand-i-half.mjhm`, 7.6 MB, not in git); without it the review is as
before. Files: `runs/review-timing-t59/simd-review-late.json`, `timing.log`.

## 12. The whole key: every move, and the reading from the 24th discard (16 December, evening)

By the evening the samples of the other positions were done. The key now covers 204
positions: before the 24th discard the heavy 30 and 23 of the other 324; from the 24th to the
47th the heavy 30 and 36 of the other 302 (two samples of 18); from the 48th the heavy 40 and
45 of the other 130. Each sample is pooled by its true numbers, so every move now has a figure.
The sums are 126,988 before the 24th discard, 276,251 to the 47th, 174,984 from the 48th and
578,223 in all. Three late positions have a seat sampled past the listing cap: 103, 330 and 545
(45 and 434 are now listed in full, section 2).

**The second middle sample mattered.** With the first 18 alone, one position (690) stood for
16.8 of the other 302 and held a fifth of the middle's sum, and every middle share sat about
0.06 lower (the head 0.730, today's review 0.726). The second 18 halve its weight. It still
carries 30 % of the head's middle miss (the readings value a flush there too low), so the middle
figures stay the least sure of the three stages.

**The heavy lists were too kind.** In the middle the head scores 0.901 on the heavy 30 but 0.614
on the sample of the other 302. So section 5's look at every move (0.85 with Task 59, on the
heavy lists) falls to about 0.81 on the whole key.

| whole key | before the 24th | 24th to 47th | from the 48th | every move |
|---|---:|---:|---:|---:|
| today's review (Task 55) | 0.799 | 0.784 | 0.612 | 0.735 |
| Task 57: the result head | 0.918 | 0.795 | 0.569 | 0.754 |
| less today's review | +0.119 [+0.070, +0.165] | +0.011 [-0.031, +0.053] | -0.043 [-0.098, +0.014] | +0.018 [-0.012, +0.049] |
| Task 58: the second pass | 0.959 | 0.820 | 0.562 | 0.772 |
| less the head | +0.041 [-0.012, +0.096] | +0.025 [-0.002, +0.059] | -0.007 [-0.041, +0.024] | +0.019 [-0.002, +0.041] |
| Task 59: the head, and the late reading on 128 layouts (mean of 3 runs) | 0.918 | 0.795 | 0.741 | 0.806 |
| the reading from the 24th discard, 64 layouts (mean of 3 runs) | 0.918 | 0.834 | 0.729 | 0.821 |
| the same, 128 layouts in both stages (mean of 3 runs) | 0.918 | 0.849 | 0.741 | 0.832 |

The result head keeps its gain before the 24th discard and gains nothing after it (late it sits
0.043 under today's review, inside its range). Task 58's second pass gains a little before the
48th discard, but its range touches zero in every stage, so it stays off.

**Task 59 holds up, but one run is partly luck.** Its late share was 0.780 in the worker's run
(section 11). Two more runs with other seeds gave 0.710 and 0.733, a mean of 0.741 (the gate is
0.687). One run's luck is 0.05 to 0.09 on a stage. Every run beats the head and today's review
on every move:

| run | Task 59, every move | less the head | less today's review |
|---|---:|---:|---:|
| 1 (the worker's) | 0.818 | +0.064 [+0.023, +0.113] | +0.082 [+0.040, +0.129] |
| 2 | 0.796 | +0.043 [+0.005, +0.087] | +0.061 [+0.019, +0.108] |
| 3 | 0.803 | +0.050 [+0.008, +0.097] | +0.068 [+0.026, +0.114] |

**The same reading in the middle.** A research build of `evreview` starts Task 59's reading at
the 24th discard instead of the 48th. On the 66 middle positions, without the cut at the first
choice:

| layouts | run 1 | run 2 | run 3 | mean | less the head, run 1 / 2 / 3 |
|---|---:|---:|---:|---:|---|
| 128 | 0.860 | 0.825 | 0.863 | 0.849 | +0.065 [+0.019, +0.109] / +0.030 [-0.016, +0.078] / +0.068 [+0.016, +0.119] |
| 64 | 0.837 | 0.804 | 0.861 | 0.834 | +0.042 [-0.015, +0.094] / +0.009 [-0.033, +0.056] / +0.066 [+0.007, +0.121] |

All six runs gain on the head; three clear zero alone. The cut at the first choice costs the
middle at both sizes (means 0.823 against 0.834 at 64, 0.838 against 0.849 at 128): there the
key sometimes prefers a move other than the network's first choice. Late, the cut helps a little
(0.780 against 0.773 in the worker's run). On the first sample 32 layouts proved too noisy (one
run of two fell under the head), so they were not run on the second.

**Both stages on 64 layouts, paired with Task 59 on the same seed** (late cut, middle uncut):

| run | every move | less Task 59 as built | less today's review |
|---|---:|---:|---:|
| 1 | 0.835 | +0.018 [-0.012, +0.048] | +0.100 [+0.054, +0.150] |
| 2 | 0.796 | -0.000 [-0.022, +0.021] | +0.061 [+0.009, +0.116] |
| 3 | 0.830 | +0.027 [-0.001, +0.056] | +0.094 [+0.050, +0.139] |

The middle gains +0.009 to +0.066 on the head; the late stage loses 0.007 to 0.015 at 64 against
128. A decision costs about 8.7 s on a busy PC thread at 64 layouts in either stage, against 20.5
to 24.2 s for the late reading at 128. With 7 late and about 8 middle decisions a hand, both
stages on 64 cost about 130 PC thread-seconds a hand, against 155 to 170 for Task 59 as built.
So the split scores about 0.015 more every move for less phone time. Task 60 builds it.

**More layouts do not close the gap.** Averaging each move's value over the three runs stands in
for one reading with three times the layouts. In the middle 384 layouts score 0.858 and 192
score 0.853 (one run's means: 0.849 and 0.834). Late, 192 layouts score 0.757. The readings level
off near 0.86 in the middle and 0.75 late. What limits them is how good the layouts are, not how
many there are.

**What 0.90 would take.** The key's own layouts, read the same way, show how far each stage can
go. Half a's layouts feed the reading and half b's truth scores it, so the reading never sees
what it is scored on.

| key's own layouts, four-discard reading | before the 24th | 24th to 47th | from the 48th | every move |
|---|---:|---:|---:|---:|
| 32 layouts | 0.934 | 0.865 | 0.851 | 0.876 |
| 64 layouts | 0.938 | 0.881 | 0.844 | 0.882 |
| 128 layouts | 0.949 | 0.884 | 0.871 | 0.894 |
| 128, late mixed with a fast play-out and pulled to today's review (section 6) | 0.949 | 0.884 | 0.919 | 0.909 |

On the key's layouts the same four-discard reading reaches about 0.89 every move, and 0.91 with
the late mix. On the layouts a phone can draw (model i) it reaches 0.82 to 0.83. Most of the gap
is late: on 128 of the key's layouts the late stage scores 0.87, or 0.92 with the mix, against
0.74 on model i's. In the middle it is 0.88 against 0.83 to 0.85. Before the 24th discard the head (0.918) is already near the ceiling
(0.949). On the first middle sample, reading 8 and 12 discards ahead lifted the key's layouts
from 0.817 to 0.855 and 0.881, at about two and three times the cost, and model i's from 0.785
to 0.806 and 0.816.

So 0.90 on every move needs layouts as good as the key's, above all late. The key spends 1,000
to 6,800 PC seconds drawing them for one late position (section 8), 40 to 250 times what a phone
can spend on a decision. Within the phone's time the best seen is about 0.82 every move (Task
60), and 0.90 is out of reach of this kind of reading.

## 13. Carry-forward: a move was graded by the network's next discard (17 December)

The owner looked at Puzzle 1 of the puzzle page (benchmark position 502) on 17 December, where
the key put 四筒 12.6 points under 二筒:

> "Realistically the player should hit 2t at some point, before reaching the point of waiting to
> win"

and, told that the play-out player's later moves count in the grade of the move being judged:

> "This seems unacceptable to me so far as the benchmark is intuitively already mal-performing"

**He is right, and the fault is in the key's method.** The key plays a move and then lets the
network play every seat to the end (section 2), the deciding seat too. So a move's value also
holds whatever the network does at that seat's later turns. In position 502 the seat holds a pair
of 二筒 beside a sou hand. After 四筒 the network's own later discards score 32.7 points; with 二筒
as the next discard the same play-outs score 50.3. The key charged that difference to 四筒.

**The plan key.** `evkey cmd=plan` plays every legal move again on the key's own layouts: once
as the key does, and once for every tile kind X the seat holds as "this move, then X at the
seat's next discard, then the network in every seat". A move takes the value of its best plan.

- The plan used on half a's layouts is chosen on half b's, and the other way round. The luck
  that picks a plan never counts in its value.
- A plan is chosen only when it beats the network's own next discard by 2 standard errors of
  the paired difference on the choosing half. That figure is the guard; how it was set stands
  below. With no plan chosen, the move keeps the key's value.
- While a planned tile waits, the seat passes a pung or a kong on that tile: a seat that means
  to throw 二筒 does not pung 二筒. A planned tile the seat does not hold waits until it is drawn.
- A win is still declared whenever it is legal, as in the key.
- A plan is one tile for every layout, so it reads nothing hidden, and a player at the table
  could follow it. The layouts are the key's, drawn from the public facts (section 2).

`experiments/evkey_plan_key.py` turns the runs into key files that `evkey_score.py` reads:
`<out>/plan` is the plan key and `<out>/plain` the old player on the same play-outs. A file has
a row a layout. A move that keeps the network's own next discard takes the mean of all its
play-outs of the layout: the plan runs' and the one in the key's own file. A move with a plan
takes that mean plus the plan's gain on the play-outs that have both ("The scores' own play-out
noise" below says why). `experiments/evkey_plan_checks.py` prints the checks of the rule that
this section quotes.

**Puzzle 1 (position 502, after 8 discards).** The seat holds 七萬, 二筒 二筒, 四筒, 一索, 二索 二索 二索,
八索, 九索 九索 and a pung of 五索. Expected points of the hand after each move, on 512 layouts: five
sets of play-outs from the plan runs (2,560 a move; 二索 seven sets) and the key's own:

| move | old player, same play-outs | plan key | next discard by plan (half a / half b) |
|---|---:|---:|---|
| 七萬 | 31.7 | 52.6 | 二筒 / 二筒 |
| 二筒 | 50.6 | 50.6 | none |
| 四筒 | 32.7 | 50.3 | 二筒 / 二筒 |
| 八索 | 13.2 | 23.6 | 二筒 / 二筒 |
| 一索 | 12.4 | 22.0 | 二筒 / 二筒 |
| 二索 | 10.2 | 11.7 | 二筒 / none |
| 九索 | 10.9 | 10.9 | none |

Both columns share their play-outs, so their difference is the method's alone. (The key's own
file gives 二筒 47.9, 四筒 35.3 and 七萬 34.2: 二筒 less 四筒 +12.6, standard error 4.5.) On the shared
play-outs 二筒 less 四筒 was +18.0 (1.7) and is +0.4 (1.8); 二筒 less 七萬 was +19.0 (1.9) and is -2.0
(1.7). The three moves that keep the sou hand score alike, as the owner said: whichever goes
first, 二筒 goes next. 二索 is an open move (below): "二索, then 二筒" gains 5.7 points on all
layouts together and passes the guard on one half only, so 二索 keeps part of the old player's
value.

**Puzzle 3 (position 859, after 32 discards; 512 layouts, five sets and the key's own).** The
seat holds 四萬 四萬 四萬, 五萬, 六萬 六萬, 九萬 九萬, 七索, 南, 白 白 and a pung of 一萬:

| move | old player, same play-outs | plan key | next discard by plan (half a / half b) |
|---|---:|---:|---|
| 白 | 75.8 | 75.8 | none |
| 南 | 40.3 | 75.2 | 白 / 白 |
| 七索 | 39.2 | 73.2 | 白 / 白 |
| 五萬 | 48.5 | 48.8 | none / 五萬 |
| 四萬 | 24.6 | 32.3 | 白 / 白 |
| 六萬 | 25.2 | 25.2 | none |
| 九萬 | 22.4 | 22.4 | none |

The old player put 白 35.5 points (2.0) over 南 (the key's own file: 35.7). Those points belong
to breaking the pair of 白, which the network does not do a turn later. With the next discard put
right, 白 less 南 is +0.6 (2.4) and 白 less 七索 +2.6 (2.1). (五萬's plan, on one half: a 五萬 drawn
later goes straight out again.)

**Position 851 (after 25 discards; 512 layouts, one set and the key's own).** The seat holds a
sou hand (一索, 三索, 五索 五索 五索, 六索, 七索, 八索, 九索), a pair of 發 and the loose tiles 九萬, 東 and 中:

| move | old player, same play-outs | plan key | next discard by plan (half a / half b) |
|---|---:|---:|---|
| 發 | 39.5 | 56.8 | 東 / 東 |
| 中 | 30.1 | 53.0 | 發 / 發 |
| 九萬 | 29.0 | 49.0 | 發 / 發 |
| 東 | 28.0 | 47.5 | 發 / 發 |
| 九索 | 21.9 | 21.9 | none |
| 一索 | 20.9 | 20.9 | none |
| 六索 | 20.5 | 20.5 | none |
| 八索 | 19.9 | 19.9 | none |
| 五索 | 17.4 | 17.4 | none |
| 三索 | 14.0 | 14.0 | none |
| 七索 | 13.9 | 13.9 | none |

發 led the three loose tiles by 9.5 to 11.6 points (standard errors 3.1 to 3.2; the key's own
file alone: 12.7 to 17.2) and leads them by 3.7 to 9.3 (5.1 to 6.4). Every good line throws one
發 within two discards. The old player did not, so each loose tile lost about 20 points for it.

**Position 142 (after 32 discards, 256 layouts)** is a claim: pung or pass. The key's own file
put the pung 10.3 points over pass (18.3 against 7.9; standard error 4.8). One more set of
play-outs says the opposite (9.5 against 15.3). Together they give the pung 13.9 and pass 11.6
(+2.2, standard error 3.4). No plan pays there (the pung's +0.8 has a standard error of 3.1).
So that gap was play-out noise, not the next discard's.

**The six other puzzles** (positions 573, 418, 591, 158, 45 and 434) keep their values: no
move's value moves by more than 1.8 points (position 45's 發: +1.8, standard error 1.3), and
none by more than twice its standard error. Position 434's 二筒 keeps -13.0. Puzzle 5 (591) had
one open move (below): "一筒, then 六筒". On three sets of play-outs it is not real, and 一筒 keeps
17.1. 六筒 stays the best move at 29.7, with 白 at 24.9 (六筒 less 白 +4.8, standard error 1.3).
Puzzles 6 and 7 (158 and 45) got four more sets of play-outs and stay too close to call: 八萬
leads 東 by 0.6 points (95 % range -2.9 to +4.1), and 發 leads 中 by 0.5 (-3.4 to +4.4).

**Late in a hand the next discard is the dangerous one (positions 53 and 602).** Position 53
(after 63 discards, 256 layouts; 發 on three sets of play-outs). The seat is ready with an
all-pung hand: 一萬 一萬 一萬, 五索 五索, 西 西 西, 發 發 and a pung of 南. It has just drawn 七筒. Two
other seats each show two pungs, three of the four in circles (二筒 and 九筒; 六筒 and 中), and each
has thrown one circle tile in the whole hand:

| move | old player, same play-outs | plan key | next discard by plan (half a / half b) |
|---|---:|---:|---|
| 一萬 | -81.0 | -25.1 | 發 / 發 |
| 五索 | -60.5 | -30.3 | 一萬 / 發 |
| 發 | -36.1 | -35.2 | 五索 / none |
| 西 | -101.3 | -37.9 | 西 / 發 |
| 七筒 | -124.0 | -124.0 | none |

七筒 is the network's first choice: it keeps the hand ready. In the play-outs of the key of 16
December it ends with the seat paying for a hand at the cap in 56 of one half's 128 layouts and
80 of the other's. After 一萬, 五索 or 西 the old player's next discard cost 30 to 64 points; a
safe tile next costs nothing. 發 less 一萬 was +44.9 (5.5) and is -10.1 (4.8); 發 less 西 was
+65.3 (6.7) and is +2.7 (5.5). 發 is an open move (below): "發, then 五索" gains 7.0 points on all
layouts together and passes the guard on one half. In position 602 (after 60 discards, 256
layouts) 九萬 goes from -36.4 to -26.2 and 三索 from -45.8 to -28.5, both by "七萬 next"; 七萬 stays
at -29.7, 南 at -70.6 and 西 at -59.1. 七萬 less 三索 was +16.1 (2.2) and is -1.3 (2.7).

**Not every gap is carry-forward (position 32, after 32 discards, 512 layouts).** 南 scores 98.7
with the old player and 99.3 on the plan key. 二萬 goes from 25.3 to 63.2, 五萬 from 24.9 to 47.3,
三萬 from 20.8 to 45.4 and 七萬 from 19.6 to 34.0, all four by "南 next"; 九萬 keeps 12.4. 南 less 二萬
was +73.4 (3.2) and is +36.1 (4.9). Half of that gap was the next discard's. The other half is
the move's own: 南 has to go now.

**How strict the guard must be.** A loose guard lets luck choose plans. Luck never counts in a
plan's value, since the other half grades it. But a plan chosen by luck is a forced discard, and
a forced discard is on average worse than the network's own: such a pick pulls the move's value
down. A strict guard misses real plans, which leaves the move's value down too. So the right
guard is the one whose plans gain the most on the half that did not choose them
(`evkey_plan_checks.py cmd=guard`). On all 204 positions (1,660 moves; 3,113 best plans, one
for a move and a half):

| guard | plans chosen (a move, a half) | their gain on the other half | of that, gains | losses | under the best by |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 1,980 | +674 | +3,255 | -2,580 | 430 (standard error 166) |
| 1.0 | 1,271 | +883 | +2,396 | -1,514 | 221 (114) |
| 1.5 | 627 | +1,019 | +1,704 | -685 | 84 (65) |
| 2.0 | 280 | +1,104 | +1,355 | -252 | the best |
| 2.5 | 135 | +1,029 | +1,110 | -82 | 75 (44) |
| 3.0 | 64 | +907 | +913 | -6 | 197 (54) |
| 4.0 | 34 | +701 | +702 | -1 | 403 (58) |

The key takes the strictest guard within one standard error of the best: 2.0, which is the best
itself. (The standard error is taken per layout, since a position's moves share their walls.)
On the first 58 positions 1.5 had led 2.0 by 86 (standard error 38). 32 of those had been
picked for likely carry-forward, where a plan on weak evidence is real more often. By the
evidence on the choosing half, a move's best plan gains this much on the other half: z from 1.0
to 1.5, -0.2 points (standard error 0.2); from 1.5 to 2.0, -0.3 (0.2); from 2.0 to 2.5, +0.6
(0.5); from 2.5 to 3.0, +1.8 (1.1); from 3.0 to 4.0, +6.9 (2.0); above 4, +21.7 (6.3). Under a
z of 2 a plan gains nothing on the half that did not choose it. The scores hardly depend on the
choice: today's review scores 0.707 on the key made at guard 2.0 and 0.706 at 1.5, and Task
59's first run 0.799 on both.

The losses are real picks. A plan that is usually a little better and now and then much worse
can pass the guard on a half that holds none of its bad cases. In position 765 "南, then 北"
passes on one half and loses 7 points on the other.

**The choice itself adds almost nothing to the share that moved.** With a random sign on every
play-out's (plan less no plan), no plan has a real gain. On all 204 positions the gaps then
"move" by 0.19 % of their second moment at guard 2 (standard error 0.07), by 0.63 % at 1.5, by
2.3 % at 0.5 and by 0.01 % at 2.5 (`cmd=placebo`, 40 runs). The share that really moved is
5.1 % (below).

**A plan named beforehand earns no lower guard.** In the first 29 positions one plan carried
nearly all real gains: "throw at the next discard the tile that is the best discard now" (the
natural plan). There it gained on the other half even on weak evidence: +1.5 points (standard
error 0.7) with z from 0 to 0.5. A sharper rule was written down before any further position was
converted. By it the natural plan passes at any gain above zero, another plan at 3 standard
errors. On the 9 positions converted afterwards the natural plan with z from 0 to 0.5 loses 2.9
points (1.2) on the other half. The rule's picks lose 70 points there in all, where a guard of 1.5 for
every plan gains 42 (`cmd=natural`). The first 29 had been picked for their carry-forward, so
their weak evidence was better than it looked. The rule is rejected: every plan has the same
guard.

**More play-outs where one half misses a real plan.** A layout is the three other hands; every
play-out draws its own wall. In position 502 at most 13 % of the spread of a move's points lies
between layouts: the wall decides. So another wall on the same layouts (`seed=`) is nearly a
fresh sample. The converter adds its rows, and a layout still counts once in every standard
error.

On its first 512 play-outs Puzzle 1's "四筒, then 二筒" passed the guard on one half only (+7.5
points on one half, +20.2 on the other). 四筒 then took half of its correction and read 37.9,
14.6 under 二筒. A plan missed on one half leaves the key between the old player and the truth.
So a move is called open when a plan is real on all layouts together but is not chosen on both
halves. Real means a z of 2 or more and 5 points or more. A position with an open move gets two
more sets of play-outs, once, and all sets together decide by the same rule (`cmd=open`).
Settled on 17 December: position 502's three open moves (real; above) and 591, 675, 765 and 830
(not real on three sets). On the whole key 45 more moves in 35 positions were open at a guard
of 1.5 or of 2.0. With their extra sets 33 are not real: their gains fell from 5 to 11 points
to 5.0 or less. 3 are applied (position 420's 三萬, 637's 五筒, 654's 一筒). 9
stay open in 8 positions, with these gains on all layouts together: 53's 發 +7.0, 502's 二索
+5.7, 555's 三索 +5.3, 589's 一索 +6.3, 660's 白 +5.8, 725's 三筒 +5.6, 746's 三筒 +12.6, and 825's
四萬 and 白 +5.3 and +5.1. They stay as they are: such a move keeps half of its correction or
none. That is 9 of the key's 1,660 moves. A plan picked on one half by luck does no such harm.
It moves one half's values only, and the score multiplies the two halves' gaps, so that noise
cancels on average.

**Fewer layouts lose part of a correction.** 144 of the 204 positions have 128 layouts a half,
not 256. Take 128 a half from the first set of positions 502, 859 and 851, and the moves
corrected by 5 points or more keep 71 %, 93 % and 71 % of that set's correction. With 64 a half
they keep 50 %, 74 % and 43 % (200 draws each). What is lost stays with the old player's value;
the open-move rule is there to find it.

**The cut list.** Every plan on every layout costs one play-out more per tile kind held: about
eight times the key's own play-outs in positions 502 and 859. So for 172 positions the plans
are cut to the four best discards by the key of 16 December (`evkey_plan_key.py sets=`, read by
`evkey cmd=plan plans_file=`): a tile that is a poor discard now is a poor one a turn later. A
claim, or a position with four legal discards or fewer, keeps every tile kind held. Of the 32
positions done with every plan, 27 have more than four legal discards. There, at guard 2.0, 80
of the 106 chosen plans lie inside the cut list. The gaps of those positions move by 0.320 of
their second moment with every plan and by 0.325 with the cut list alone: the list keeps the
whole correction. A move's value differs by 3 points or more in 3 of the 27 positions
(`cmd=cut`).

**The scores' own play-out noise.** A score is measured on one set of play-outs, and every gap
of a position is taken to the network's first choice. So that move's luck shifts all gaps of a
half together. A sampled position stands for up to 14 positions and has 128 layouts a half.
`evkey_score.py noise=400` redraws the layouts inside each half and leaves the positions as they
are. On the key of 16 December a score then moves by this much (one standard deviation): early
0.23, mid 0.05, late 0.03, every move 0.04. The difference between two reviews moves far less,
since both are measured on the same play-outs: 0.008 for today's review less the result head and
0.005 for Task 59 less the head, over every move. So the order of the reviews in sections 5 and
12 stands. A level is known less sharply than its range from redrawing positions says, the early
one above all.

The first conversions showed it. With the key's own play-outs replaced by the plan runs' fresh
ones, the result head's early score read 1.10 before any plan was applied, against 0.92 on the
key of 16 December. In position 285 (early, sampled) the first choice's mean was 2.4 and 3.2 on
the key's two halves, and 5.4 and -5.8 on the fresh play-outs.

Two changes follow:

- **The converter pools play-outs.** The plan runs replay the key's own layouts. A move that
  keeps the network's next discard takes the mean of all its play-outs of a layout: the plan
  runs' and the key's own. (A layout's two results correlate at 0.10, so each is nearly a fresh
  sample.) A move with a plan takes that mean plus the plan's gain on the play-outs that have
  both.
- **More play-outs of the first choice.** For the 23 early and 36 mid sampled positions the
  first choice gets four more sets of play-outs with the position's own plans (`evkey cmd=plan
  moves=<first choice>`, seeds 11 to 14; about 13 thread-hours). The converter reads such a run
  as more rows of that move alone.

Measured on the final plan key by the same redraw: 0.042 to 0.046 early, 0.018 to 0.019 mid,
0.026 late and 0.016 for every move, against 0.23, 0.05, 0.03 and 0.04 on the key of 16
December. The difference between two reviews moves by 0.003 to 0.006 over every move.

The redraw takes the layouts of a half as unlike. Late they are alike, so the late noise is
about 1.4 times the figure above (section 15, "The key against itself").

**A later player that takes the network's top choice changes nothing.** `evkey cmd=plan
later=top` makes the seat's free later choices the network's top-scoring move, where the key
draws from its scores. On 14 positions (the eight puzzles and 851, 142, 53, 602, 279, 420) a
move's value changes by +0.33 points on average (standard error 0.33), and 0.5 % of the gaps'
second moment moves. The habit lies in what the network prefers, not in its dice. The key's
player stays as it was.

**What the plan key does not do.** It puts one later discard right. After it the network plays
the seat again, so a habit two turns later still counts. The other seats play as the network
does, as before: the key is still the EV at a table of such players. A plan is also one tile
whatever the seat draws, where a player would look at the draw first. So the plan key gives a
move no more than that player would get from the same discard.

**A second corrected discard adds nothing so far.** `evkey cmd=plan chain_file=` plays each
chosen plan as it is and with every tile kind as one more step; `evkey_plan_key.py chain=`
chooses the second step the same way. In positions 502, 859, 53, 602 and 32 (first set of
play-outs, guard 1.5) no second step is chosen on both halves, so none of the gaps moves again.
The largest second steps on all layouts together are +8.3 points (z 2.3) in position 32 and +7.4
(z 2.5) in position 53. One corrected discard takes nearly all of the carry-forward there, late
in the hand too.

**How to run it.**

```
evkey cmd=plan net=<playing network> positions=<positions.jsonl> key=<key dir>;<key dir> \
    out=<plan dir> ids=502,859 [plans_file=<cut list.json>] [chain_file=<plans.json>] \
    [seed=1] [later=top] [moves=<move codes>]
python experiments/evkey_plan_key.py sets=<cut list.json> key=<key dir>,<key dir> top=4
python experiments/evkey_plan_key.py plan=<plan dir>[,<plan dir>] key=<key dir>,<key dir> \
    out=<out> guard=2.0 parts=experiments/evkey_parts_bench.json show=502,859
python experiments/evkey_plan_checks.py cmd=guard plan=<plan dir>[,<plan dir>]
python experiments/evkey_plan_checks.py cmd=open plan=<plan dir>[,<plan dir>] guard=2.0
python experiments/evkey_plan_checks.py cmd=changes made=<out> parts=...
python experiments/evkey_score.py key=<out>/plan,<key dir>,<key dir> parts=... rows=... \
    [noise=400]
```

A run goes on where it stopped (finished positions and parts are skipped), and a part made with
other plans stops the run instead of being read back. A second seed goes into another folder;
the converter adds its rows to the first folder's. A run of some moves only (`moves=`, in a
folder of its own) adds rows to those moves alone. Left out, `guard=` is the key's 2.0
(`evkey_plan_key.GUARD`).

**The whole plan key (18 December).** All 204 positions are converted at a guard of 2.0. The
runs, on the job queue: the four positions where a kept pair made the gap (502, 859, 851, 142),
the six other positions of the puzzle page and 22 more where the key preferred a move its own
player would not choose, all with every plan; the other 172 with the cut list; four more sets
for the first choice of the sampled early and mid positions; two more sets for every position
with an open move.

*How much of the key's gaps was carry-forward.* The old player's gaps on the same play-outs
have a second moment of 574,519 (the benchmark's weights). The change to the plan key has
29,502: 5.1 % of it (90 % range 2.3 to 8.6 %; at guard 1.5, 5.0 %). It is concentrated:

| plan key against the old player, 204 positions | |
|---|---:|
| some move's value changes by 3 points or more | 23 positions |
| by 5 or more | 17 |
| by 10 or more | 7 |
| by 20 or more | 6 |
| the best move changes | 19 |
| the network's first choice is the best move | 80 (old player: 76) |
| moves with a plan on both halves | 52 of 1,660 |
| mean change of a move's value | +0.45 points |

In the benchmark's own mix a move changes by 5 points or more in 5.2 % of positions and by 10
or more in 0.8 %. The largest changes: position 53 (西 +63.5), 32 (二萬 +37.9), 859 (南 +34.9),
329 (三萬 +23.5), 851 (中 +23.0), 502 (七萬 +21.0) and 602 (三索 +17.3). So most of the key's gaps
stood. Where a kept pair or a dangerous tile was in play, the next discard held 17 to 64 points
of a move's value.

*The scores on the plan key.* Ranges are 90 % ranges from redrawing positions; the noise is one
standard deviation from redrawing the layouts.

| share | early | mid | late | every move | every move, key of 16 December |
|---|---|---|---|---|---:|
| today's review (Task 55) | 0.798 [0.722, 0.875] | 0.793 [0.741, 0.841] | 0.531 [0.264, 0.799] | 0.707 [0.591, 0.803] | 0.735 |
| result head (Task 57) | 0.914 [0.857, 0.973] | 0.824 [0.775, 0.870] | 0.472 [0.173, 0.759] | 0.726 [0.597, 0.832] | 0.754 |
| late reading (Task 59), three runs | the head's | the head's | 0.691, 0.622, 0.654 | 0.799, 0.776, 0.787 (mean 0.787) | 0.806 |
| middle reading too (Task 60), three runs | the head's | 0.830, 0.836, 0.870 | 0.693, 0.611, 0.643 | 0.802, 0.778, 0.804 (mean 0.795) | 0.820 |
| play-out noise | 0.042 to 0.046 | 0.018 to 0.019 | 0.026 | 0.016 | 0.04 |

The order of the versions is the same on both keys. Task 59's first run less today's review:
+0.092 [+0.056, +0.135] over every move. Each run of Tasks 59 and 60 beats the result head by
+0.050 to +0.078, every range above zero. Against the key of 16 December the early scores are
level (the head: 0.914 against 0.918) and the middle ones higher (0.824 against 0.795). The
late scores are lower: Task 59 scored 0.741 late on the key of 16 December (mean of three runs)
and scores 0.656 here.

*One position holds nearly all of the late fall.* It is position 53 (above). The plan key lifts
three of its moves by 30 to 64 points, so the network's first choice, 七筒, now stands 86 to 99
points under the other four moves. Today's review and the late reading still pick 七筒. The
share weighs a position by its squared gaps: position 53 holds 16 % of the late gaps' second
moment and 5 % of the whole key's (8 % and 3 % on the key of 16 December). Without it:

| share without position 53 | late | every move | every move, key of 16 December |
|---|---|---|---:|
| today's review (Task 55) | 0.707 | 0.769 | 0.772 |
| result head (Task 57) | 0.667 | 0.798 | 0.797 |
| late reading (Task 59), three runs | 0.861, 0.828, 0.823 | 0.856, 0.846, 0.844 (mean 0.849) | 0.840 |
| middle reading too (Task 60), three runs | 0.831, 0.810, 0.812 | 0.849, 0.846, 0.863 (mean 0.853) | 0.853 |

So one position of the benchmark's 856 carries about 0.06 of the every-move score, and without
it the two keys score the versions alike. The key's figure for 七筒 rests on its guessed hands:
in about half of them a hand at the cap takes the seat's discard. One position cannot be
checked against the real deal: that is a single draw, and no benchmark here may read it. So the
scores are given both ways.

## 14. Task 60: the middle reading built in the engine (17 December)

Task 60 builds section 12's split in the app engine. The review setting gets a second range
beside `late`: `middle` reads every legal move the same way (the network's 4-discard round on
layouts drawn by model i) from the 24th discard up to the 48th, on 64 layouts and not cut at the
first choice. While it is on, the late reading uses 64 layouts instead of 128 (`late_layouts`).
Before the 24th discard the review answers as before, bit for bit; with the middle range off,
the late decisions answer as Task 59's (a test pins both). `evreview hand=` now reads both
ranges (`middle=0` gives Task 59's review); the WebAssembly reviewer and Task 53's timing
harness read both.

**The score** (queue jobs 2258-2260, `evreview-t60.exe` on the 152 key positions from the 24th
discard, seeds 1, 2 and 3, Task 57's rows before; `runs/evgap/t60/`). The engine's rows give
section 12's research figures exactly.

| whole key | before the 24th | 24th to 47th | from the 48th | every move |
|---|---:|---:|---:|---:|
| Task 57: the result head | 0.918 | 0.795 | 0.569 | 0.754 |
| Task 59 as built (mean of 3 runs) | 0.918 | 0.795 | 0.741 | 0.806 |
| Task 60, run 1 / 2 / 3 | 0.918 | 0.837 / 0.804 / 0.861 | 0.773 / 0.695 / 0.718 | 0.835 / 0.796 / 0.830 |
| Task 60, mean of 3 runs | 0.918 | **0.834** | 0.729 | **0.821** |

The middle gate was the head's 0.795 plus 0.03, 0.825: passed at 0.834. Paired with Task 59 as
built on the same seed, every move gains +0.018 [-0.012, +0.048], -0.00012 [-0.022, +0.021] and
+0.027 [-0.001, +0.056], a mean of +0.015. Run 2 is level, well inside its own range; the
orchestrator read the gate as "no run worse beyond its range, mean above" (17 December,
`docs/decisions.md`; the owner may change it).

These scores are on the key of 16 December. The plan key (section 13) stops the key carrying
forward the play-out player's later mistakes, so they may move when it is whole.

**Phone time, the estimate.** In the new rows (two threads a job, a busy PC) a middle decision
took 16.7 s median and a late one at 64 layouts 12.0 s. Task 59's late reading at 128 layouts
cost 37.4 phone thread-seconds a decision on six threads (section 11). Half the layouts gives
about 19 late, and the middle at 1.4 times that about 26. A hand's 7 late and about 8 middle
decisions then cost about 340 phone thread-seconds, against about 310 for Task 59 as built (its
middle decisions read by the head, about 6 each). That is about 5 s more a hand on six threads:
about 123 s nine hands in ten against Task 59's measured 117.7 s, close to the 127 s limit. So the
measured timing decides.

**Phone time, measured (queue job 2261): from the 24th discard it does not fit.** Task 53's
harness on the SIMD package, 60 hands of 23 decisions, both readings, phone = Node x 3. Its unit
check read 3.08 ms a value read against 2.18 ms in job 2239, so the PC was somewhat loaded.

| threads | hand, median (phone) | hand, nine in ten (phone) | late reading at 64, phone thread-s | middle reading, phone thread-s |
|---:|---:|---:|---:|---:|
| 4 | 61.8 s (185.5 s) | 71.7 s (215.2 s) | 26.1 | 56.3 |
| 6 | 59.4 s (178.2 s) | 69.9 s (209.8 s) | 27.3 | 65.5 |

A middle decision costs about 2.5 times a late one at the same 64 layouts, not the 1.4 times
the PC rows suggested: the round runs longer with more tiles left. Even at the unloaded speed
(scaled by 2.18 / 3.08) six threads take about 149 s nine hands in ten, over the 127 s limit.

**A later start.** The plan's fallback starts the middle reading later. Each decision costs the
same whatever the start, so the two timing runs combine: decisions before the start take job
2239's cost (the head), the rest job 2261's. The method gives job 2239's measured 117.7 s with
the middle off. On six threads, nine hands in ten:

| middle from | as measured (loaded) | at the unloaded speed | middle share, mean of 3 runs | every move, mean | less Task 59, runs 1 / 2 / 3 |
|---:|---:|---:|---:|---:|---|
| 24th | 205 s | 149 s | 0.834 | 0.821 | +0.018 / -0.000 / +0.027 |
| 32nd | 167 s | 123 s | 0.834 | 0.820 | +0.018 / -0.001 / +0.027 |
| 40th | 147 s | 111 s | 0.804 | 0.806 | +0.001 / -0.001 / +0.002 |

(Scores from the same rows: a decision before the start keeps the head's figures.) The 24th to
31st discards carry almost none of the middle's gain; the 32nd to 39th carry nearly all of it.
So the 32nd is the start to time: at the unloaded speed it fits (123 s), as loaded it does not.
The 40th gains nothing clear on Task 59 and so is not worth its cost. Queue job 2286 times the
32nd start (`pkg-simd-m32`, a package built with `middle.from` 32); `review.middle.on` stays
false until it ends.

**The 32nd start, timed (18 December).** Job 2286 ran Task 53's harness on the same 60
positions with the middle reading from the 32nd discard (64 layouts in both stages). A hand of
23 decisions, phone time = PC time x 3:

| phone threads | hand, median (phone) | hand, nine in ten (phone) | late reading, phone thread-s a decision | middle reading, phone thread-s a decision |
|---:|---:|---:|---:|---:|
| 4 | 42.2 s (126.5 s) | 51.3 s (153.9 s) | 23.0 | 48.8 |
| 6 | 30.9 s (92.8 s) | 37.4 s (112.1 s) | 24.9 | 52.2 |

On six phone threads nine hands in ten take 112.1 s, under the 127 s limit (Task 59 alone:
117.7 s). The PC was lighter than in job 2261 but not idle (a value read 2.82 ms, against 2.18
unloaded and 3.08 in job 2261), so the measured figure is not flattered by an idle PC. Four
threads do not fit (153.9 s), as for Task 59 (150.5 s). `review.middle` now ships on from the
32nd discard: every move 0.820 on the answer key (mean of three runs), middle share as from the
24th, against Task 59's 0.806. It reads only when the app has loaded the hand model, as the
late reading does.

## 15. How close the phone's figures are to the key, move by move (18 December)

The share of sections 5 to 14 asks whether a review ranks and spaces the moves as the key does.
The owner, 17 December: the figures themselves must resemble the key's ("the EV needs to be
close as well"), or the review could as well show the best move alone. This section measures
that, and adds a pass to the readings tool that removes the largest misses before the 48th
discard.

The tables down to "The final key and the benchmark's own mix" stand as they were made: on the
plan key of the morning of 18 December (guard 1.5, before the last extra play-outs), with every
key position counted once. That part restates the main ones on the final key (guard 2.0) in
both counts, and the parts after it are on the final key too. The final key moves the typical
misses here by 0.3 at most.

**Measures.** Every figure is a move's EV: the expected points of the hand from that move on,
not its gap to the best move. Take a phone reading X of a move and the key's two halves A and B
(section 13's plan key, 204 positions). X shares no layout with either half, so the mean over
moves of (X - A)(X - B) is X's squared miss against the key's true value: the key's own noise
drops out. Its root is the **typical miss**. Beside it stand the share of moves within 5 points
of the key's middle, and the mean offset (phone less key). Ranges are 90 % ranges from drawing
the positions again.

**A split made first.** `experiments/evclose_split.json` (17 December, before anything was
fitted for closeness; `python/tests/test_evclose_split.py` pins it) halves the benchmark's
positions by stage: a tuning half (27 early, 33 middle, 43 late) and a held-out half (26, 33
and 42 with a key file). Anything chosen for closeness is chosen on the tuning half. The
held-out half is read once.

**Pass mark** (the research session's proposal, adopted by the orchestrator on 17 December; the
owner may change it). On the held-out half: a typical miss of at most 8 over every stage and at
most 10 in each stage, at least 70 % of moves within 5, no stage's offset over 2. A stage that
fails shows no EV figures in the review. The mark does not say how positions are counted: once
each, or in the benchmark's own mix. Both counts are given below.

**The reading a phone can afford ("design A").** The hand guesses are model i's (section 12),
128 layouts a decision. A small copy of the network (`s64x3`, trained on the main network's
play) plays every seat of the play-outs: 0.76 ms a batched call on a phone against the main
network's 3.7. Paired with the main network it reads as close (within 0.2 at 4 and 12 discards;
to the end -0.98 (0.39) in the middle, +0.78 (0.37) early, +0.49 (0.30) late). Before the 24th
discard a play-out runs 12 discards and then reads the main network's value head; from the 24th
to the 47th it runs 24 discards and reads the value head; from the 48th it runs to the end.
`evgrid ... net_belief=1 play_net=<small net>` makes these readings.

| design A, typical miss (90 % range) | positions | all 204 | within 5 | offset | held-out half |
|---|---:|---|---:|---:|---:|
| before the 24th | 53 | 4.43 (3.57-5.26) | 71.8 % | +0.19 | 4.98 |
| 24th to 47th | 66 | 7.28 (5.80-8.84) | 63.5 % | -0.87 | 7.66 |
| from the 48th | 85 | 10.29 (7.44-13.24) | 53.8 % | +1.07 | 11.66 |
| every stage | 204 | 7.75 (6.34-9.21) | 62.9 % | +0.14 | 8.61 |

For scale: the main network's 4-discard round on 64 layouts (the reading of sections 11, 12 and
14) misses by 5.1, 8.6 and 12.7 in the three stages, 9.4 over all. The review as built in
section 14 (run 2) misses by 10.0 over all (10.6 on the held-out half), and before the 24th
discard, where it shows the result head's figure, it sits 3.9 points low.

**What did not help** (tuning half; nothing here was read on the held-out half).

- Another depth or more layouts for the same phone time. In the middle, 24 discards on 128
  layouts misses by 6.91 (5.05 without its largest position), 12 discards on 256 by 6.50
  (5.05), 8 discards on 256 by 6.37 (5.03). Shallow readings are limited by the value head's
  offset, deep ones by play-out noise (about 4.0 and 3.1 of the 5.05). Only twice the time at
  24 discards helps (4.55). Late on 256 layouts: 9.93 on all 204.
- Weighing the hand guesses by how likely they make each seat's last discards under the
  network's policy, one to four discards back (the inputs that mark a drawn-and-thrown tile
  blanked). The clue is real: a seat's last discard is one the policy gives under 2 % in 0.2 to
  1.2 % of the key's guessed hands and 0.4 to 2 % of real hands, but in 12 to 18 % of model i's
  draws. Yet as weights it brings no gain. Late, to the end, 256 layouts: plain 8.31, weighed
  8.76, the same weights shuffled over a position's draws 8.87 (the best of five settings; the
  one-discard weights give 10.07 against 8.80 shuffled). Middle: 6.56, 7.54, 7.37. On 260
  fresh self-play hands the weighed guesses are no better than the shuffled ones at who is
  ready (squared miss 0.0432 plain, 0.0459 weighed, 0.0455 shuffled at 24 to 47 discards;
  0.1543, 0.1559, 0.1568 from the 60th) or at what a seat waits for. A hand model can tell a
  real hand from a drawn one by a clue that does not move the points.
- Drawing many hands and keeping those the policy prices as likely (the same clue as a
  resampling step, so that no layouts are lost). It needs about 1,024 draws a decision: 7 phone
  thread-seconds of pricing and 7 to 21 for the extra draws, against 14 for the whole late
  reading. With position 648 in, its gain on the tuning half is nil.
- A second network that reweighs the drawn hands. It was trained to tell real self-play hands
  from model i's draws given the same public facts (2 epochs, 2.3 hours on the graphics card).
  On fresh self-play hands the miss about who is ready falls 3 % past the 60th discard and not
  at all before. Late, to the end, 256 layouts: plain 8.31, weighed 8.09, the same weights
  shuffled 8.47; all of the gain is position 648 (without it 6.54, 6.56, 6.69). Middle: 6.56,
  6.61, 6.62. So model i is near what the public facts it reads allow.
- Averaging the value read at several depths of the same play-outs. Before the 24th discard:
  3.76 to 3.96 against 3.78. In the middle a read at 8 discards added to the one at 24 comes
  about 0.4 closer (6.91 to 6.42; within 5 from 66.5 % to 70.6 %) for about 4 more phone
  thread-seconds a decision, which a hand's budget does not have. Late it is worse.
- Shrinking a position's gaps between moves toward their mean: no shrinking is best at every
  stage.

**The phone was closer to the old key.** The same readings against the key of 16 December and
against the plan key, same positions:

| design A, typical miss | key of 16 December | plan key |
|---|---:|---:|
| before the 24th | 3.71 | 4.43 |
| 24th to 47th | 5.85 | 7.28 |
| from the 48th | 11.16 | 10.29 |

The plan key puts the play-out player's next discard right (section 13). The phone's play-outs
did not, so its figures still carried the mistake the owner objected to in the key. The moves
the plan key gave a plan hold 51 % of the squared miss before the 24th discard, 55 % in the
middle and 27 % late. In the middle those 151 moves miss the plan key by 10.30 and the same key
without its plans by 6.21; the other 399 moves miss by 5.74.

**The planned-next-discard pass** (`evgrid ... plans_file=<plans.json> plan_layouts=N`,
`net_plans_all_by`). The first N layouts play every move again, once a plan tile, as "this move
now, that tile at my next discard": the rule of `playout::play_move_plan`, with the players and
the uniform numbers of the layout's plain play-out, so the two differ by the plan alone. The
test `a_planned_discard_follows_play_move_plan` pins that a planned play-out ends where
`play_move_plan` ends and that a pair with no plan is the plain play-out bit for bit. The
phone's plan tiles are its own best discards by its plain reading; no key figure enters. A
move's figure is its plain reading plus the gain of its best plan (planned less plain on the
same layouts), added only when the gain beats a guard of so many standard errors
(`experiments/evclose_plan_pass.py`, `python/tests/test_evclose_plan_pass.py`).

First check on three tuning positions, 64 layouts: the new build gives the stored plain readings
to the last digit. Position 32, the gain of "南 next" for four moves: the key +37.9, +24.5,
+22.5, +14.5; the phone read at 12 discards +31.3 (6.5), +21.8 (8.4), +20.4 (5.3), +13.4 (5.4);
read to the end +17.9 (11.6), +15.9 (13.2), -9.6 (13.5), +14.8 (12.6). A shallow reading of the
gain agrees with the key and is the least noisy: the value head smooths what the play-out to the
end leaves to luck.

**Choosing the setting on the tuning half** (queue job 2404: 93 positions, the 10 claim
decisions left out, 64 layouts, 2 plan tiles, gains read at 8, 12 and 24 discards). 144 settings
a stage: the depth the gain is read at, 1 or 2 plan tiles, 16, 32 or 64 layouts, a guard of 1.5
to 3 standard errors, the plan chosen and valued on the same layouts or on opposite halves.

| tuning half | plain | the affordable settings | without the stage's largest position |
|---|---:|---|---|
| before the 24th, 27 | 3.78 | 3.76 to 3.80 | 3.52 -> 3.50 to 3.54 |
| 24th to 47th, 33 | 6.91 | 5.07 to 5.20 | 5.05 -> 5.04 to 5.09 |
| from the 48th, 43 | 8.61 | 8.59 to 8.62 | 6.86 -> 6.82 to 6.86 |

On this half the whole gain is one position (32). Everywhere else the pass neither helps nor
harms at a guard of 2 or more; at 1.5 it lets through false gains (in the middle 33 plans, 14
closer and 19 farther), and a gain read at 24 discards harms. A gain read at 8 discards is as
good as at 12 and cheaper; a second plan tile adds cost and nothing else. The settings cannot be
told apart here, so the choice was made on grounds: the most layouts the phone's time allows
(32), one tile, 8 discards, a guard of 2.5, same layouts; before the 48th discard only, since
late shows no gain. It was written down before the held-out half was read. A rule set before
the sweep also asked that the gain show in 90 % of redraws of the positions; with one position
carrying it, no setting met that (80 %), and the pass went to the held-out half as a candidate
on the ground that position 32's correction is real (3 to 5 standard errors).

**The held-out half, read once** (queue job 2405: 90 positions).

| typical miss | plain | with the pass | change, 90 % range | plans (closer / farther) | within 5 | phone thread-s added |
|---|---:|---:|---|---|---|---:|
| held-out, before the 24th, 26 | 4.98 | **4.41** | -1.46 to -0.02 | 14 (12 / 2) | 71.9 -> 72.5 % | 4.2 |
| held-out, 24th to 47th, 33 | 7.66 | **7.11** | -1.56 to 0.00 | 7 (4 / 3) | 60.2 -> 60.5 % | 2.8 |
| held-out, both | 6.43 | **5.89** | -1.16 to -0.03 | 21 (16 / 5) | | |
| all 204, before the 24th, 53 | 4.43 | **4.11** | -0.82 to 0.00 | 27 (18 / 9) | 71.8 -> 72.2 % | 4.0 |
| all 204, 24th to 47th, 66 | 7.28 | **6.17** | -2.45 to 0.00 | 14 (10 / 4) | 63.5 -> 63.6 % | 3.0 |
| all 204, every stage (late plain) | 7.75 | **7.36** | | | | |

The gain holds, and here it is not one position: without each stage's largest, 5.84 becomes
5.46. Six positions come closer and one goes farther. Neighbouring settings, read as a check and
not as choices, agree: a guard of 2, 2.5, 3 gives 4.43, 4.41, 4.54 early and 7.08, 7.11, 7.15 in
the middle; a gain read at 12 discards 4.38 to 4.51 and 7.19 to 7.39. Late, the pass finds no
plan at all on the held-out half.

**The owner's two puzzles on the phone** (both in the held-out half; EV of each move).

| | key | phone, plain | phone, with the pass |
|---|---|---|---|
| Puzzle 1 (position 502): 二筒, 四筒 | 50.6, 50.3 | 39.7, 23.4 | 39.7, 39.9 |
| Puzzle 3 (position 859): 白, 南, 七索 | 75.8, 75.2, 73.2 | 77.6, 40.2, 47.8 | 77.6, 74.3, 72.7 |

In Puzzle 1 the phone's gain of "二筒 next" matches the key's move by move (七萬 +16.2 against
+20.9, 四筒 +17.7 against +17.6, 一索 +8.8 against +9.6). What stays there is the level: about 10
points low on every move, with either network and at every depth, so it comes from the hand
guesses. Position 851, another pair-keeping position of section 13, is not repaired: the key
finds about +20 for "發 next" on three moves and the phone finds none (+2.2 (3.1), -3.8 (1.7),
-1.2 (2.2)). The cause is not known.

**Against the pass mark, held-out half, with the pass.** Before the 24th discard every clause
passes (4.41; 72.5 % within 5; offset +0.21). The middle passes the typical miss and the offset
(7.11; -0.83) and fails the 70 % within 5 (60.5 %). Late fails (11.66; 47.4 %). Every stage:
8.35 against 8.

**The review versions already built, on the same mark** (held-out half; the stored rows of
sections 5, 11 and 14). A built version stores each move's gap to its first choice and two
readings of the EV itself: the engine's reading after 4 discards and its quick play-outs to the
end. The table takes the closer of the two as the version's figure. The last column scores the
stored gaps. Three numbers in a cell are the three stages.

| held-out half | figure taken | typical miss | every stage | within 5 | offset | gap to the best move within 5 |
|---|---|---|---:|---|---|---|
| review of 15 December (Task 55) | quick play-outs | 10.8, 14.6, 19.0 | 15.2 | 48 %, 43 %, 29 % | +1.5, +2.2, +7.5 | 66 %, 65 %, 65 % |
| with the result head (Task 57) | 4 discards | 7.0, 13.8, 14.6 | 12.3 | 57 %, 52 %, 40 % | -3.9, -3.1, +2.5 | 70 %, 68 %, 65 % |
| with the late reading (Task 59), 3 runs | Task 57's level, its own gaps | 7.3, 14.3, 17.2 | 13.6 | 56 %, 46 %, 35 % | -4.1, -3.4, +2.5 | 70 %, 68 %, 74 % |
| with the middle reading too (Task 60), 3 runs | 4 discards | 7.0, 10.2, 12.8 | 10.3 | 57 %, 51 %, 39 % | -3.9, -0.9, +1.8 | 70 %, 72 %, 73 % |
| design A with the pass | | 4.4, 7.1, 11.7 | 8.35 | 73 %, 61 %, 47 % | +0.2, -0.8, +1.2 | 76 %, 74 %, 65 % |

No built version passes the mark in any stage. Before the 24th discard their typical miss is
inside it, but the figures sit 3.9 low and 57 % are within 5. Design A is closer than every
built version in every stage. One thing the built late reading does as well or better: late,
its gaps to the best move are within 5 in 74 % and 73 % of moves against design A's 65 % (over
all 85 late positions 74 % against 70 %; the ranges overlap), at 37 and 19 phone thread-seconds
a late decision (sections 11 and 14) against design A's 14. Its level is further off.

**What is left is the level of a position, not the gaps between its moves** (the design as
fixed above; nothing was chosen from these figures). A move's miss splits into its position's
level (the mean miss over the position's moves) and the move's gap to that mean; the squares
add. Ranges: the positions drawn again.

| within 5 points of the key | typical miss | level part | gaps part | a figure | a position's level | a move's gap to the best move |
|---|---:|---:|---:|---:|---:|---:|
| held-out, before the 24th, 26 | 4.41 | 3.79 | 2.26 | 72.5 % | 69 % (54-85) | 75.9 % (69.3-82.0) |
| held-out, 24th to 47th, 33 | 7.11 | 6.04 | 3.75 | 60.5 % | 62 % (50-74) | 74.4 % (65.8-82.7) |
| held-out, from the 48th, 42 | 11.66 | 8.82 | 7.63 | 47.4 % | 50 % (39-61) | 65.2 % (58.7-71.3) |
| all 204, before the 24th, 53 | 4.11 | 3.66 | 1.88 | 72.2 % | 71 % | 82.8 % (78.7-86.4) |
| all 204, 24th to 47th, 66 | 6.17 | 5.21 | 3.32 | 63.6 % | 67 % | 77.4 % (72.4-82.0) |
| all 204, from the 48th, 85 | 10.29 | 7.89 | 6.60 | 53.8 % | 57 % | 69.7 % (65.4-74.0) |

A move's gap to the best move says how much the move costs (each side's own best move). It is
within 5 points of the key's in about three quarters of the moves before the 48th discard and
two thirds after, where the figure itself is within 5 in 73 %, 61 % and 47 %. Four gaps in
five are within 5.4, 6.4 and 7.4 points; four figures in five within 5.9, 8.2 and 11.1. The
clause "70 % within 5" fails in the middle because all the moves of a position shift together;
late the gaps miss it too. The phone's own play-out noise in the level is small beside the
shift (1.1, 2.4 and 2.5 points at 128 layouts, tuning half).

Where the shift comes from (tuning half, stored readings). At 12 discards the shift is nearly the
same when the reading runs on the key's own hand guesses instead of model i's: the two shifts
correlate at +0.96, +0.92 and +0.90 by stage and differ by 1.4, 2.8 and 3.9 points, against
shifts of 4 to 9. The value read sees only the public facts, so a layout's hidden hands count
only through 12 discards of play. Where the phone plays to the end on model i's guesses the
shift stays: position 740 reads 13 under the key at 12 discards on the key's own guesses and
12 under it to the end on model i's. The value head and the hand model both carry self-play's
average belief about the hidden hands. The key's belief is sharper, because it prices every
seen decision of every seat. The phone's figures are not biased against the key: on the
held-out half the key's figure regressed on the phone's has slope 1.03, 1.10 and 0.93, and the
two correlate at 0.95, 0.95 and 0.81. They know less. So a rescaling cannot close the shift
(a fitted one had coefficients near 1 on 17 December); only a sharper belief about the hidden
hands can.

**The final key and the benchmark's own mix (18 December, afternoon).** Two things changed
after the tables above. The plan key became final (guard 2.0, section 13). And the count: the
key holds every hard position of the benchmark (100) and a sample of the others (104 of 756).
A table that counts every key position once is half hard positions; the benchmark has one in
nine. In the benchmark's own mix a sampled position stands for the positions it was drawn from:
on the held-out half 32, 16 and 7 of them by stage. The design is as fixed above; nothing was
chosen from these figures.

| design A with the pass, final key | positions, hard + sampled | typical miss (90 % range) | figure within 5 | gap to the best move within 5 | offset | every position once: typical miss, within 5 |
|---|---|---|---|---|---:|---|
| held-out, before the 24th | 16 + 10 | 3.30 (2.2-4.3) | 79.3 % (66.9-89.9) | 85.5 % | +0.63 | 4.10, 74.5 % |
| held-out, 24th to 47th | 14 + 19 | 5.16 (4.1-6.3) | 71.7 % (60.4-80.8) | 89.2 % | -0.19 | 7.04, 60.3 % |
| held-out, from the 48th | 23 + 19 | 10.44 (7.3-13.2) | 46.0 % (34.5-57.9) | 69.3 % | +0.21 | 11.71, 47.1 % |
| held-out, every stage | 53 + 48 | 5.61 (4.6-6.6) | 71.5 % (63.8-78.1) | 84.4 % | +0.28 | 8.31, 60.4 % |
| all 204, before the 24th | 30 + 23 | 3.37 (2.6-4.1) | 78.4 % (69.1-86.9) | 89.4 % | +1.00 | 3.96, 73.9 % |
| all 204, 24th to 47th | 30 + 36 | 4.68 (4.0-5.3) | 74.1 % (67.3-80.3) | 88.6 % | +0.03 | 6.12, 64.9 % |
| all 204, from the 48th | 40 + 45 | 9.03 (7.0-11.0) | 54.4 % (47.3-61.6) | 73.5 % | +0.43 | 10.25, 53.5 % |
| all 204, every stage | 100 + 104 | 5.04 (4.4-5.7) | 73.3 % (68.0-78.2) | 86.8 % | +0.55 | 7.30, 64.0 % |

*Against the pass mark, held-out half.* In the benchmark's own mix the two stages before the
48th discard pass every clause: 3.30 and 5.16 against 10, 79.3 % and 71.7 % within 5 against
70 %, offsets of +0.63 and -0.19 against 2. Every stage together passes too (5.61 against 8).
Late fails: 10.44 against 10, and 46.0 % within 5. The middle's 71.7 % is not firm: its range
runs from 60 to 81 %. With every key position counted once only the early stage passes: the
middle has 60.3 % within 5, late 11.71 and 47.1 %, and every stage 8.31 against 8. Without the
pass the mix gives 3.41, 5.32 and 10.44 (5.69 over all).

*The review versions already built, same half, same mix* (their figures taken as in the table
above; three numbers in a cell are the three stages):

| held-out half, final key | typical miss | every stage | within 5 | offset | gap to the best move within 5 | every stage, each position once |
|---|---|---:|---|---|---|---:|
| review of 15 December (Task 55) | 5.11, 9.28, 17.40 | 9.47 | 73 %, 51 %, 29 % | +1.27, +2.55, +6.34 | 84 %, 70 %, 66 % | 15.16 |
| with the result head (Task 57) | 4.02, 8.17, 12.58 | 7.47 | 78 %, 59 %, 44 % | -1.91, -1.35, +2.46 | 79 %, 86 %, 63 % | 12.25 |
| with the late and middle readings (Task 60), 3 runs | 4.02, 6.70, 11.83 | 6.73 | 78 %, 62 %, 44 % | -1.91, -0.27, +1.60 | 79 %, 89 %, 78 % | 10.28 |
| design A with the pass | 3.30, 5.16, 10.44 | 5.61 | 79 %, 72 %, 46 % | +0.63, -0.19, +0.21 | 86 %, 89 %, 69 % | 8.31 |

In this mix the review as built also passes before the 24th discard: a typical miss of 4.02,
78 % within 5 and an offset of -1.91, just inside the 2 allowed. Its middle fails the 70 %
(62 %) and its late stage fails (11.83; 44 %). Design A is still closer in every stage, and the
built late reading still spaces the late moves better (78 % of gaps to the best move within 5
against 69 %). As a ranking, design A scores what the built review scores: section 13's share
over every move is 0.771 and 0.797 on its two runs against Task 60's 0.795 (early 0.992 and
0.961 against 0.914, middle 0.843 and 0.862 against 0.845, late 0.531 and 0.605 against 0.649).

*Where the late miss sits* (held-out half). With every position once, position 53 holds 48 % of
the late squared miss, 654 10 % and 597 8 %. Without the first, the first two and all three the
typical miss is 8.50, 7.73 and 7.06. In the benchmark's own mix they hold 25 %, 22 % and 16 %;
without position 53 the miss is 9.05, without the three 6.70 with 50.7 % within 5. Position 53
is section 13's: the key values the first choice, 七筒, at -124, because in about half of its
guessed layouts a hand at the cap takes the seat's discard. Design A reads +19 and -1 on its
two runs, so model i's guessed hands seldom hold that hand. In position 654 the key puts every
move between -10 and -17, and design A reads 17 points lower on average.

*The two keys as judges.* Design A judged by the key of 16 December, same half, the benchmark's
own mix: 2.81, 5.34 and 10.91 by stage and 5.67 over all (the final plan key: 3.30, 5.16, 10.44
and 5.61). By that key 76.7 %, 67.1 % and 48.3 % of the figures are within 5, so the middle
fails the 70 % there: the middle's verdict hangs on the key and is not firm either way. The two
keys' values differ by a root mean square of 2.4, 4.2 and 4.5 points a move by stage.

*Level and gaps on the final key* (held-out half, every position once): the typical miss splits
into a level part and a gaps part of 3.52 and 2.09 before the 24th discard, 5.98 and 3.72 in
the middle, and 8.99 and 7.50 late. Four figures in five are within 5.5, 8.0 and 11.3 points;
four gaps to the best move in five within 5.0, 5.4 and 7.5.

*Hard and sampled positions apart* (held-out half, final key). The hard positions are the
benchmark's heavy lists, which the key holds in full. Inside one kind the two counts agree.

| held-out half | positions | typical miss | figure within 5 | gap to the best move within 5 | offset |
|---|---:|---:|---:|---:|---:|
| hard, before the 24th | 16 | 4.61 | 70.8 % | 76.2 % | -0.05 |
| hard, 24th to 47th | 14 | 9.75 | 37.9 % | 59.2 % | -2.21 |
| hard, from the 48th | 23 | 13.44 | 48.7 % | 58.9 % | +2.56 |
| sampled, before the 24th | 10 | 3.16 | 80.0 % | 86.4 % | +0.69 |
| sampled, 24th to 47th | 19 | 4.56 | 74.5 % | 91.7 % | -0.02 |
| sampled, from the 48th | 19 | 9.42 | 45.3 % | 72.3 % | -0.45 |

On the sampled positions the two stages before the 48th discard pass every clause. Late they
have 45 % within 5, about what the hard ones have. The hard middle positions are where the
phone is far off: 38 % within 5 and a typical miss of 9.75. The review as built (Task 60, three
runs) on the same positions: hard 8.42, 14.84 and 14.17 with 43.5 %, 26.2 % and 32.7 % within 5
and offsets of -5.37, -2.23 and +1.80; sampled 3.37, 5.47 and 11.08 with 80.9 %, 65.4 % and
46.7 %.

**The key against itself (18 December).** The count "within 5 points of the key's middle"
carries the key's own noise as well as the phone's miss. A key file's two halves are separate
runs of the sampler (section 2), so the halves' disagreement shows that noise whole. Take a
and b, the halves' figures of a move. The key's own noise is the root of the mean of
(a - b) squared over 4. An exact figure would miss the key's middle by (a - b) / 2. A reading
with no bias and the phone's own sampling error would miss it by that plus the error. One more
run of the key's own method, the size of a half, would miss the middle by about 0.87 times
(a - b), and the true figure by a typical root of the mean of (a - b) squared over 2.
`experiments/evclose_margin.py` prints all four (`python/tests/test_evclose_margin.py`).

| figures within 5 of the key's middle, the benchmark's own mix | the key's own noise | an exact figure | no bias, the phone's sampling error | the key's own method again | design A |
|---|---:|---:|---:|---:|---:|
| all 204, before the 24th | 2.23 | 97.8 % | 96.5 % | 80.8 % | 78.4 % |
| all 204, 24th to 47th | 2.28 | 95.9 % | 89.3 % | 83.2 % | 74.1 % |
| all 204, from the 48th | 4.25 | 84.7 % | 73.5 % | 72.1 % | 54.4 % |
| held-out, before the 24th | 2.23 | 97.9 % | 96.6 % | 81.4 % | 79.3 % |
| held-out, 24th to 47th | 2.39 | 95.6 % | 88.6 % | 81.4 % | 71.7 % |
| held-out, from the 48th | 4.97 | 78.7 % | 66.5 % | 67.0 % | 46.0 % |

- **Late, the clause "70 % within 5" sits at the limit of this key at 128 layouts.** A reading
  with no bias and the phone's own sampling error would reach 67 % on the held-out half and
  74 % on all 204; an exact figure 79 % and 85 %. Design A has 46 % and 54 %: about 20 points
  under what its layouts allow. With every position once those figures are 65 % and 71 %, 79 %
  and 84 %, and 47 % and 54 %. On the held-out hard positions the key's own noise is 6.15 late
  and 3.65 in the middle (sampled: 4.59 and 2.25).
- **Before the 48th discard the count leaves room.** A reading with no bias would reach 97 %
  before the 24th discard and 89 % in the middle; design A has 78 to 79 % and 72 to 74 %. Its
  miss there is the shift of a position's level (above), not noise.
- **For size.** One more run of the key's own method misses the true figure by a typical 3.16,
  3.22 and 6.02 points in the three stages (all 204), design A by 3.37, 4.68 and 9.03. Nine
  misses in ten from the key's middle are within 6.4, 6.6 and 12.1 points for the key's own
  method and 6.7, 7.8 and 13.5 for design A. Early the phone is about as close to the key as
  the key's own method run again; late its usual miss is half as large again and its large
  misses are about the same.
- **Why the key is noisy late: the layouts of one run are alike** (section 3, check 5). The
  variance of a half's figure, read from the halves, is 4.6 times what its 128 layouts would
  give if they were unlike; before the 48th discard 1.2 and 1.4 times. The plan correction is
  not the cause: the key without it has the same late noise (4.75 against 4.68, every position
  once). More runs a position would lower it; none is queued.
- **The scores' play-out noise is understated late.** `evkey_score.py noise=` redraws the
  layouts inside each half (section 13), as if they were unlike. For a move's gap to the
  network's first choice, which the scores use, the variance read from the halves is 2.0 times
  the redraw's late (1.3 and 1.1 times before the 48th discard). So the late score's noise is
  about 1.4 times section 13's 0.026: an estimate from that ratio, not a rerun. The redraw
  does not bias the scores themselves.

**A range stated around each figure (18 December).** A figure can carry its own range. A phone
figure X is the mean of its 128 layouts' readings, and SE is the standard error of that mean.
The sampling error alone is far too narrow: the key's middle lies within 1.645 SE of X in 24 %,
45 % and 51 % of held-out moves, where a normal error would give 90 %. Most of the miss is the
hand guesses', which all the layouts share. So the stated range is

    X plus or minus 1.645 x sqrt((c x SE)^2 + tau^2)

with one pair (tau, c) a stage. The pair is fitted on the tuning half only, in the benchmark's
own mix: for each tau the c whose range holds the key's middle in 90 % of the tuning moves, and
of those pairs the one with the lowest interval score (the range's width plus 20 times what the
key's figure lies outside it). That gives tau 4.0 and c 1.38 before the 24th discard, 2.0 and
1.99 in the middle, 1.0 and 2.34 late. The held-out half then shows how often the range holds:

| stated range, held-out half | the key's middle inside where it says 50 % | 80 % | 90 % (positions drawn again) | 95 % | half-width at 90 %: quartile, median, quartile |
|---|---:|---:|---:|---:|---|
| before the 24th | 54.2 % | 81.9 % | 92.6 % (85.9-97.6) | 95.2 % | 6.7, 6.7, 6.9 |
| 24th to 47th | 42.6 % | 74.6 % | 86.9 % (81.1-92.3) | 92.9 % | 5.8, 6.8, 8.6 |
| from the 48th | 50.2 % | 81.6 % | 89.1 % (81.9-95.7) | 91.1 % | 11.0, 13.9, 16.8 |

The range holds the key's middle about as often as it says, a little less in the middle stage.
A figure before the 48th discard would read like "+12, give or take 7", and one after it like
"-12, give or take 14". With the same numbers the 90 % range holds the key's middle in 86.0 %,
84.5 % and 88.2 % of the hard positions' moves and in 93.2 %, 87.1 % and 89.4 % of the sampled
ones'. It is wider where the reading is less sure: in the middle its median half-width is 13.7
on the hard positions and 6.6 on the sampled ones. With every position counted once and the
numbers fitted for that count (4.0 and 1.61, 3.0 and 1.48, 0.0 and 2.37) the held-out half
gives 90.5 %, 83.5 % and 88.9 %. Against the key of 16 December, whose like judges the
never-used positions (below), the numbers above give 87.8 %, 83.9 % and 87.8 %.

Two cautions. Three forms of the rule were tried: a fixed width, a multiple of SE, and both
together (the form above, which contains the other two). All were fitted on the tuning half,
and all were read on the held-out half (83 to 92 % for the first two), so that half was not
read once. And the range is about the key's middle, whose own noise late is 4 to 5 points.
Whether the review shows late figures with such a range, or no late figures (the fallback of
the pass mark above), is the owner's call.
The owner ruled on 22 December: an EV never shows a margin (`docs/decisions.md`). The range
stays a measure of the figures and is no display. Section 17 reads the late stage again.

**The never-used positions (18 December, evening).** Both halves of the 204 key positions had
been read, the held-out half more than once. So 85 benchmark positions that no closeness work
had touched were drawn with a fixed seed from the ordinary positions without a key file: 15
before the 24th discard, 30 in the middle and 40 late; 32 of them are claim decisions. They
were keyed as on 16 December, with each stage's earlier settings, and have no plan key.
One late position cannot be keyed: with 5 tiles left in the wall no three hands fit together
(as in a trial on 15 December). The fixed design and the range's numbers were read on the
other 84 once, and nothing was changed from the result. Three things were written down
before any of their key figures was read:

- The old positions count as typical if the old sampled positions' figure, by the same key,
  lies inside the new positions' 90 % range (positions drawn again), for the typical miss, the
  figures within 5 and the range's cover at 90, in each stage. One of the nine outside is
  chance; three, or one far outside, is not.
- The range holds if it covers 80 % or more in every stage where it says 9 in 10.
- The pass mark is read on every position never used for tuning: the held-out half and these
  together, in the benchmark's own mix.

| never-used, keyed as on 16 December | positions (moves) | typical miss (90 % range) | within 5 (range) | gap to best within 5 | offset | no bias: within 5 | range's cover at 90 (range) |
|---|---|---|---|---|---:|---|---|
| before the 24th | 15 (145) | 4.53 (2.2-6.3) | 72.1 % (59.1-82.6) | 82.4 % | +0.73 | 86.8 % | 83.8 % (72.1-93.2) |
| 24th to 47th | 30 (213) | 4.88 (3.6-6.0) | 68.3 % (57.1-78.5) | 84.0 % | +1.32 | 87.8 % | 81.5 % (74.5-88.6) |
| from the 48th | 39 (193) | -4.19 (-11.1 to 7.0) | 57.8 % (47.8-66.3) | 70.7 % | +1.65 | 69.3 % | 92.0 % (87.0-95.9) |
| every stage, as the 756 ordinary positions | 84 | 4.19 (1.9-5.6) | 69.2 % (61.2-76.0) | 81.7 % | +1.05 | 85.3 % | |
| old sampled positions, same key (23, 36, 45) | 104 | 2.78, 4.52, 7.07 | 74.6, 70.3, 56.4 % | 74.6, 80.8, 78.8 % | +1.15, +0.21, -0.01 | 86.6, 86.4, 72.7 % | 86-88, 83-84, 88-89 % |

Eight of the nine comparisons fall inside. The ninth is the late typical miss: the old
positions' 7.07 lies a hair above the new range, on the side where the new positions look
better. So the old positions were typical, and the range holds (83.8 %, 81.5 % and 92.0 %).
"No bias" is a reading with no bias and the phone's own sampling error, as above; the old
positions' cover is that of their two halves.

The late typical miss is negative. That means it cannot be measured here, not that the phone
is exact. The measure is the squared distance to the key's middle less the key's own noise.
The phone sits 8.3 points from the key's middle, as on the old sampled positions, but the
key's own noise is 9.3 against 4.4. One position holds that noise. Position 212 is a claim
decision with 79 discards made and ten tiles left in the wall: one half of the key reads its
three moves at +113 to +129, the other at -3 to -4, and the phone at +67 to +91. Without it
the typical miss is 5.80 and the key's noise 5.40. The draw also took 8 of the 9 positions
with 70 or more discards among the 85 without a key; the key's 45 sampled late positions hold
one. There few sets of three hands fit the tiles left, and the key's sampler is at its
weakest. On the 32 positions with fewer than 70 discards the typical miss is 5.64, with
58.7 % of figures within 5 and a cover of 91.9 %. Weighted back to the stage's share of very
late positions (10 of its 130 ordinary ones) the figures are 3.48, 58.3 % and 91.9 %. The
share within 5 hardly depends on the treatment (57.8 to 58.7 %).

Every position never used for tuning, in the benchmark's own mix, by the key of 16 December
or its like (the held-out half's hard and sampled positions, and the never-used ones):

| | positions: hard + sampled + never-used | typical miss (90 % range) | within 5 (range) | gap to best within 5 | offset |
|---|---|---|---|---|---:|
| before the 24th | 16 + 10 + 15 | 3.87 (2.6-5.0) | 73.7 % (65.7-80.9) | 74.7 % | +0.70 |
| 24th to 47th | 14 + 19 + 30 | 5.43 (4.5-6.3) | 66.6 % (59.4-73.6) | 81.5 % | +0.49 |
| from the 48th | 23 + 19 + 39 | 9.35 (1.6-14.3) | 52.1 % (45.5-58.7) | 67.6 % | +1.67 |
| every stage | 185 | 5.50 (4.0-6.9) | 68.1 % (63.2-72.7) | 76.1 % | +0.76 |

Against the pass mark: the typical miss is under 8 overall and under 10 in every stage (late
by the middle estimate only), and no offset is over 2. The share within 5 is 68 % overall,
just under the 70 % line, which lies inside its range. By stage it is 74 %, 67 % and 52 %.
This key judges the share a little harder than the plan key does: it is noisier and has no
plan correction. On the held-out half alone the share is 69.0 % by this key and 71.5 % by the
plan key. A plan key for the never-used positions was not made: it was to be made only if
they disagreed with the old ones before the 48th discard.

**Phone time.** Work counts times unit costs (0.76 ms a small-network call, 3.7 ms a value
read, both batched; not measured in the app): the plain readings cost 23.5, 26.2 and 14.2 phone
thread-seconds a decision in the three stages, the pass 4.0 and 3.0 more before the 48th
discard. A hand of about 8, 8.5 and 6.5 such decisions costs about 561; drawing the hand guesses
adds about 46 (23 to 69: an estimate from the model's size, not a count). That is about 606
(583 to 630) of the 618 thread-seconds a hand has spare (section 6): it fits at the middle
estimate and not at the top one.

**Limits.**

- The late verdict cannot be firm with these positions. Drawing the 42 held-out late positions
  again moves the typical miss between 7.3 and 16.2; drawing the layouts again, only between
  10.8 and 12.5. One position (53) holds 48 % of the held-out late squared miss with every
  position once and 25 % in the benchmark's own mix. More play-outs would not settle it; about
  four times the positions would halve the range. The 39 never-used late positions do not
  settle it either: on them the key's own noise is larger than the phone's distance to the
  key's middle.
- The late miss is the hand guesses (sections 6 and 12). Readiness and the danger of the
  player's own tiles explain about a tenth of it; the key's sharp beliefs come from pricing
  claims and passes of all three hands jointly over the whole hand.
- On the tuning half the pass's gain is one position; the held-out half shows it spread. Both
  halves have now been read, so a further change to the pass needs new positions to judge it.
- A claim decision gets no pass (the phone has no discard to plan from there; the key planned
  with every tile held).
- The 70 % within 5 fails on the level of a position (above). The key's own noise leaves room
  before the 48th discard and none late ("The key against itself"): a reading with no bias and
  the phone's sampling error would be within 5 of the key's middle in 89 % of the held-out
  middle moves and in 67 % of the late ones. A quieter late key needs more runs a position.
- The stated range's numbers come from 103 positions and were checked on 101. Late its 89.1 %
  could be 82 to 96 % with other positions, and three forms of the rule were read on the
  held-out half. The range is about the key's middle, the key's own noise included.
- All 204 key positions have now been read for closeness, the held-out half more than once
  (two keys, two counts, three forms of the range), and 84 never-used positions once. A
  changed design or a changed range needs new positions again.
- The never-used positions are few, all of the sampled kind, and judged by a key without
  the plan correction. A stage's share within 5 moves about ten points either way with other
  positions. The draw is heavy in very late positions and in claim decisions (22 of its 40
  late positions; the stage's ordinary positions have 41 in 130).
- Near the end of the wall the key itself fails: its two halves are about 120 points apart
  at position 212 (ten tiles left), and at position 513 (five left) it finds no three hands
  that fit. A typical miss over such positions says little; the share within 5 is steadier.

**How to run it.**

    evgrid net=<main net> belief=<belief net> positions=<positions.jsonl> out=<plan grid dir>
        depths=8,12,24 layouts=64 net_layouts=64 net_full=0 net_belief=1 walks=none
        layouts_dir=<model i's layouts> read_layouts=64 play_net=<small net> play_own=0
        plans_file=<plans.json> plan_layouts=64
    python experiments/evclose_plan_pass.py plan=<plan grid dir> key=<plan key dir>/plan
        early=<stored grids> middle=<stored grids> part=held_out
        gains=d8 tops=1 nps=32 guards=2.5 modes=same
    python experiments/evclose_margin.py key=<plan key dir>/plan
        plan=<plan grid dir>,<plan grid dir> early=<stored grids> middle=<stored grids>
        late=<stored late grids> [mix=once] [kind=hard|sampled]
    python experiments/evclose_margin.py key=<never-used key dir> plan=<plan grid dir>
        early=<stored grids> middle=<stored grids> late=<stored late grids>
        ids=<picked ids.json> [mix=once]

`plans.json` maps a position's id to its plan tiles (tile kinds 0 to 33), here the two best
discards of the stored plain reading's first 128 layouts. The runs of this section are in
`runs/evgap/key/` (`grid-hgi-all-rest-s64`, `grid-hgi-all-late-s64`, `grid-hgi-plan-tuning`,
`grid-hgi-plan-heldout`; for the never-used positions `m0-more`, `more-ids.json`,
`grid-hgi-more-rest-s64`, `grid-hgi-more-late-s64` and `grid-hgi-plan-more`; not in git).

`evclose_margin.py` prints the key against itself, design A against the key and the stated
range. Without `numbers=` it fits the range's numbers on the tuning half; `ids=<file>` reads
positions outside the split with the numbers as given.

## 16. Who should decide: the network's first choice or the highest EV (22 December)

The owner asked (21 December) about "the feasibility of using the model to predict the EV and
therefore to make decisions directly instead of just the decision directly". Today the hint
and the review name the network's first choice as the best move and show the EV figures
beside it (plan Task 55), and the app's expert bot decides by EV between the network's two
best moves (`k2-n64-fast-full`, plan Task 39). This section asks the stored results what an
EV figure would do if it named the move among all legal moves. No new run: the key files,
section 15's stored phone readings and the built reviews' stored rows. The deciders, the
measures and the margin's grid were written down before any figure was computed.

**How a decider is judged.** A decider names one move a position. Its gain is the key's
figure for that move less the key's figure for the network's first choice, in points a
decision, on the middle of the key's two halves. The pick is made without the key, so the
key's noise does not bias the gain. The 90 % range draws the positions again within their
stage and their part of the benchmark (hard, sampled). Positions count in the benchmark's
own mix. The phone's EV gives two picks a position, one a block of 128 layouts.

**The table.** The 204 key positions, judged by the plan key:

| who decides | names the key's best move | names the first choice | where it differs, the key prefers its move | gain over the first choice (90 % range) |
|---|---|---|---|---|
| the network's first choice | 33.9 % | 100 % | - | 0 |
| the phone's EV (design A of section 15) | 31.2 % | 35.3 % | 45.4 % | -0.05 (-0.33 to +0.23) |
| the phone's EV, only when it leads by 1 standard error | 38.5 % | 68.3 % | 58.3 % | +0.18 (-0.02 to +0.37) |
| the same guesses, 4 discards then the value estimate | 32.5 % | 34.9 % | 46.4 % | -0.08 (-0.32 to +0.17) |
| the same guesses, 12 discards then the value estimate | 34.4 % | 36.3 % | 48.2 % | +0.10 (-0.21 to +0.41) |
| the same guesses, played to the end | 27.7 % | 30.8 % | 35.9 % | -0.50 (-0.75 to -0.27) |
| today's review (Task 55, quick play-outs to the end) | 29.9 % | 31.6 % | 41.2 % | -0.35 (-0.68 to -0.01) |
| the review with the 4-discard reading (Task 57) | 29.1 % | 32.4 % | 42.6 % | -0.40 (-0.82 to -0.04) |
| the review as Task 60 (three runs) | 32.9 % | 36.1 % | 45.5 % | -0.05 (-0.31 to +0.24) |
| the review's own best move before Task 55 | 29.7 % | 62.9 % | 42.3 % | -0.14 (-0.32 to +0.04) |

By stage, the same positions and key (gain over the first choice):

| who decides | before the 24th | 24th to 47th | from the 48th |
|---|---|---|---|
| the phone's EV | +0.11 (-0.38 to +0.58) | -0.11 (-0.51 to +0.31) | -0.28 (-0.85 to +0.34) |
| the phone's EV with the margin | +0.31 (-0.03 to +0.70) | +0.14 (-0.12 to +0.39) | -0.03 (-0.42 to +0.38) |
| 4 discards then the value estimate | -0.13 (-0.50 to +0.25) | -0.05 (-0.50 to +0.39) | -0.05 (-0.56 to +0.45) |
| 12 discards then the value estimate | +0.10 (-0.37 to +0.58) | +0.17 (-0.39 to +0.71) | -0.01 (-0.47 to +0.49) |
| played to the end | -0.73 (-1.09 to -0.37) | -0.36 (-0.75 to +0.00) | -0.28 (-0.83 to +0.33) |
| today's review (Task 55) | -0.43 (-1.03 to +0.20) | -0.09 (-0.57 to +0.38) | -0.67 (-1.23 to -0.12) |
| the review with the 4-discard reading | -0.19 (-0.62 to +0.25) | -0.42 (-1.28 to +0.33) | -0.81 (-1.50 to -0.17) |
| the review as Task 60 | -0.19 (-0.63 to +0.23) | -0.12 (-0.55 to +0.32) | +0.35 (-0.14 to +0.89) |
| the review's own best move before Task 55 | +0.01 (-0.19 to +0.21) | -0.07 (-0.42 to +0.28) | -0.58 (-0.99 to -0.21) |
| one half of the key decides, the other scores it | -1.09 | +0.27 | +0.98 |
| the first choice under the key's best move: between | -1.09 and 1.53 | 0.27 and 1.70 | 0.98 and 2.31 |

Other positions and the first key (every stage, gain over the first choice):

| positions, key | the phone's EV | with the margin | played to the end | the review's own best move before Task 55 |
|---|---|---|---|---|
| held-out half (101), plan key | +0.03 (-0.39 to +0.45) | +0.24 (-0.05 to +0.59) | -0.37 (-0.70 to -0.04) | -0.09 (-0.33 to +0.14) |
| tuning half (103), plan key | -0.14 (-0.52 to +0.25) | +0.12 (-0.14 to +0.38) | -0.62 (-0.96 to -0.28) | -0.18 (-0.46 to +0.12) |
| all 204, first key | +0.59 (+0.15 to +1.01) | +0.57 (+0.24 to +0.89) | -0.15 (-0.65 to +0.31) | -0.15 (-0.51 to +0.16) |
| 84 never-used positions, first key | +0.23 (-0.46 to +1.06) | +0.53 (+0.02 to +1.23) | -0.70 (-1.25 to -0.13) | +0.34 (-0.36 to +1.11) |

On the same 204 positions the first key puts the phone's EV 0.6 points a decision higher
than the plan key does. The phone's reading and the first key both play a move out with a
network's own next discard, the habit section 13 took out of the key, and a decider that
shares the judge's habit is credited for it. The plan key is the fairer judge, and the
never-used positions have none.

**The margin.** The phone's EV leaves the first choice only when its top move leads the
first choice by z standard errors of the lead, paired over the same layouts. On the tuning
half (plan key) the gain reads -0.135 at z 0, -0.014 at 0.5, +0.116 at 1, +0.111 at 1.5,
+0.078 at 2, +0.059 at 2.5, +0.089 at 3 and 0 at 4: z = 1 was kept. On the held-out half the
rule then leaves the first choice in 29 % of positions, the key prefers its move in 65 % of
those, and the gain is +0.24 (-0.05 to +0.59). Over every stage the rule reads positive on
each set of positions, but on the plan key each range holds zero, and late it reads -0.03:
promising, not established.

**What the key can tell.**

- The key's own halves name the same best move in 18.7 %, 33.8 % and 45.3 % of positions by
  stage (10.5, 8.8 and 6.5 legal moves a position). Both halves name the first choice in
  9.4 %, 18.5 % and 25.4 %; neither does in 63.9 %, 53.8 % and 46.1 %. "The key's best move"
  is soft, so the gain over the first choice is the measure to read, not the share of best
  moves.
- One half of the key as the decider, scored by the other half, is 1.09 points a decision
  worse than the first choice before the 24th discard, 0.27 better in the middle and 0.98
  better late (first key: -0.50, +0.67, +1.09; never-used positions: -0.83, -0.20, +1.34).
  Early the good moves differ by less than a half's noise, and the network's choice is as
  good a pick as a key half that costs many times a phone's budget. Late there is room:
  about one point a decision.
- The room is in late discards. With claim decisions (pass is legal) apart, a key half gains
  1.19 over the first choice in the 72 late discard decisions and loses 0.30 in the 13 late
  claim decisions; on the never-used positions it gains 1.95 in 18 late discards and 0.81 in
  21 late claims. The phone's EV does not take it: -0.33 (-0.99 to +0.34) on the late
  discards. Late is where its hand guesses are furthest from the key's (section 15).
- These positions resolve about 0.3 points a decision. The matches of plan Task 39 (10,000
  hands, one seat against three copies of the raw network) put a search that decides between
  the network's best two or three moves 0.8 to 1.3 points a hand ahead of the first choice,
  which is under a tenth of a point a decision; lists of five and eight moves gained nothing
  more. The key can show or rule out a large effect only. A small one needs matches.

**Reading.**

1. Deciding by EV is feasible, and the app already does it in a narrow form: the expert bot
   chooses between the network's two best moves by play-outs, and matches show a small gain.
2. Among all legal moves the phone's EV decides no better than the network's first choice
   (-0.05, with a range of about a third of a point either way). The two name different moves
   in 65 % of positions, and the key sides with the EV in 45 % of those. A figure that misses
   the key by a typical 4 to 9 points (section 15) cannot order moves that lie 1 or 2 points
   apart.
3. Play-outs to the end make the worst decider: -0.50 on the phone's guesses, most before the
   24th discard (-0.73), and -0.35 for today's review. The play-out player's later moves
   carry into the figure, as in section 13. Readings that end in the network's value
   estimate tie with the first choice.
4. Nothing here supports naming a move above the network's first choice in the hint or the
   review. Where the review's own best move differed from it before Task 55 (37 % of these
   positions), the key prefers the first choice late by 0.58 points a decision (-0.99 to
   -0.21) and sees no difference earlier. Task 39's matches found the steady search behind
   the review (`k3-n64-fast-d4`) 0.88 points a hand ahead of the raw network (+0.03 to
   +1.77), a few hundredths of a point a decision: at the top edge of this table's range
   (-0.32 to +0.04). Both say the difference is small.
5. The margin is the one variant worth a real test, and only matches can give it. The
   phone's reading is not built into the match program. With a spread of 16 points a wall
   between paired tables (Task 39's sizing), 500 walls (2,000 hands) resolve about 1.4
   points a hand.

**Limits.**

- The key plays every later move with the network (the plan key puts the seat's next discard
  right, nothing after it). A decider is judged by what the network then makes of its move.
- 204 positions on the plan key and 84 more on the first key only. A gain under about 0.3
  points a decision cannot be seen; the ranges say how far each reading can be off.
- The margin's z was chosen on the tuning half among eight values. The held-out half was
  read once; the rows over all 204 positions include the tuning half.
- Positions count as in the benchmark (354, 332 and 170 positions by stage), not as often
  as a game meets them. Counted once each the rows read: the phone's EV +0.03 (-0.23 to
  +0.28), with the margin +0.18 (+0.01 to +0.36), played to the end -0.32 (-0.62 to -0.05),
  the review's own best move before Task 55 -0.40 (-0.73 to -0.11).
- The reviews' rows are the stored ones of 13 to 17 December (`runs/evgap/`, not in git).

**How to run it.**

    python experiments/evclose_pick.py key=<plan key dir>/plan
        plan=<plan grid dir>,<plan grid dir> early=<stored grids> middle=<stored grids>
        late=<stored late grids> reads=d4,d12,d24,full [mix=once] [kind=discard|claim]
        "figures=<name>=<review rows.jsonl>:<field>[+<rows.jsonl>:<field>][;<name>=...]"
        "moves=<name>=<review rows.jsonl>:best"
    python experiments/evclose_pick.py key=<never-used key dir> plan=<plan grid dir>
        early=<stored grids> middle=<stored grids> late=<stored late grids>
        ids=<picked ids.json>

The grids and keys are section 15's. The reviews' rows: `t55-review.jsonl` (field `full`),
`t57-review.jsonl` (`d4`), `t60/t60-s1.jsonl` to `t60-s3.jsonl` (`d4`), and `review.jsonl`
of 13 December for the review's own best move before Task 55 (`best`). Without `z=` the
margin is fitted on the tuning half; with `ids=` nothing is fitted.

## 17. The late stage read again with a quieter key (23 December)

Section 15 left the late verdict open: on the never-used late positions the key's two halves
disagreed by more than the phone missed. So the late positions were keyed again with other
seeds (`evkey ... seed=2`, then `seed=3`). A seed feeds every random stream of a run, so each
run gives two more halves that share nothing with the first two. Nothing about the phone's
reading was changed or chosen here: design A, its stored figures and the pass mark are section
15's, and the measures were written down before the runs ended (queue jobs 2420 to 2423, 65
thread-hours).

**The halves.** The 45 old sampled late positions and 38 never-used ones now have six halves
each, the 40 hard ones four. Two never-used positions near the end of the wall stay out.
Position 513 never found three hands that fit. Position 212 found them with the first seed only:
its two halves are the ones that stood 120 points apart in section 15.

**A file's two halves are as unlike as two seeds.** The squared difference of a move's figure
between halves of different files is 0.90 times that between the two halves of one file (90 %
range 0.81 to 1.05; never-used 0.80, old sampled 0.86, hard 1.04). So the two halves of a key
file share no error, and the two-half measures of sections 13 to 16 were not biased by one.

**Measures with several halves.** Take a move's H halves, their mean M and their variance s².
The typical miss is the root of the mean of (X - M)² - s² / H. That equals the mean over pairs
of halves of (X - A)(X - B), which is section 15's measure when H is 2: the key's own noise
drops out. "Within 5" counts the figures within 5 points of M. "No bias" is a reading with no
bias and the phone's own sampling error; M's own error is drawn as a balanced contrast of the
halves (half of them added, half taken away, over H), which has the variance of M's error.
Ranges draw the positions again within their kind (hard, sampled, never-used).
`experiments/evclose_halves.py` prints all of it (`python/tests/test_evclose_halves.py`).

**Design A late, on every position never used for tuning.** These are the held-out half's 23
hard and 19 sampled positions and the 38 never-used ones. They count in the benchmark's own
mix, which the owner named as the count on 23 December (the mix of positions seen in play).

| halves used | the key's own noise: a half, the middle | typical miss (90 % range) | figures within 5 (range) | no bias: within 5 | gap to the best move within 5 | offset (range) |
|---|---|---|---|---:|---:|---|
| the first seed's two (section 15's measure) | 8.11, 5.73 | 10.45 (6.2-14.9) | 52.4 % (46.1-58.8) | 65.3 % | 67.8 % | +1.54 (-0.12 to +3.34) |
| two seeds' four | 8.66, 4.33 | 9.14 (5.6-12.7) | 60.3 % (53.7-66.1) | 71.5 % | 70.6 % | +1.51 (+0.08 to +2.96) |
| every half (four on the hard positions, six on the others) | 8.55, 3.71 | 9.33 (6.0-12.9) | 61.8 % (55.6-67.5) | 73.0 % | 70.6 % | +1.73 (+0.33 to +3.20) |

With position 212 in, the first row is section 15's to the digit (9.35, 52.1 %, 67.6 %, +1.67).
The typical miss does not move, since it never carried the key's noise; its range was 1.6 to
14.3. The share within 5 rises by ten points as the key's middle gets quieter: about a fifth of
the figures that looked more than 5 points off were off by the key's noise.

By kind of position, with every half:

| late, every half | positions: hard + sampled + never-used | typical miss (90 % range) | figures within 5 (range) | no bias: within 5 | gap to the best move within 5 | offset |
|---|---|---|---|---:|---:|---:|
| never used for tuning | 23 + 19 + 38 | 9.33 (6.0-12.9) | 61.8 % (55.6-67.5) | 73.0 % | 70.6 % | +1.73 |
| every keyed late position | 40 + 45 + 38 | 8.63 (6.4-11.0) | 62.1 % (56.5-67.1) | 76.5 % | 74.5 % | +1.44 |
| the hard positions | 40 | 13.01 (7.6-18.5) | 50.9 % (43.0-58.5) | 68.2 % | 62.7 % | +2.72 |
| the others | 45 + 38 | 6.30 (5.1-7.6) | 66.1 % (59.5-72.6) | 79.6 % | 78.8 % | +0.97 |
| the old sampled positions | 45 | 6.73 (5.1-8.1) | 63.8 % (54.4-73.1) | 81.0 % | 81.9 % | +0.42 |
| the never-used positions | 38 | 5.58 (3.3-7.3) | 69.7 % (60.7-77.4) | 77.3 % | 73.9 % | +1.81 |
| discards, every position | 36 + 36 + 18 | 8.34 (6.2-10.4) | 63.0 % (57.5-69.0) | 77.3 % | 74.3 % | +1.19 |
| claims, every position | 4 + 9 + 20 | 6.13 (4.6-7.6) | 58.0 % (49.4-65.9) | 70.5 % | 82.1 % | +1.93 |
| never used for tuning, each position once | 80 | 9.80 (6.1-14.0) | 61.1 % (54.9-66.8) | 72.4 % | 69.7 % | +1.87 |

**Against a key with no noise at all.** Take the middle of k of a position's halves, for every
subset of k, and count the phone's figures within 5 of it. On the never-tuned positions the
share is 50.5 %, 55.5 %, 57.5 % and 59.3 % for k = 1 to 4. On the positions that are not hard
it is 56.0, 60.2, 62.2, 63.6, 64.5 and 66.1 % for k = 1 to 6. Against 1 / k the shares lie near
a line. Carried to zero, the line gives 62.6 % for the never-tuned positions (56.3 to 68.6) and
a curve 65.3 % (58.2 to 71.9); 3 % and 13 % of the redraws reach 70 %. The positions that are
not hard come to 66.7 % and 69.4 %, the hard ones to 51.8 % and 53.0 %. The phone's own sampling
error alone would leave 83 to 85 % within 5. So the late miss is neither the key's noise nor
the phone's play-out noise. It is the hand guesses, as in sections 6, 12 and 15.

**One run of the key's own method, like for like.** Judge one half of the key, and the phone's
figure, each against the middle of the position's other halves:

| late | within 5 of the other halves' middle: a key half | the phone | typical miss from the true figure: a key half | a key file (two halves) | the phone |
|---|---:|---:|---:|---:|---:|
| never used for tuning | 62.5 % | 59.5 % | 8.55 | 6.04 | 9.33 |
| every keyed late position | 65.4 % | 60.2 % | 7.61 | 5.38 | 8.63 |
| the positions that are not hard | 67.8 % | 64.5 % | 7.51 | 5.31 | 6.30 |
| the hard positions | 58.7 % | 48.4 % | 7.85 | 5.55 | 13.01 |

A half is one run of the key's sampler on 128 layouts, at many times a phone's budget (section
6). On the positions that are not hard the phone's figure is as close to the true figure as one
such run: 6.3 against 7.5, and 64.5 % against 67.8 % within 5. On the hard positions it is far
off: 13.0 against 7.9. One run of the key's own method does not reach 70 % within 5 either.
Late its layouts are alike (a half's variance is about four times what unlike layouts would
give), so the clause asks of the phone what one run of the key's sampler does not deliver.

**Where the miss sits.** Position 53 (hard, held-out, 63 discards) holds 47 % of the
never-tuned squared miss and 31 % of every late position's. Its four halves agree: a half's
noise there is 20.8 points, and the phone stands 69.8 from their middle. So the key's low value
for that seat's moves (section 13) is not noise. Without position 53 the never-tuned figures
are 6.81, 62.3 % and +1.22; without the five largest positions 5.45, 66.8 % and +0.83. The
share within 5 hardly depends on them. The key itself is noisiest at positions 46 and 51 and
near the end of the wall: those two hold 15 % and 9 % of the squared noise of all 123 positions,
and 8 of the 123 have 70 or more discards.

**Against the pass mark** (late; positions never used for tuning; the benchmark's own mix). The
typical miss is 9.33 against 10 and the offset +1.73 against 2. Both are inside at the middle
estimate and outside at the top of their ranges (12.9 and +3.20). The share within 5 is 61.8 %
against 70 %, and 63 to 65 % against a key with no noise. Late fails that clause, and the
key's noise is not the reason. Under the fallback adopted with the mark, the review shows no
EV figures from the 48th discard. The owner ruled on 22 December that an EV never shows a
margin (`docs/decisions.md`), so section 15's stated range is a measure of the figures and no
display. Against the quieter middle it holds 92 % of the late figures where it says 9 in 10.

Every stage together, same positions and mix, late on every half: a typical miss of 5.50 (4.5
to 6.6) against 8, 69.5 % of figures within 5 (64.5 to 74.1) and an offset of +0.77. Before
the 24th discard and in the middle the rows are section 15's (3.87 and 73.7 %; 5.43 and
66.6 % by this key, which has no plan correction).

**The plan key, and a second one.** On the 85 old late positions the two keys judge design A
alike: 9.03 and 54.4 % by the plan key, 9.37 and 54.7 % by the first key's first seed, 8.71
and 60.6 % by all its halves. A plan key on the new seeds would cost about 85 thread-hours
and would not change this verdict. It was not queued.

**Who should decide, late** (section 16's question on these halves: the first key, every
keyed late position, the benchmark's own mix; gain over the network's first choice in points a
decision):

| decider | every position (90 % range) | discards | claims |
|---|---|---|---|
| the phone's EV, scored on the middle of every half | +0.29 (-0.13 to +0.74) | +0.07 (-0.34 to +0.49) | +0.67 (-0.43 to +1.96) |
| every half but one decides, the last one scores | +1.24 (+0.49 to +2.17) | +1.25 (+0.52 to +2.14) | +0.73 (-0.41 to +2.10) |
| the middle's own best move (reads high) | +1.98 | +2.05 | +1.47 |

The first key credits the phone's EV for a habit the two share (section 16: 0.6 points over
every stage), so +0.29 is no evidence for it. The room section 16 found holds on three times
the halves. A decider with the key's beliefs would gain at least about 1.2 points a late
decision over the network's first choice, and it is in the discards. The phone's EV takes none
of it there.

**Reading.**

1. The late verdict no longer hangs on the key's noise. Design A's late figures miss the
   clause "70 % within 5" by about eight points, and by five to seven against a key with no
   noise. Under the adopted fallback the review shows no EV figures from the 48th discard.
2. The miss is the hand guesses on a minority of positions: the hard ones (40 of the
   benchmark's 170 late positions) and a few others. On the rest the phone is as close as one
   run of the key's own sampler.
3. More runs of the key cannot change this. A sharper belief about the hidden hands late can.
   The next test is a model trained to state each move's EV from the public facts (approved
   by the owner on 22 December); its late figures will be judged on these halves.

**Limits.**

- The first key has no plan correction. Late it judges like the plan key on the old positions;
  the never-used positions have no plan key.
- The hard positions have four halves and the others six. "A key with no noise" is a line or a
  curve through four or six shares, not a measurement, and its range is that of drawing the
  positions again.
- Two positions near the end of the wall cannot be keyed and are out. The key is weakest there.
- Positions count as in the benchmark (40 hard and 130 others late), which stands here for the
  mix seen in play. How often a game meets each kind was not measured.
- The never-used positions have now been read twice for late closeness (18 and 23 December)
  and were never tuned on. A changed late design still needs positions it was not chosen on.

**How to run it.**

    evkey cmd=run ... seed=2                (section 8's run again; two more halves a position)
    python experiments/evclose_halves.py keys=<key dir>,<seed 2 dir>,<seed 3 dir>
        grid=<stored late grids> new_keys=<never-used key dir>,<seed 2 dir>,<seed 3 dir>
        new_grid=<stored late grids> ids=<picked ids.json> [mix=once] [min_halves=4]

The runs are in `runs/evgap/key/` (`m0-bench`, `m0-late-s2`, `m0-late-s3`, `m0-more`,
`m0-more-s2`, `m0-more-s3`; the grids are section 15's; not in git).
