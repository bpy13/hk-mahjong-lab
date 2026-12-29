# Names

Plain names for questions, cards and notes. One entry per thing: the plain name, one line on what it
does, then `_Avoid_:` the code names not to use when talking to the owner. A plain name you coin goes
here in the same commit.

**The app search**: the app's one search, used by the expert bot, hints, reviews and grades; it prices the top two moves on 64 play-outs.
_Avoid_: `k2-n64-fast-full`, k2-n64

**The steady search**: the earlier, slower search the grade lines were first set on (three moves, 64 play-outs, the distilled value).
_Avoid_: `k3-n64-fast-d4`, stable search, fast search

**The analysis search**: the stronger search for analysis, three moves on 128 play-outs (about 0.8 s a decision on a phone).
_Avoid_: `k3-n128-fast-full`, k3-n128

**The three-stage bot**: the hand-written bot that the other bots are measured against.
_Avoid_: `stage`, plain stage

**The defence bot**: the three-stage bot that will not throw a tile the hand reading says an opponent may win on (1 % threshold).
_Avoid_: `stage-safe:t=1`, the 1 % bot

**The self-play network**: the network trained by playing against itself; the app keeps hour 72.
_Avoid_: `net`, `net-h24`, the `oracle` network

**The hand reading**: the network that guesses what the opponents hold and whether they are one tile from winning.
_Avoid_: belief network, `belief-order.mjnn`, the reading

**The cheating test bot**: a test-only bot that sees the true hands, to measure what perfect defence would be worth.
_Avoid_: `stage-oracle`

**The draw-luck page**: the page that shows, for each draw, how good the tile was against the tiles it could have been.
_Avoid_: value head, policy ranking, Spearman

**The grade lines**: the point losses at which a move's grade word changes.
_Avoid_: (e) lines, thresholds

**The review sum**: the review's second way to price moves (Task 51): the network's liking, a short look-ahead and play-outs to the end, added with fitted weights.
_Avoid_: `review`, `review-no-value`, evgrid sum

**The answer key**: the lab's slow, careful estimate of what every move is worth; it judges the faster readings and never runs in the app.
_Avoid_: `m0`, evkey

**The whole-hand form**: a slower review a phone could run, not in the app: from the 24th discard on it guesses the hidden hands, carries the guesses to the seat's next decision and plays each guessed deal to the end.
_Avoid_: `evform`, the routine, passes and layouts
