"""Game-agnostic grading tools (plan phase 6): the Elo fit from multi-player games
(:mod:`mahjong.teach.grading.elo`), loss distributions per band (:mod:`.losses`), grade lines
and the trivial flag (:mod:`.lines`), APL and accuracy (:mod:`.accuracy`) and the
luck-removed rating from points won (:mod:`.rating`) and the chess-style rating (:mod:`.chess`).
The one game-specific module is :mod:`.luck` (Task 43: mahjong's luck terms from the engine and
the distilled value head). Nothing else here imports from the rest of
``mahjong``: the other games write the same file shapes and reuse this package as it is.
"""
