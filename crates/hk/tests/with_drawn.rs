//! `State::with_drawn` (plan 2026-11-16 Task 40b): the same position with
//! another tile drawn, every tile still in play once.

use mahjong_games::Game;
use mahjong_hk::{RuleSet, State};
use mahjong_tiles::{Tile, TileCounts};
use rand::rngs::SmallRng;
use rand::SeedableRng;

/// Every playing tile in hands, melds, river and wall (bonus tiles skipped).
fn all_tiles(s: &State) -> TileCounts {
    let mut c = TileCounts::new();
    for p in 0..4 {
        for t in s.hand(p).tiles() {
            c.add(t);
        }
        for m in s.melds(p).iter() {
            for t in m.tiles() {
                c.add(t);
            }
        }
    }
    for (_, t, claimed) in s.river() {
        if !claimed {
            c.add(t);
        }
    }
    for &t in s.wall() {
        if !t.is_bonus() {
            c.add(t);
        }
    }
    c
}

#[test]
fn swaps_the_draw_and_keeps_every_tile_once() {
    let mut checked = 0;
    for seed in 0..20u64 {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let mut moves = 0;
        while !s.is_terminal() && moves < 200 {
            if let Some(drawn) = s.last_drawn() {
                let seat = s.current_player().unwrap();
                // What the mover could have drawn: the tiles hidden from them,
                // the real draw included.
                let mut unseen = s.unseen(seat);
                unseen.add(drawn);
                for alt in Tile::all_kinds().filter(|&t| unseen[t] > 0) {
                    let a = s.with_drawn(alt).expect("an unseen tile can be drawn");
                    assert_eq!(a.last_drawn(), Some(alt));
                    assert_eq!(a.current_player(), Some(seat));
                    let mut want = *s.hand(seat);
                    want.remove(drawn);
                    want.add(alt);
                    assert_eq!(*a.hand(seat), want);
                    assert_eq!(all_tiles(&a), all_tiles(&s));
                    assert_eq!(a.wall_remaining(), s.wall_remaining());
                    assert_eq!(a.river(), s.river());
                    checked += 1;
                }
                // A tile the mover has seen all four of cannot have been drawn.
                if let Some(gone) = Tile::all_kinds().find(|&t| unseen[t] == 0) {
                    assert!(s.with_drawn(gone).is_none());
                }
            } else {
                assert!(s.with_drawn(Tile::from_index(0)).is_none());
            }
            let legal = s.legal_actions_vec();
            s.apply(legal[(moves * 7) % legal.len()]);
            moves += 1;
        }
    }
    assert!(checked > 500, "{checked}");
}

#[test]
fn another_hand_keeps_every_tile_once() {
    let mut checked = 0;
    for seed in 0..20u64 {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let mut moves = 0;
        while !s.is_terminal() && moves < 40 {
            if s.phase_name() == "turn" {
                let seat = s.current_player().unwrap();
                // The mover's tiles and the hidden ones, from which a new hand is cut.
                let mut pool = s.unseen(seat);
                for t in s.hand(seat).tiles() {
                    pool.add(t);
                }
                let tiles = pool.tiles();
                let size = s.hand(seat).total();
                let start = (seed as usize * 13 + moves) % (tiles.len() - size);
                let hand = TileCounts::from_tiles(&tiles[start..start + size]);
                let drawn = s.last_drawn().map(|_| tiles[start]);
                let a = s.with_hand(hand, drawn).expect("a hand from the pool");
                assert_eq!(*a.hand(seat), hand);
                assert_eq!(a.last_drawn(), drawn);
                assert_eq!(all_tiles(&a), all_tiles(&s));
                assert_eq!(a.river(), s.river());
                // A hand of the wrong size, or a draw on a turn without one, is refused.
                let mut big = hand;
                big.add(tiles[0]);
                assert!(s.with_hand(big, drawn).is_none());
                let wrong = if drawn.is_some() {
                    None
                } else {
                    Some(tiles[start])
                };
                assert!(s.with_hand(hand, wrong).is_none());
                checked += 1;
            }
            let legal = s.legal_actions_vec();
            s.apply(legal[(moves * 5) % legal.len()]);
            moves += 1;
        }
    }
    assert!(checked > 100, "{checked}");
}
