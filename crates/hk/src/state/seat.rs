//! A state built from what one seat has seen ([`State::from_seat`]).

use super::*;

/// What a seat about to decide knows of the hand (see [`State::from_seat`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeatSpec {
    /// The seat whose decision it is.
    pub seat: usize,
    /// Its concealed tiles, the tile just drawn included.
    pub hand: TileCounts,
    /// The tile it drew to start this turn; `None` if the turn began with the
    /// deal or a claim, and in a claim or rob window.
    pub last_drawn: Option<Tile>,
    /// Its own passed-win lock (§4.4).
    pub passed_wins: Vec<Tile>,
    /// Every seat's bonus tiles as bit masks ([`State::bonus`]).
    pub bonus: [u8; 4],
    /// Every action so far. Declarations in the window still open are not read:
    /// the seat may not know them.
    pub history: Vec<(usize, Action)>,
    /// For each discard, whether it came from the hand 入章 (§4.5).
    pub from_hand: Vec<bool>,
    /// Tiles left in the wall (bonus tiles included).
    pub wall_remaining: usize,
    /// In a claim window, the tile and who threw it; in a rob window, the kong's.
    pub window: Option<(Tile, usize)>,
}

impl State {
    /// The hand as the seat about to decide knows it. Unlike
    /// [`State::from_position`] it takes the actions, not the table, so the public
    /// log, the melds, the liabilities and the kong count are those of the real
    /// hand. The tiles the seat has not seen are dealt out in index order. Nothing
    /// should read them: [`State::redeal`] replaces them, and [`State::hidden_pool`]
    /// sorts them.
    ///
    /// One public thing is missing: when each bonus tile came. The log has them all
    /// at the deal, without their replacement draws.
    ///
    /// Returns an error, never panics, when the pieces do not fit together. The
    /// flower choice (§7.5.1) is not supported.
    pub fn from_seat(rules: RuleSet, p: &SeatSpec) -> Result<State, &'static str> {
        let me = p.seat;
        if me > 3 || p.history.iter().any(|h| h.0 > 3) || p.window.is_some_and(|w| w.1 > 3) {
            return Err("no such seat");
        }
        let mut s = State {
            rules,
            wall: Vec::new(),
            front: 0,
            back: 0,
            hands: [TileCounts::new(); 4],
            melds: [MeldList::EMPTY; 4],
            bonus: [0; 4],
            events: Vec::with_capacity(256),
            phase: Phase::Turn,
            current: me as u8,
            turn: me as u8,
            drew: true,
            last_drawn: p.last_drawn,
            drew_last_tile: false,
            kong_chain: 0,
            dealer_first_turn: true,
            discards: 0,
            window: None,
            liable: [None; 4],
            dragon_liable: 0,
            deal: None,
            flower_mid_draw: false,
            passed_wins: [0; 4],
            result: None,
        };
        for (seat, &mask) in p.bonus.iter().enumerate() {
            for t in Tile::all_bonus().filter(|&t| mask & bit(t) != 0) {
                s.record_bonus(seat, t);
            }
        }
        let mut from_hand = p.from_hand.iter();
        for (i, &(seat, action)) in p.history.iter().enumerate() {
            let rest = &p.history[i + 1..];
            // The window this action opened is still open: it is the decision itself.
            let open = p.window.is_some()
                && rest.iter().all(|&(_, a)| {
                    !matches!(
                        a,
                        Action::Discard(_) | Action::ConcealedKong(_) | Action::AddedKong(_)
                    )
                });
            s.replay_public(seat, action, rest, open, &mut from_hand)?;
            if open {
                break;
            }
        }
        if from_hand.next().is_some() {
            return Err("more river entries than discards");
        }
        s.passed_wins[me] = p
            .passed_wins
            .iter()
            .filter(|t| !t.is_bonus())
            .fold(0, |m, &t| m | kind_bit(t));

        // The tiles: what the seat has not seen goes to the other hands, then the wall.
        let mut unseen = Self::all_tiles(&rules);
        let mut seen = p.hand.tiles();
        for (melds, &mask) in s.melds.iter().zip(&p.bonus) {
            seen.extend(melds.iter().flat_map(|m| m.tiles()));
            seen.extend(Tile::all_bonus().filter(|&t| mask & bit(t) != 0));
        }
        seen.extend(s.river().iter().filter(|r| !r.2).map(|r| r.1));
        for t in seen {
            let i = unseen.iter().position(|&u| u == t);
            unseen.remove(i.ok_or("a tile appears too often")?);
        }
        let turn = p.window.is_none();
        for seat in 0..4 {
            let size = (13 + usize::from(turn && seat == me))
                .checked_sub(3 * s.melds[seat].len())
                .ok_or("too many melds")?;
            if seat == me {
                s.hands[me] = p.hand;
                if p.hand.total() != size {
                    return Err("the hand has the wrong size");
                }
            } else {
                // Bonus tiles sort last, so they stay in the wall.
                if unseen.len() < size || unseen[..size].iter().any(|t| t.is_bonus()) {
                    return Err("too few hidden tiles");
                }
                unseen.drain(..size).for_each(|t| s.hands[seat].add(t));
            }
        }
        if unseen.len() != p.wall_remaining {
            return Err("the wall does not balance");
        }
        s.back = unseen.len() as u8;
        s.wall = unseen;

        let Some((tile, from)) = p.window else {
            if s.current as usize != me {
                return Err("it is not the seat's turn");
            }
            if p.last_drawn.is_some_and(|t| t.is_bonus() || p.hand[t] == 0) {
                return Err("the tile drawn is not in the hand");
            }
            s.drew_last_tile = s.drew && p.wall_remaining == 0;
            return Ok(s);
        };
        let (phase, concealed_kong) = match s.events.last() {
            Some(&Event::Discard { seat, tile: t, .. }) if (seat as usize, t) == (from, tile) => {
                (Phase::Claim, false)
            }
            Some(&Event::ConcealedKong { seat, tile: t }) if (seat as usize, t) == (from, tile) => {
                (Phase::Rob, true)
            }
            Some(&Event::AddedKong { seat, tile: t }) if (seat as usize, t) == (from, tile) => {
                (Phase::Rob, false)
            }
            _ => return Err("the window is not on the last tile"),
        };
        s.last_drawn = None;
        s.phase = phase;
        s.window = Some(Window {
            tile,
            from: from as u8,
            pending: 1 << me,
            declared: [None; 4],
            concealed_kong,
        });
        s.current = me as u8;
        if !s.has_window_options(me) {
            return Err("the seat has nothing to declare");
        }
        Ok(s)
    }

    /// What everyone sees of `seat` doing `action`, for [`State::from_seat`]: the
    /// log, the melds, whose turn it is. `rest` is the history after it, `open`
    /// that its window has not closed.
    fn replay_public(
        &mut self,
        seat: usize,
        action: Action,
        rest: &[(usize, Action)],
        open: bool,
        from_hand: &mut std::slice::Iter<bool>,
    ) -> Result<(), &'static str> {
        let me = seat as u8;
        match action {
            Action::Discard(tile) if !tile.is_bonus() => {
                self.events.push(Event::Discard {
                    seat: me,
                    tile,
                    from_hand: *from_hand
                        .next()
                        .ok_or("fewer river entries than discards")?,
                });
                self.discards += 1;
                self.kong_chain = 0;
                self.drew = false;
                self.turn = me;
                if !open {
                    self.close_claims(seat, tile, rest)?;
                }
            }
            Action::ConcealedKong(tile) if !tile.is_bonus() => {
                if self.melds[seat].len() == 4 {
                    return Err("too many melds");
                }
                self.melds[seat].push(Meld::concealed_kong(tile));
                self.events.push(Event::ConcealedKong { seat: me, tile });
                self.public_kong(seat, open);
            }
            Action::AddedKong(tile) => {
                let melds = &mut self.melds[seat];
                let i = melds
                    .iter()
                    .position(|m| m.kind == MeldKind::Pung && m.tile == tile)
                    .ok_or("no pung to add to")?;
                melds.items[i].kind = MeldKind::Kong;
                self.events.push(Event::AddedKong { seat: me, tile });
                self.public_kong(seat, open);
            }
            // A win ends the hand; the other declarations are read with their window.
            Action::Win | Action::SelfDrawnWin => return Err("the hand is over"),
            _ => return Ok(()),
        }
        self.dealer_first_turn = false;
        Ok(())
    }

    /// A kong whose window is `open` or closed without a robber.
    fn public_kong(&mut self, seat: usize, open: bool) {
        self.turn = seat as u8;
        if !open {
            self.kong_chain += 1;
            self.public_draw(seat, true);
        }
    }

    fn public_draw(&mut self, seat: usize, replacement: bool) {
        self.turn = seat as u8;
        self.current = seat as u8;
        self.drew = true;
        self.events.push(Event::Draw {
            seat: seat as u8,
            replacement,
        });
    }

    /// The claim on `from`'s `tile` that the declarations at the start of `rest`
    /// led to (§4.1.2: a pung or kong before a chow), or the next seat's draw.
    fn close_claims(
        &mut self,
        from: usize,
        tile: Tile,
        rest: &[(usize, Action)],
    ) -> Result<(), &'static str> {
        let declared = || {
            rest.iter().copied().take_while(|&(_, a)| {
                matches!(
                    a,
                    Action::Pass | Action::Pung | Action::ClaimKong | Action::Chow(_)
                )
            })
        };
        let claim = declared()
            .find(|&(_, a)| matches!(a, Action::Pung | Action::ClaimKong))
            .or_else(|| declared().find(|&(_, a)| matches!(a, Action::Chow(_))));
        let Some((seat, action)) = claim else {
            self.public_draw((from + 1) % 4, false);
            return Ok(());
        };
        let meld = match action {
            Action::Pung => Meld::exposed(MeldKind::Pung, tile, from),
            Action::ClaimKong => Meld::exposed(MeldKind::Kong, tile, from),
            Action::Chow(low) if low.offset(2).is_some() => {
                Meld::exposed(MeldKind::Chow, low, from)
            }
            _ => return Err("a chow needs three suited tiles in a row"),
        };
        if self.melds[seat].len() == 4 || !meld.tiles().contains(&tile) {
            return Err("a claim that cannot be");
        }
        self.lay_claim(seat, from, tile, action, meld);
        self.turn = seat as u8;
        self.current = seat as u8;
        if action == Action::ClaimKong {
            self.public_kong(seat, false);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    /// What `s`'s player to move knows, given every action so far (those hidden from
    /// it too, which must not matter).
    fn spec_of(s: &State, history: &[(usize, Action)]) -> SeatSpec {
        let me = s.current as usize;
        SeatSpec {
            seat: me,
            hand: s.hands[me],
            last_drawn: s.last_drawn(),
            passed_wins: s.passed_win_lock(me),
            bonus: s.bonus,
            history: history.to_vec(),
            from_hand: s.river_entries().iter().map(|r| r.from_hand).collect(),
            wall_remaining: s.wall_remaining(),
            window: s.claim_tile(),
        }
    }

    /// The log without the bonus tiles and the replacement draws, whose times
    /// [`State::from_seat`] does not know.
    fn log(s: &State) -> Vec<Event> {
        let timed = |e: &&Event| {
            !matches!(
                e,
                Event::Bonus { .. }
                    | Event::Draw {
                        replacement: true,
                        ..
                    }
            )
        };
        s.events.iter().filter(timed).copied().collect()
    }

    /// Everything of a state but the log and the start of the wall.
    fn rest(s: &State) -> String {
        format!(
            "{:?}",
            (
                (s.wall(), s.hands, s.melds, s.bonus, s.phase, s.window),
                (s.current, s.turn, s.drew, s.last_drawn()),
                // Read for a self-drawn win only.
                (s.drew && s.drew_last_tile),
                (s.kong_chain, s.dealer_first_turn, s.discards, s.deal),
                (s.liable, s.dragon_liable, s.passed_wins),
            )
        )
    }

    #[test]
    fn a_state_from_the_seats_view_is_the_real_one_once_the_hidden_tiles_are_dealt() {
        let mut seen = std::collections::BTreeMap::<&str, usize>::new();
        for seed in 0..1000 {
            let mut rng = SmallRng::seed_from_u64(seed);
            // Without a minimum every other hand meets wins to pass up and kongs to rob.
            let rules = RuleSet {
                min_faan: if seed % 2 == 0 { 3 } else { 0 },
                ..RuleSet::default()
            };
            let mut s = State::new_deal(rules, &mut rng);
            let mut history = Vec::new();
            while let Some(me) = s.current_player() {
                if !s.in_flower() {
                    let spec = spec_of(&s, &history);
                    let built = State::from_seat(s.rules, &spec)
                        .unwrap_or_else(|e| panic!("seed {seed}, {} actions: {e}", history.len()));
                    // The same guess of the hidden tiles dealt into both: here the real ones.
                    let real = s.redeal(me, &s.hands, s.wall().to_vec());
                    let mine = built.redeal(me, &s.hands, s.wall().to_vec());
                    let at = format!("seed {seed}, {} actions", history.len());
                    assert_eq!(rest(&mine), rest(&real), "{at}");
                    assert_eq!(log(&mine), log(&real), "{at}");
                    assert_eq!(built.legal_actions_vec(), s.legal_actions_vec(), "{at}");
                    *seen.entry(s.phase_name()).or_default() += 1;
                    *seen.entry("kongs").or_default() += usize::from(s.kong_chain > 0);
                    *seen.entry("liable").or_default() += usize::from(s.liable != [None; 4]);
                    *seen.entry("locked").or_default() += usize::from(s.passed_wins[me] != 0);
                }
                // Wins are mostly passed up, so hands go on; kongs and claims are taken half the
                // time; else the tile with the fewest like it goes, so hands get ready.
                let mut legal = s.legal_actions_vec();
                if legal.len() > 1 && rng.gen_bool(0.9) {
                    legal.retain(|a| !matches!(a, Action::Win | Action::SelfDrawnWin));
                }
                let company = |t: Tile| {
                    let near = |k| t.offset(k).map_or(0, |u| s.hands[me][u]);
                    3 * s.hands[me][t] + 2 * (near(-1) + near(1)) + near(-2) + near(2)
                };
                let a = if rng.gen_bool(0.5) {
                    *legal.last().expect("a legal action")
                } else {
                    legal[0]
                };
                let a = match a {
                    Action::Discard(_) => legal
                        .iter()
                        .copied()
                        .filter(|a| matches!(a, Action::Discard(_)))
                        .min_by_key(|a| match a {
                            Action::Discard(t) => company(*t),
                            _ => 0,
                        })
                        .expect("a discard"),
                    a => a,
                };
                history.push((me, a));
                s.apply(a);
            }
        }
        for what in ["turn", "claim", "rob", "kongs", "liable", "locked"] {
            assert!(seen.get(what).is_some_and(|&n| n >= 5), "{what}: {seen:?}");
        }
    }

    #[test]
    fn pieces_that_do_not_fit_are_errors() {
        let mut rng = SmallRng::seed_from_u64(3);
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let mut history = Vec::new();
        while s.in_flower() || history.len() < 30 {
            let a = s.legal_actions_vec()[0];
            history.push((s.current as usize, a));
            s.apply(a);
        }
        let good = spec_of(&s, &history);
        assert!(State::from_seat(s.rules, &good).is_ok());
        let breaks: [fn(&mut SeatSpec); 8] = [
            |p| p.seat = 4,
            |p| p.hand = TileCounts::new(),
            |p| p.wall_remaining += 1,
            |p| p.from_hand.push(true),
            |p| p.from_hand.clear(),
            |p| p.window = Some((Tile::EAST, 9)),
            |p| p.history.push((0, Action::SelfDrawnWin)),
            |p| p.history.push((0, Action::AddedKong(Tile::EAST))),
        ];
        for (i, f) in breaks.iter().enumerate() {
            let mut p = good.clone();
            f(&mut p);
            assert!(State::from_seat(s.rules, &p).is_err(), "break {i}");
        }
    }
}
