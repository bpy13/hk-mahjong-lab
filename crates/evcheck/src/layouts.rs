//! Layouts of the hidden tiles as text: the option `layouts_dir` of `evgrid`
//! and `evdanger`, and the worlds of the whole-hand routine. A guess of the
//! other hands made outside these programs (`experiments/hand_real.py sample`,
//! `evkey cmd=carry`) is then valued and measured as the app's own guess is
//! (study of 2026-12-15, `docs/study-results/2026-12-15-review-late.md`).
//!
//! `<dir>/pos-<id:05>.json` holds `layouts`: a layout, the three other seats'
//! concealed hands as 102 digits (the seat after the observer, the one across
//! and the one before; for each, the count of each of the 34 tile kinds). The
//! hidden tiles no hand holds become the undrawn wall, in an order drawn here.
//! `logw` (optional) is each layout's log weight; left out, every layout counts
//! once.
//!
//! Nothing here is used by the app.

use mahjong_hk::State;
use mahjong_tiles::{Tile, TileCounts, NUM_KINDS};
use rand::seq::SliceRandom;
use rand::Rng;
use serde_json::Value;

/// The first `n` layouts of position `id` in `dir` (102 digits each) and their
/// log weights.
pub fn read_layouts(dir: &str, id: u64, n: usize) -> Result<(Vec<String>, Vec<f64>), String> {
    let path = format!("{dir}/pos-{id:05}.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    parse_layouts(&text, n).map_err(|e| format!("{path}: {e}"))
}

/// [`read_layouts`] of the file's text.
pub fn parse_layouts(text: &str, n: usize) -> Result<(Vec<String>, Vec<f64>), String> {
    let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let rows = v["layouts"].as_array().ok_or("no `layouts` list")?;
    if rows.len() < n {
        return Err(format!("{} layouts, {n} asked", rows.len()));
    }
    let layouts = rows[..n]
        .iter()
        .map(|r| r.as_str().map(str::to_string).ok_or("a layout is not text"))
        .collect::<Result<Vec<String>, _>>()?;
    let logw = match v.get("logw") {
        None | Some(Value::Null) => vec![0.0; n],
        Some(w) => {
            let w = w.as_array().ok_or("`logw` is not a list")?;
            if w.len() < n {
                return Err(format!("{} log weights, {n} asked", w.len()));
            }
            w[..n]
                .iter()
                .map(|x| x.as_f64().ok_or("a log weight is not a number"))
                .collect::<Result<Vec<f64>, _>>()?
        }
    };
    Ok((layouts, logw))
}

/// `state` with the three other seats holding `digits` (see the module docs) and
/// the rest of what `obs` cannot see as the undrawn wall, shuffled by `rng`.
/// An error when the digits are not hands the hidden tiles can make.
pub fn layout_world<R: Rng + ?Sized>(
    state: &State,
    obs: usize,
    digits: &str,
    rng: &mut R,
) -> Result<State, String> {
    let digits = digits.as_bytes();
    if digits.len() != 3 * NUM_KINDS {
        return Err(format!("{} digits, not {}", digits.len(), 3 * NUM_KINDS));
    }
    let (pool, sizes) = state.hidden_pool(obs);
    let mut left = [0usize; NUM_KINDS];
    let mut bonus = Vec::new();
    for t in pool {
        if t.is_bonus() {
            bonus.push(t);
        } else {
            left[t.index() as usize] += 1;
        }
    }
    let mut hands = [TileCounts::new(); 4];
    for r in 1..4 {
        let seat = (obs + r) % 4;
        for k in 0..NUM_KINDS {
            let d = digits[(r - 1) * NUM_KINDS + k];
            if !d.is_ascii_digit() {
                return Err(format!("{:?} is not a digit", d as char));
            }
            let n = usize::from(d - b'0');
            if n > left[k] {
                return Err(format!(
                    "seat {seat} holds {n} of kind {k}, {} are hidden",
                    left[k]
                ));
            }
            left[k] -= n;
            for _ in 0..n {
                hands[seat].add(Tile::from_index(k as u8));
            }
        }
        if hands[seat].total() != sizes[seat] {
            return Err(format!(
                "seat {seat} holds {} tiles, not {}",
                hands[seat].total(),
                sizes[seat]
            ));
        }
    }
    let mut wall: Vec<Tile> = (0..NUM_KINDS)
        .flat_map(|k| std::iter::repeat_n(Tile::from_index(k as u8), left[k]))
        .collect();
    wall.append(&mut bonus);
    wall.shuffle(rng);
    Ok(state.redeal(obs, &hands, wall))
}

/// The three other seats' concealed hands of `state` as [`layout_world`] reads
/// them.
#[cfg(test)]
pub fn layout_digits(state: &State, obs: usize) -> String {
    (1..4)
        .flat_map(|r| state.hand((obs + r) % 4).0)
        .map(|c| char::from(b'0' + c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahjong_games::Game;
    use mahjong_hk::RuleSet;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    /// A dealt hand after `steps` first legal moves.
    fn position(seed: u64, steps: usize) -> State {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let mut legal = Vec::new();
        for _ in 0..steps {
            if s.is_terminal() {
                break;
            }
            s.legal_actions(&mut legal);
            let a = legal[0];
            s.apply(a);
        }
        s
    }

    #[test]
    fn a_layout_of_the_real_hands_is_the_real_position() {
        for (seed, steps) in [(1, 0), (2, 17), (3, 40)] {
            let s = position(seed, steps);
            let Some(obs) = s.current_player() else {
                continue;
            };
            let digits = layout_digits(&s, obs);
            let w = layout_world(&s, obs, &digits, &mut ChaCha8Rng::seed_from_u64(9))
                .expect("the real hands fit");
            for seat in 0..4 {
                assert_eq!(w.hand(seat), s.hand(seat), "seat {seat}");
            }
            assert_eq!(w.wall_remaining(), s.wall_remaining());
            let (mut a, mut b) = (w.wall().to_vec(), s.wall().to_vec());
            a.sort();
            b.sort();
            assert_eq!(a, b, "the same tiles are undrawn");
        }
    }

    #[test]
    fn a_layout_moves_tiles_between_a_hand_and_the_wall() {
        let s = position(4, 12);
        let obs = s.current_player().expect("a player to act");
        let next = (obs + 1) % 4;
        // Swap one tile of the next seat's hand for a wall tile of another kind.
        let hand = s.hand(next).0;
        let wall = s.wall();
        let out = (0..NUM_KINDS).find(|&k| hand[k] > 0).expect("a tile");
        let inn = wall
            .iter()
            .find(|t| !t.is_bonus() && t.index() as usize != out)
            .expect("a wall tile of another kind")
            .index() as usize;
        let mut digits = layout_digits(&s, obs).into_bytes();
        digits[out] -= 1;
        digits[inn] += 1;
        let digits = String::from_utf8(digits).unwrap();
        let w = layout_world(&s, obs, &digits, &mut ChaCha8Rng::seed_from_u64(9)).expect("fits");
        assert_eq!(w.hand(next).0[out], hand[out] - 1);
        assert_eq!(w.hand(next).0[inn], hand[inn] + 1);
        assert_eq!(w.hand(obs), s.hand(obs), "the observer's hand stays");
        assert_eq!(w.wall_remaining(), s.wall_remaining());
    }

    #[test]
    fn layouts_that_do_not_fit_are_refused() {
        let s = position(5, 8);
        let obs = s.current_player().expect("a player to act");
        let good = layout_digits(&s, obs);
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        assert!(layout_world(&s, obs, &good[1..], &mut rng).is_err());
        // One tile too many in the first hand.
        let mut big = good.clone().into_bytes();
        let k = (0..NUM_KINDS).find(|&k| big[k] > b'0').unwrap();
        big[k] += 1;
        let big = String::from_utf8(big).unwrap();
        assert!(layout_world(&s, obs, &big, &mut rng).is_err());
        let letters = "x".repeat(3 * NUM_KINDS);
        assert!(layout_world(&s, obs, &letters, &mut rng).is_err());
    }

    #[test]
    fn files_are_parsed_with_and_without_weights() {
        let (l, w) = parse_layouts(r#"{"layouts": ["12", "34", "56"]}"#, 2).unwrap();
        assert_eq!(l, vec!["12".to_string(), "34".to_string()]);
        assert_eq!(w, vec![0.0, 0.0]);
        let text = r#"{"layouts": ["12", "34"], "logw": [-1.5, 0.25]}"#;
        let (_, w) = parse_layouts(text, 2).unwrap();
        assert_eq!(w, vec![-1.5, 0.25]);
        assert!(parse_layouts(text, 3).is_err());
        assert!(parse_layouts(r#"{"layouts": ["12"], "logw": []}"#, 1).is_err());
        assert!(parse_layouts("{}", 1).is_err());
    }
}
