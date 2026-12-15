//! Writes a suit-shared network's value head as a head file of its own
//! ([`mahjong_search::ValueHead`], plan 2026-11-16 Task 57), after checking that
//! the network's trunk is the app network's: on 300 positions from random legal
//! play both give the same merged output and the same policy, bit for bit.
//!
//! ```text
//! cargo run --release -p mahjong-search --example export_value_head -- \
//!     runs/evgap/value-real-100k/value-real-ft.mjnn runs/evcheck/pkg/value-distilled.mjnn \
//!     models/value-result.head
//! ```
//!
//! Arguments: the network with the head to export, the app's network (whose trunk
//! the head will be read on), the head file to write.
use mahjong_games::Game;
use mahjong_hk::{RuleSet, State};
use mahjong_search::{Mlp, ValueHead};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [from, app, out] = &a[..] else {
        eprintln!("usage: export_value_head <net with the head> <app net> <out.head>");
        std::process::exit(2);
    };
    let from = Mlp::load(from).unwrap_or_else(|e| panic!("{e}"));
    let app = Mlp::load(app).unwrap_or_else(|e| panic!("{e}"));
    let bytes = from.value_head_bytes().expect("a suit-shared network");
    let head = ValueHead::from_bytes(&bytes).expect("a valid head file");
    head.fits(&app).expect("the head fits the app network");
    let policy = app.output("policy").expect("a policy");
    let value = from.output("value").expect("a value output");
    let mut rng = SmallRng::seed_from_u64(57);
    let mut checked = 0;
    while checked < 300 {
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        for _ in 0..rng.gen_range(0..70) {
            if s.is_terminal() {
                break;
            }
            let legal = s.legal_actions_vec();
            s.apply(legal[rng.gen_range(0..legal.len())]);
        }
        if s.is_terminal() {
            continue;
        }
        let x = app.encode_input(&s);
        assert_eq!(app.merged(&x), from.merged(&x), "the trunks differ");
        let (y_app, y_from) = (app.forward(&x), from.forward(&x));
        assert_eq!(
            y_app[policy.clone()],
            y_from[policy.clone()],
            "the policies differ"
        );
        assert_eq!(
            head.values(&app, &x)[..],
            y_from[value.clone()],
            "the head reads otherwise"
        );
        checked += 1;
    }
    std::fs::write(out, &bytes).unwrap_or_else(|e| panic!("{out}: {e}"));
    println!(
        "{out}: {} bytes; trunk, policy and head checked on {checked} positions",
        bytes.len()
    );
}
