//! A range-EV benchmark for the expected points the app's hint shows
//! (`docs/study-results/2026-12-12-ev-accuracy.md`).
//!
//! The hint prices a move by the `steady` search. This crate builds the number
//! to check it against: a move's average result over many **layouts** of
//! everything the player cannot see, each layout as likely as the tiles allow
//! and as likely as the other players were to act as they did, under a stated
//! model of those players (the network sampled at temperature 1), with the same
//! model playing every seat to the end of the hand.
//!
//! * [`model`]: the model of the players.
//! * [`record`]: what the observer saw, and the weight of a layout against it.
//! * [`walk`]: the Metropolis walk that samples layouts by weight.
//! * [`seq`]: a sampler that switches the weight on one turn at a time from
//!   starts built without the real layout.
//! * [`hands`]: the other seats' tiles sampled one seat at a time from public facts
//!   (the answer key that never reads the real hidden tiles).
//! * [`carry`]: a carried pass of that sampler as one object, a step a decision of
//!   a hand.
//! * [`positions`]: self-play hands of the model and the decisions drawn from them.
//! * [`playout`]: a move played out in a layout.
//! * [`layouts`]: layouts of the hidden tiles as text, and the world of one.
//! * [`readings`]: a move's play-outs in a layout with value reads along them.
//! * [`form`]: the whole-hand form: a seat's hand read decision by decision.
//!
//! Nothing here is used by the app: the crate only reads the app's own search
//! through `mahjong_app_api::solver::ranked`.

pub mod batch;
pub mod carry;
pub mod form;
pub mod hands;
pub mod layouts;
pub mod model;
pub mod playout;
pub mod positions;
pub mod readings;
pub mod record;
pub mod seq;
pub mod walk;

pub use model::Model;
pub use record::Record;
pub use walk::{record_walk, RecordTarget, Target, Walk};

/// SplitMix64's finaliser: a well-mixed 64-bit hash, for keyed seeds.
pub fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A seed from a base seed and up to three keys.
pub fn keyed(seed: u64, a: u64, b: u64, c: u64) -> u64 {
    mix(mix(mix(mix(seed) ^ a) ^ b.wrapping_mul(0x9E37_79B9))
        ^ c.wrapping_mul(0xD1B5_4A32_D192_ED03))
}
