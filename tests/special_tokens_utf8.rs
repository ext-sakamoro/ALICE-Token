//! Special-token splitting on arbitrary UTF-8: `encode` must not panic on multi-byte characters next to (or
//! between) registered special tokens, every special token must come out as its id, and `decode(encode(x))`
//! must give back `x` exactly.
//!
//! The inputs come from a fixed-seed generator below (xorshift64*), mixing ASCII, 2-, 3- and 4-byte characters
//! and the registered specials, so a char-boundary bug of this class shows up as a panic or a failed round trip.

use alice_token::{
    byte_level_builder, PreTokenizer, PreTokenizerPattern, SpecialTokens, Tokenizer,
};

const SPECIALS: [(&str, u32); 3] = [
    ("<|end|>", 100_000),
    ("<|e|>", 100_001),
    ("\u{2603}x", 100_002),
];
const ALPHABET: [&str; 12] = [
    "a",
    " ",
    "<",
    "|",
    ">",
    "e",
    "\u{e9}",
    "\u{3042}",
    "\u{2603}",
    "\u{1f40d}",
    "x",
    "\n",
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn tokenizers() -> Vec<Tokenizer> {
    let make = |pt: Option<PreTokenizer>| {
        let mut specials = SpecialTokens::new();
        for (t, id) in SPECIALS {
            specials.add(t.to_string(), id);
        }
        Tokenizer::with_config(byte_level_builder().build(), pt, specials)
    };
    vec![
        make(None),
        make(Some(PreTokenizer::new(PreTokenizerPattern::Gpt4))),
    ]
}

/// Leftmost-longest scan of the registered specials, written here independently of the crate.
fn expected_specials(text: &str) -> Vec<u32> {
    let mut sorted = SPECIALS.to_vec();
    sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if let Some((t, id)) = sorted.iter().find(|(t, _)| rest.starts_with(t)) {
            out.push(*id);
            rest = &rest[t.len()..];
        } else {
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

#[test]
fn arbitrary_utf8_with_specials_round_trips() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let toks = tokenizers();
    let mut cases = 0;
    for _ in 0..1500 {
        let mut s = String::new();
        for _ in 0..rng.below(24) {
            if rng.below(6) == 0 {
                s.push_str(SPECIALS[rng.below(SPECIALS.len())].0);
            } else {
                s.push_str(ALPHABET[rng.below(ALPHABET.len())]);
            }
        }
        let want = expected_specials(&s);
        for tok in &toks {
            let ids = tok.encode(s.as_bytes());
            assert_eq!(tok.decode(&ids), s.as_bytes(), "round trip of {s:?}");
            let got: Vec<u32> = ids.iter().copied().filter(|id| *id >= 100_000).collect();
            assert_eq!(got, want, "special tokens in {s:?}");
            cases += 1;
        }
    }
    assert_eq!(cases, 3000);
}

#[test]
fn a_special_after_a_multibyte_character() {
    let tok = &tokenizers()[0];
    let text = "\u{3042}<|end|>\u{1f40d}<|e|>";
    let ids = tok.encode(text.as_bytes());
    assert_eq!(tok.decode(&ids), text.as_bytes());
    assert_eq!(
        ids.iter()
            .filter(|id| **id >= 100_000)
            .copied()
            .collect::<Vec<_>>(),
        vec![100_000, 100_001]
    );
}
