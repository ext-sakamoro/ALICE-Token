//! `encode_parallel` returns the same ids as `encode` for every chunk size: it batches the units `encode`
//! encodes (special tokens and pre-tokens), and BPE merges never cross those units.
//!
//! Two vocabularies (merges added with `VocabBuilder`, and a tiktoken file written below with multi-byte
//! merges) x three configurations (no pre-tokenizer, the GPT-4 pre-tokenizer, the GPT-4 pre-tokenizer with
//! special tokens) x chunk sizes {1, 7, 64, len}; the texts put merges and multi-byte characters across
//! every byte offset.

use alice_token::{
    load_tiktoken, PreTokenizer, PreTokenizerPattern, SpecialTokens, Tokenizer, Vocab,
    VocabBuilder, ZeroChunkSize,
};

fn merge_vocab() -> Vocab {
    let mut b = VocabBuilder::new();
    for x in 0u8..=255 {
        b.add_token(vec![x]);
    }
    for (l, r) in [
        ("t", "h"),
        ("th", "e"),
        ("i", "n"),
        ("e", "r"),
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
    ] {
        b.add_merge(l.as_bytes(), r.as_bytes());
    }
    b.build()
}

fn tiktoken_vocab() -> Vocab {
    // tiktoken text format: "<base64 token> <rank>"; ranks 0..255 are the single bytes
    let mut lines: Vec<String> = (0u8..=255)
        .map(|x| format!("{} {}", b64(&[x]), x))
        .collect();
    // a 3-byte character needs its 2-byte prefix as a token first (tiktoken derives each merge from the ranks);
    // U+3042 and U+3044 share that prefix (e3 81), so it is listed once
    let a = "\u{3042}".as_bytes();
    let i = "\u{3044}".as_bytes();
    let merges: [&[u8]; 8] = [
        b"he",
        b"ll",
        b"hell",
        &a[..2],
        a,
        i,
        "\u{3042}\u{3044}".as_bytes(),
        b" w",
    ];
    for (i, m) in merges.iter().enumerate() {
        lines.push(format!("{} {}", b64(m), 256 + i));
    }
    load_tiktoken(&(lines.join("\n") + "\n")).expect("tiktoken vocabulary")
}

fn b64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for k in 0..4 {
            if k <= c.len() {
                out.push(T[((n >> (18 - 6 * k)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn tokenizers(vocab: fn() -> Vocab) -> Vec<(&'static str, Tokenizer)> {
    let mut special = SpecialTokens::new();
    special.add("<|end|>".to_string(), 100_000);
    vec![
        (
            "no pre-tokenizer",
            Tokenizer::with_config(vocab(), None, SpecialTokens::new()),
        ),
        (
            "gpt4",
            Tokenizer::with_config(
                vocab(),
                Some(PreTokenizer::new(PreTokenizerPattern::Gpt4)),
                SpecialTokens::new(),
            ),
        ),
        (
            "gpt4 + special",
            Tokenizer::with_config(
                vocab(),
                Some(PreTokenizer::new(PreTokenizerPattern::Gpt4)),
                special,
            ),
        ),
    ]
}

fn texts() -> Vec<Vec<u8>> {
    vec![
        b"hello hello, well hello there the inner hell".repeat(9),
        "\u{3042}\u{3044}\u{3046} \u{3042}\u{3044} hello \u{3042}\u{3044}\u{3046}\u{3048}"
            .repeat(7)
            .into_bytes(),
        b"hello<|end|>hello world<|end|><|end|> the end".repeat(5),
        b"x".to_vec(),
        Vec::new(),
    ]
}

#[test]
fn parallel_equals_serial_for_every_chunk_size() {
    let mut compared = 0;
    for (vname, vocab) in [
        ("merges", merge_vocab as fn() -> Vocab),
        ("tiktoken", tiktoken_vocab),
    ] {
        for (cname, tok) in tokenizers(vocab) {
            for text in texts() {
                let serial = tok.encode(&text);
                for chunk in [0, 1, 7, 64, text.len().max(1)] {
                    assert_eq!(
                        tok.encode_parallel(&text, chunk),
                        serial,
                        "{vname} / {cname} / chunk {chunk} / {:?}",
                        String::from_utf8_lossy(&text[..text.len().min(24)])
                    );
                    compared += 1;
                }
            }
        }
    }
    assert_eq!(compared, 2 * 3 * 5 * 5);
}

#[test]
fn the_tiktoken_merges_are_used() {
    // the comparison above is only meaningful if merges fire: "hello" -> [hell, o] and "\u{3042}\u{3044}" is one id
    let tok = Tokenizer::with_config(tiktoken_vocab(), None, SpecialTokens::new());
    assert_eq!(tok.encode(b"hello"), vec![258, u32::from(b'o')]);
    assert_eq!(tok.encode("\u{3042}\u{3044}".as_bytes()), vec![262]);
}

#[test]
fn zero_chunk_size_is_an_error() {
    let tok = Tokenizer::with_config(merge_vocab(), None, SpecialTokens::new());
    assert_eq!(tok.try_encode_parallel(b"abc", 0), Err(ZeroChunkSize));
    assert_eq!(tok.try_encode_parallel(b"", 0), Err(ZeroChunkSize));
    assert_eq!(
        tok.try_encode_parallel(b"hello", 3),
        Ok(tok.encode(b"hello"))
    );
    // the infallible form treats 0 as one batch and still equals encode
    assert_eq!(
        tok.encode_parallel(b"hello hello", 0),
        tok.encode(b"hello hello")
    );
}

#[test]
#[allow(deprecated)]
fn the_old_parallel_tokenizer_equals_serial_without_a_pretokenizer() {
    use alice_token::{Encoder, ParallelTokenizer};
    for vocab in [merge_vocab as fn() -> Vocab, tiktoken_vocab] {
        let tok = Tokenizer::with_config(vocab(), None, SpecialTokens::new());
        let v = vocab();
        let encoder = Encoder::new(&v);
        for text in texts() {
            for chunk in [0, 1, 7, 64, text.len().max(1)] {
                assert_eq!(
                    ParallelTokenizer::encode(&text, chunk, &encoder, &v),
                    tok.encode(&text),
                    "chunk {chunk}"
                );
            }
        }
    }
}
