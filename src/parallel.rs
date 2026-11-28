//! 並列トークナイズ — Rayon による piece 単位の並列 BPE エンコード
//!
//! 逐次の `Tokenizer::encode` がエンコードする単位 (特殊トークンと pre-token) をそのまま並べ、
//! 連続する piece を約 `chunk_size` バイトずつの束にして束ごとに並列でエンコードし、順に連結する
//! BPE の merge は piece の境界を越えないので、結果は逐次の `encode` と同じ id 列になる

use rayon::prelude::*;

use crate::encoder::Encoder;
use crate::vocab::Vocab;

/// 逐次エンコードの 1 単位
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Piece<'a> {
    /// 特殊トークン (id をそのまま出す)
    Special(u32),
    /// BPE でエンコードするバイト列 (pre-token、pre-tokenizer が無ければ特殊トークンの間のテキスト全体)
    Text(&'a [u8]),
}

impl Piece<'_> {
    const fn len(&self) -> usize {
        match self {
            Self::Special(_) => 0,
            Self::Text(b) => b.len(),
        }
    }
}

/// piece 列を約 `chunk_size` バイトの束に分け、束ごとに並列でエンコードして順に連結する
///
/// `chunk_size` は 1 以上 (呼び出し側が 0 を拒否する)
pub(crate) fn encode_pieces(
    pieces: &[Piece<'_>],
    chunk_size: usize,
    encoder: &Encoder,
    vocab: &Vocab,
) -> Vec<u32> {
    debug_assert!(chunk_size > 0);
    let mut batches: Vec<&[Piece<'_>]> = Vec::new();
    let mut start = 0;
    let mut bytes = 0;
    for (i, piece) in pieces.iter().enumerate() {
        bytes += piece.len();
        if bytes >= chunk_size {
            batches.push(&pieces[start..=i]);
            start = i + 1;
            bytes = 0;
        }
    }
    if start < pieces.len() {
        batches.push(&pieces[start..]);
    }

    let results: Vec<Vec<u32>> = batches
        .par_iter()
        .map(|batch| {
            let mut ids = Vec::new();
            for piece in *batch {
                match piece {
                    Piece::Special(id) => ids.push(*id),
                    Piece::Text(b) => ids.extend(encoder.encode(b, vocab)),
                }
            }
            ids
        })
        .collect();

    let total: usize = results.iter().map(Vec::len).sum();
    let mut merged = Vec::with_capacity(total);
    for r in results {
        merged.extend_from_slice(&r);
    }
    merged
}

/// 並列トークナイザー (旧 API)
///
/// 引数に pre-tokenizer と特殊トークンが無いので、`encode` と同じ結果を返せるのはテキスト全体を 1 つの単位として
/// エンコードすることだけ (pre-tokenizer の無い `Tokenizer::encode` と同じ) `chunk_size` は結果に影響しない
/// 以前は UTF-8 の境界で切った断片ごとにエンコードしていたので、断片の境目で BPE の merge が切れていた
#[deprecated(
    note = "use Tokenizer::encode_parallel, which batches the units Tokenizer::encode encodes"
)]
pub struct ParallelTokenizer;

#[allow(deprecated)]
impl ParallelTokenizer {
    /// `text` 全体を 1 つの単位としてエンコードする (`chunk_size` は使わない)
    #[must_use]
    pub fn encode(text: &[u8], chunk_size: usize, encoder: &Encoder, vocab: &Vocab) -> Vec<u32> {
        let _ = chunk_size;
        if text.is_empty() {
            return Vec::new();
        }
        encoder.encode(text, vocab)
    }
}
