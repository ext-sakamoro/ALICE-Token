//! PyO3 Python bindings (feature `python`): the `alice_token` extension module
//!
//! Compiled on the `python` feature alone; it does not depend on the C ABI in `ffi.rs`.

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::pretokenizer::{PreTokenizer, PreTokenizerPattern};
use crate::special::SpecialTokens;
use crate::vocab::byte_level_builder;
use crate::{io, Tokenizer};

#[pyclass(name = "AliceTokenizer")]
struct PyAliceTokenizer {
    inner: Tokenizer,
}

#[pymethods]
impl PyAliceTokenizer {
    #[new]
    #[pyo3(signature = (tiktoken_data=None, use_gpt4_pattern=true))]
    fn new(tiktoken_data: Option<&str>, use_gpt4_pattern: bool) -> PyResult<Self> {
        let vocab = if let Some(data) = tiktoken_data {
            io::load_tiktoken(data)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        } else {
            byte_level_builder().build()
        };

        let pt = if use_gpt4_pattern {
            Some(PreTokenizer::new(PreTokenizerPattern::Gpt4))
        } else {
            None
        };

        Ok(Self {
            inner: Tokenizer::with_config(vocab, pt, SpecialTokens::new()),
        })
    }

    fn encode(&self, text: &[u8]) -> Vec<u32> {
        self.inner.encode(text)
    }

    fn decode<'py>(&self, py: Python<'py>, ids: Vec<u32>) -> Bound<'py, PyBytes> {
        let bytes = self.inner.decode(&ids);
        PyBytes::new(py, &bytes)
    }

    fn encode_parallel(&self, text: &[u8], chunk_size: usize) -> PyResult<Vec<u32>> {
        self.inner
            .try_encode_parallel(text, chunk_size)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
}

// CPython allocates every object (and the pyclass contents inside it) on a 16-byte boundary; a pyclass
// whose contents need a larger alignment is undefined behaviour (debug builds abort with a misaligned
// pointer dereference, release builds run silently on a misaligned address). Hold such data in a Box.
const _: () = assert!(core::mem::align_of::<PyAliceTokenizer>() <= 16);

#[pymodule]
fn alice_token(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAliceTokenizer>()?;
    Ok(())
}
