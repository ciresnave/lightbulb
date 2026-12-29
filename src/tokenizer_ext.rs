//! The two tokenizer calls lightbulb makes everywhere, over `tokenizers` 1.x.

use tokenizers::{DecodeOptions, EncodeOptions, Result, Tokenizer};

/// Encoding to ids and decoding to text, as one call each.
pub trait TokenizerExt {
    /// Token ids for one text. `add_special` runs the post-processor's BOS/EOS.
    fn ids(&self, text: &str, add_special: bool) -> Result<Vec<u32>>;

    /// The text for `ids`, through the tokenizer's decoder.
    fn text(&self, ids: &[u32], skip_special: bool) -> Result<String>;
}

impl TokenizerExt for Tokenizer {
    fn ids(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        let options = EncodeOptions::default().with_add_special_tokens(add_special);
        let encodings = self.encode(text, &options).wait()?;
        let first = encodings
            .first()
            .ok_or("the tokenizer returned no encoding")?;
        Ok(first.ids().to_vec())
    }

    fn text(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special);
        self.decode(ids, &options)
    }
}
