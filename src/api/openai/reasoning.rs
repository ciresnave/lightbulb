// SPDX-License-Identifier: MIT OR Apache-2.0
//! Separating a reply's reasoning from its answer (ROADMAP I4), for the `poolside_v1` convention of the
//! Laguna templates.
//!
//! With thinking on, the prompt ends in `<think>`, so the reply STARTS inside reasoning and `</think>` ends it.
//! With thinking off, the prompt ends in `</think>` and the whole reply is the answer. The prompt's own last
//! tag therefore decides, whatever the request or the template's default said.
//!
//! The behaviour was compared with vLLM's `poolside_v1_reasoning_parser.py` at commit `6a80b74`; no code is
//! taken from it.

use crate::api::chat_template::ResolvedTemplate;
use crate::engine::model_runner::{CompletionResult, TokenLogprob};

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// Whether the reply to `prompt` begins inside a reasoning block.
pub(crate) fn starts_in_reasoning(template: Option<&ResolvedTemplate>, prompt: &str) -> bool {
    template.is_some_and(|t| t.template.is_poolside_v1()) && prompt.ends_with(OPEN)
}

/// A reply that started inside reasoning, split at the first `</think>`: the reasoning, and the answer. A reply
/// cut off before the tag is all reasoning.
pub(crate) fn split(text: &str) -> (&str, &str) {
    text.split_once(CLOSE).unwrap_or((text, ""))
}

/// `result` with any reasoning removed from its text, for a caller that parses the answer.
pub(crate) fn answer_only(mut result: CompletionResult, in_reasoning: bool) -> CompletionResult {
    if in_reasoning {
        result.text = split(&result.text).1.to_string();
    }
    result
}

/// The entries of `logprobs` that describe the answer, given the byte offset in the generated text where the
/// answer starts. A token that straddles the offset is dropped.
pub(crate) fn logprobs_from(logprobs: &[TokenLogprob], offset: usize) -> &[TokenLogprob] {
    let mut consumed = 0usize;
    let mut skip = 0usize;
    for lp in logprobs {
        if consumed >= offset {
            break;
        }
        consumed += lp.text_len;
        skip += 1;
    }
    &logprobs[skip..]
}

/// [`split`] over a stream, where `</think>` may arrive in pieces.
#[derive(Debug)]
pub(crate) struct Splitter {
    in_reasoning: bool,
    /// Reasoning text held back because it may be the start of `</think>`.
    held: String,
}

impl Splitter {
    pub(crate) fn new() -> Self {
        Self {
            in_reasoning: true,
            held: String::new(),
        }
    }

    /// The (reasoning, answer) text that `token` releases. Either may be empty.
    pub(crate) fn push(&mut self, token: &str) -> (String, String) {
        if !self.in_reasoning {
            return (String::new(), token.to_string());
        }
        self.held.push_str(token);
        if let Some((reasoning, answer)) = self.held.split_once(CLOSE) {
            let out = (reasoning.to_string(), answer.to_string());
            self.in_reasoning = false;
            self.held.clear();
            return out;
        }
        // `CLOSE` is ASCII, so a matching suffix always starts on a character boundary.
        let keep = (1..CLOSE.len())
            .rev()
            .find(|&n| self.held.ends_with(&CLOSE[..n]))
            .unwrap_or(0);
        let rest = self.held.split_off(self.held.len() - keep);
        (std::mem::replace(&mut self.held, rest), String::new())
    }

    /// Reasoning still held when the stream ends.
    pub(crate) fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_takes_the_first_closing_tag() {
        assert_eq!(split("why</think>yes</think>"), ("why", "yes</think>"));
        assert_eq!(split("cut off"), ("cut off", ""));
        assert_eq!(split("</think>yes"), ("", "yes"));
    }

    /// However the text is cut into tokens, the stream yields what `split` yields.
    #[test]
    fn the_splitter_agrees_with_split_at_every_cut() {
        for text in [
            "why é</think>yes",
            "a < b </th no</think></think>",
            "never closed </thin",
            "</think>",
        ] {
            let chars: Vec<char> = text.chars().collect();
            for size in 1..=chars.len() {
                let mut s = Splitter::new();
                let (mut reasoning, mut answer) = (String::new(), String::new());
                for piece in chars.chunks(size) {
                    let (r, a) = s.push(&piece.iter().collect::<String>());
                    reasoning += &r;
                    answer += &a;
                }
                reasoning += &s.finish();
                assert_eq!(
                    (reasoning.as_str(), answer.as_str()),
                    split(text),
                    "{text:?} in pieces of {size}"
                );
            }
        }
    }
}
