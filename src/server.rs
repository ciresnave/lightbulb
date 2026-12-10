// SPDX-License-Identifier: MIT OR Apache-2.0
//! OpenAI-compatible façade (stub)

use serde::{Deserialize, Serialize};

/// A chat request.
#[derive(Debug, Serialize, Deserialize)]
pub struct ChatRequest {
    /// Name of the model to use.
    pub model: String,
    /// The conversation so far.
    pub messages: Vec<ChatMessage>,
}

/// One message of a conversation.
#[derive(Debug, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Who sent the message.
    pub role: String,
    /// The message text.
    pub content: String,
}
