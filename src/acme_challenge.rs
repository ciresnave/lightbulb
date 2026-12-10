// SPDX-License-Identifier: MIT OR Apache-2.0
//! The ACME HTTP-01 challenge responder. Public through [`crate::tls`].

use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use tracing::info;

/// ACME HTTP-01 Challenge Handler
///
/// This structure stores challenge tokens and responses for ACME HTTP-01 validation.
/// It should be integrated with your HTTP server to respond to ACME challenges.
#[derive(Clone, Default)]
pub struct AcmeChallengeHandler {
    challenges: Arc<RwLock<HashMap<String, String>>>,
}

impl AcmeChallengeHandler {
    /// Create a new ACME challenge handler
    pub fn new() -> Self {
        Self {
            challenges: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Add a challenge response
    ///
    /// The key is the challenge token, and the value is the key authorization
    pub fn add_challenge(&self, token: String, key_authorization: String) {
        let mut challenges = self.challenges.write().unwrap();
        challenges.insert(token, key_authorization);
        info!("Added ACME challenge token");
    }

    /// Remove a challenge after validation
    pub fn remove_challenge(&self, token: &str) {
        let mut challenges = self.challenges.write().unwrap();
        challenges.remove(token);
        info!("Removed ACME challenge token");
    }

    /// Get challenge response for a given token
    pub fn get_challenge(&self, token: &str) -> Option<String> {
        let challenges = self.challenges.read().unwrap();
        challenges.get(token).cloned()
    }

    /// Middleware to handle ACME HTTP-01 challenges
    ///
    /// Should be added to your router to handle `/.well-known/acme-challenge/` requests
    pub async fn challenge_middleware(
        self,
        request: axum::extract::Request,
        next: axum::middleware::Next,
    ) -> axum::response::Response {
        use axum::http::StatusCode;
        use axum::response::IntoResponse;

        // Check if this is an ACME challenge request
        let path = request.uri().path();
        if let Some(token) = path.strip_prefix("/.well-known/acme-challenge/") {
            if let Some(key_auth) = self.get_challenge(token) {
                return key_auth.into_response();
            }
            return (StatusCode::NOT_FOUND, "Challenge not found").into_response();
        }

        // Not an ACME challenge, continue to next middleware/handler
        next.run(request).await
    }
}

/// Mount the ACME HTTP-01 challenge responder as the OUTERMOST layer of `app`, so a CA's validation request is answered
/// before the HTTPS redirect (the CA validates over plain HTTP) and before authentication. Only
/// `/.well-known/acme-challenge/{token}` is intercepted; everything else flows to `app` unchanged.
pub fn with_acme_challenge<S>(
    app: axum::Router<S>,
    handler: AcmeChallengeHandler,
) -> axum::Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    app.layer(axum::middleware::from_fn(
        move |request: axum::extract::Request, next: axum::middleware::Next| {
            let handler = handler.clone();
            async move { handler.challenge_middleware(request, next).await }
        },
    ))
}
