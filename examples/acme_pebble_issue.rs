// SPDX-License-Identifier: MIT OR Apache-2.0
//! Issue ONE certificate from a LOCAL Pebble test CA with `instant-acme`, answering HTTP-01 through Lightbulb's own
//! challenge responder (`tls::with_acme_challenge`). Proves the rig and the flow before any product code uses them.
//!
//! ```text
//! docker compose -f tests/pebble/docker-compose.yml up -d     # needs LIGHTBULB_HOST_IP, see the compose file
//! LIGHTBULB_PEBBLE_URL=https://localhost:14000/dir cargo run --example acme_pebble_issue
//! ```
//!
//! Safety: the directory URL MUST be a loopback address; anything else aborts before any request is made, so this can
//! never be pointed at a real CA. Pebble's CA root is read from `tests/pebble/certs/pebble.minica.pem` and is used ONLY
//! here, through `Account::builder_with_root`.

use axum::Router;
use instant_acme::{
    Account, AuthorizationStatus, ChallengeType, Identifier, NewAccount, NewOrder, OrderStatus,
    RetryPolicy,
};
use lightbulb::tls::{AcmeChallengeHandler, with_acme_challenge};

fn loopback_directory(url: &str) -> bool {
    url.strip_prefix("https://")
        .is_some_and(|rest| rest.starts_with("localhost:") || rest.starts_with("127.0.0.1:"))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Both rustls crypto backends can be in the dependency graph once instant-acme's HTTP client is enabled, so the process
    // provider is chosen explicitly (ring, the backend Lightbulb's own TLS uses).
    let _ = rustls::crypto::ring::default_provider().install_default();
    let Ok(directory) = std::env::var("LIGHTBULB_PEBBLE_URL") else {
        println!("SKIPPED: LIGHTBULB_PEBBLE_URL is not set, nothing was issued");
        return Ok(());
    };
    anyhow::ensure!(
        loopback_directory(&directory),
        "refusing {directory}: only a loopback Pebble directory is allowed, never a real CA"
    );
    let root = std::env::var("LIGHTBULB_PEBBLE_ROOT")
        .unwrap_or_else(|_| "tests/pebble/certs/pebble.minica.pem".into());
    let name =
        std::env::var("LIGHTBULB_PEBBLE_NAME").unwrap_or_else(|_| "lightbulb-test.example".into());

    // The plain-HTTP challenge responder, on the port Pebble validates against.
    let handler = AcmeChallengeHandler::new();
    let app = with_acme_challenge(Router::new(), handler.clone());
    let listener = tokio::net::TcpListener::bind("0.0.0.0:5002").await?;
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (account, _credentials) = Account::builder_with_root(&root)?
        .create(
            &NewAccount {
                contact: &[],
                terms_of_service_agreed: true,
                only_return_existing: false,
            },
            directory,
            None,
        )
        .await?;
    let mut order = account
        .new_order(&NewOrder::new(&[Identifier::Dns(name.clone())]))
        .await?;
    let mut authorizations = order.authorizations();
    while let Some(result) = authorizations.next().await {
        let mut authz = result?;
        if authz.status != AuthorizationStatus::Pending {
            continue;
        }
        let mut challenge = authz
            .challenge(ChallengeType::Http01)
            .ok_or_else(|| anyhow::anyhow!("no http-01 challenge offered"))?;
        handler.add_challenge(
            challenge.token.clone(),
            challenge.key_authorization().as_str().to_string(),
        );
        challenge.set_ready().await?;
    }
    let status = order.poll_ready(&RetryPolicy::default()).await?;
    anyhow::ensure!(
        status == OrderStatus::Ready,
        "order is {status:?}, not ready"
    );
    let key_pem = order.finalize().await?;
    let chain_pem = order.poll_certificate(&RetryPolicy::default()).await?;
    println!(
        "ISSUED for {name}: certificate chain {} bytes ({} certificates), private key {} bytes",
        chain_pem.len(),
        chain_pem.matches("BEGIN CERTIFICATE").count(),
        key_pem.len()
    );
    Ok(())
}
