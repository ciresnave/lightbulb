// SPDX-License-Identifier: MIT OR Apache-2.0
//! ACME certificate issuance over HTTP-01 (ROADMAP A8, `docs/A8-ACME-DESIGN.md` slice 2).
//!
//! [`issue`] is the whole flow against one directory: load or create the account, open an order for the domains, answer
//! each HTTP-01 challenge through the plain-HTTP responder of slice 1, finalize, and return the certificate chain and the
//! private key as PEM. The account builder is a parameter so a test can trust a local test CA's root without that root ever
//! being part of a product code path.

use std::path::Path;

use anyhow::{Context, Result};
use axum::Router;
use instant_acme::{
    Account, AccountBuilder, AccountCredentials, AuthorizationStatus, ChallengeType, Identifier,
    NewAccount, NewOrder, Order, OrderStatus, RetryPolicy,
};

use crate::acme_challenge::{AcmeChallengeHandler, with_acme_challenge};
use rustls::sign::CertifiedKey;
use std::io::Cursor;

/// A certificate chain and its key as rustls wants them; refuses a key that does not belong to the certificate.
pub(crate) fn certified_key(cert_pem: &[u8], key_pem: &[u8]) -> Result<CertifiedKey> {
    ensure_crypto_provider();
    let certs = rustls_pemfile::certs(&mut Cursor::new(cert_pem)).collect::<Result<Vec<_>, _>>()?;
    anyhow::ensure!(!certs.is_empty(), "No certificate found in PEM file");
    let key = rustls_pemfile::private_key(&mut Cursor::new(key_pem))?
        .context("No private key found in PEM file")?;
    Ok(CertifiedKey::from_der(certs, key, &crypto_provider())?)
}

/// What one issuance needs.
pub(crate) struct IssueParams<'a> {
    /// The ACME directory URL.
    pub directory_url: &'a str,
    /// Contact address for the account (empty for none).
    pub contact_email: &'a str,
    /// The names the certificate covers (DNS names only).
    pub domains: &'a [String],
    /// Where the account credentials are kept between runs.
    pub account_dir: &'a Path,
    /// The address the plain-HTTP challenge responder binds while the order is open (port 80 for a public CA).
    pub challenge_bind: &'a str,
    /// True while a server that answers from the same handler is running: if `challenge_bind` is already in use, rely on
    /// that server instead of failing.
    pub responder_may_be_taken: bool,
}

const ACCOUNT_FILE: &str = "acme_account.json";

/// The one place Lightbulb names rustls's ring provider. rustls 0.23.48 deprecates `ring::default_provider` because ring
/// has no post-quantum key exchange, and points at `aws-lc-rs`; this build keeps `aws-lc-rs` (a C toolchain
/// dependency) out on purpose, so the deprecation is allowed here, once, rather than at every TLS site.
#[allow(deprecated)]
pub(crate) fn crypto_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::ring::default_provider()
}

/// Install the process-wide rustls crypto provider (ring) once. Two backends can be present in the dependency graph, so
/// the provider is chosen explicitly at startup, before any TLS is built.
pub(crate) fn ensure_crypto_provider() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = crypto_provider().install_default();
    });
}

/// The account for `params.directory_url`: restored from `account_dir` when its credentials are there, else created
/// (and the credentials kept, owner-only on Unix).
async fn account_for(builder: AccountBuilder, params: &IssueParams<'_>) -> Result<Account> {
    let file = params.account_dir.join(ACCOUNT_FILE);
    match std::fs::read(&file) {
        Ok(bytes) => restore_account(builder, &file, &bytes).await,
        Err(_) => create_account(builder, params, &file).await,
    }
}

async fn restore_account(builder: AccountBuilder, file: &Path, bytes: &[u8]) -> Result<Account> {
    let credentials: AccountCredentials =
        serde_json::from_slice(bytes).with_context(|| format!("reading {}", file.display()))?;
    Ok(builder.from_credentials(credentials).await?)
}

async fn create_account(
    builder: AccountBuilder,
    params: &IssueParams<'_>,
    file: &Path,
) -> Result<Account> {
    let contact: Vec<String> = if params.contact_email.is_empty() {
        Vec::new()
    } else {
        vec![format!("mailto:{}", params.contact_email)]
    };
    let contact_refs: Vec<&str> = contact.iter().map(String::as_str).collect();
    let new_account = NewAccount {
        contact: &contact_refs,
        terms_of_service_agreed: true,
        only_return_existing: false,
    };
    let (account, credentials) = builder
        .create(&new_account, params.directory_url.to_string(), None)
        .await?;
    std::fs::create_dir_all(params.account_dir)?;
    write_owner_only(file, &serde_json::to_vec_pretty(&credentials)?)?;
    Ok(account)
}

#[cfg(unix)]
pub(crate) fn restrict_to_owner(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
}

#[cfg(not(unix))]
pub(crate) fn restrict_to_owner(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Write `bytes` to `path`, which is owner-only on Unix from the moment it exists.
pub(crate) fn write_owner_only(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(path)?;
    // A file left from an earlier write keeps its old mode.
    restrict_to_owner(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// A task that is aborted when this is dropped.
pub(crate) struct AbortOnDrop(pub tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// The challenge tokens one order put into `handler`; removed when this is dropped, however the order ended.
struct OrderTokens<'a> {
    handler: &'a AcmeChallengeHandler,
    tokens: Vec<String>,
}

impl OrderTokens<'_> {
    fn add(&mut self, token: String, key_authorization: String) {
        self.handler.add_challenge(token.clone(), key_authorization);
        self.tokens.push(token);
    }
}

impl Drop for OrderTokens<'_> {
    fn drop(&mut self) {
        for token in &self.tokens {
            self.handler.remove_challenge(token);
        }
    }
}

/// Run the plain-HTTP challenge responder on `bind` until the returned task is aborted.
async fn start_responder(
    bind: &str,
    handler: AcmeChallengeHandler,
) -> Result<tokio::task::JoinHandle<()>> {
    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .with_context(|| format!("binding the ACME challenge responder on {bind}"))?;
    let app = with_acme_challenge(Router::new(), handler);
    Ok(tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    }))
}

/// Issue a certificate for `params.domains`. Returns `(certificate chain PEM, private key PEM)`.
pub(crate) async fn issue(
    builder: AccountBuilder,
    handler: AcmeChallengeHandler,
    params: IssueParams<'_>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure_crypto_provider();
    let responder = match start_responder(params.challenge_bind, handler.clone()).await {
        Ok(task) => Some(AbortOnDrop(task)),
        Err(e) if params.responder_may_be_taken && address_in_use(&e) => None,
        Err(e) => return Err(e),
    };
    let result = run_order(builder, &handler, &params).await;
    if let Some(mut task) = responder {
        task.0.abort();
        // Wait for it: the listener is only closed once the task is gone, and the caller may bind the address next.
        let _ = (&mut task.0).await;
    }
    result
}

fn address_in_use(e: &anyhow::Error) -> bool {
    e.downcast_ref::<std::io::Error>()
        .is_some_and(|io| io.kind() == std::io::ErrorKind::AddrInUse)
}

async fn run_order(
    builder: AccountBuilder,
    handler: &AcmeChallengeHandler,
    params: &IssueParams<'_>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let account = account_for(builder, params).await?;
    let identifiers: Vec<Identifier> = params
        .domains
        .iter()
        .map(|d| Identifier::Dns(d.clone()))
        .collect();
    let mut order = account.new_order(&NewOrder::new(&identifiers)).await?;
    let mut tokens = OrderTokens {
        handler,
        tokens: Vec::new(),
    };
    answer_challenges(&mut order, &mut tokens).await?;
    let status = order.poll_ready(&RetryPolicy::default()).await?;
    drop(tokens);
    anyhow::ensure!(
        status == OrderStatus::Ready,
        "the order ended {status:?}, not ready"
    );
    let key_pem = order.finalize().await?;
    let chain_pem = order.poll_certificate(&RetryPolicy::default()).await?;
    Ok((chain_pem.into_bytes(), key_pem.into_bytes()))
}

/// Put each pending authorization's HTTP-01 token into the responder and tell the CA it is ready.
async fn answer_challenges(order: &mut Order, tokens: &mut OrderTokens<'_>) -> Result<()> {
    let mut authorizations = order.authorizations();
    while let Some(result) = authorizations.next().await {
        let mut authz = result?;
        if authz.status != AuthorizationStatus::Pending {
            continue;
        }
        let mut challenge = authz
            .challenge(ChallengeType::Http01)
            .ok_or_else(|| anyhow::anyhow!("the CA offered no http-01 challenge for a name"))?;
        let token = challenge.token.clone();
        tokens.add(token, challenge.key_authorization().as_str().to_string());
        challenge.set_ready().await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use instant_acme::Account;

    /// Only a loopback directory may be used by this test: it can never reach a real CA.
    fn loopback(url: &str) -> bool {
        url.strip_prefix("https://")
            .is_some_and(|rest| rest.starts_with("localhost:") || rest.starts_with("127.0.0.1:"))
    }

    #[test]
    fn an_orders_tokens_are_removed_when_it_ends_however_it_ends() {
        let handler = AcmeChallengeHandler::new();
        let mut tokens = OrderTokens {
            handler: &handler,
            tokens: Vec::new(),
        };
        tokens.add("t".to_string(), "k".to_string());
        assert!(handler.get_challenge("t").is_some());
        drop(tokens);
        assert!(handler.get_challenge("t").is_none());
    }

    #[tokio::test]
    async fn a_taken_challenge_address_is_recognised_as_such() {
        let held = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let taken = held.local_addr().unwrap().to_string();
        let err = start_responder(&taken, AcmeChallengeHandler::new())
            .await
            .expect_err("the address is held");
        assert!(address_in_use(&err), "{err:#}");
        assert!(!address_in_use(&anyhow::anyhow!("something else")));
    }

    /// Issues ONE certificate from a local Pebble (`tests/pebble`, started with `LIGHTBULB_HOST_IP`), trusting only Pebble's
    /// own root. A test that cannot run on hosted CI: without `LIGHTBULB_PEBBLE_URL` it prints a SKIPPED notice.
    #[tokio::test]
    async fn issues_one_certificate_from_a_local_pebble() {
        let Ok(directory) = std::env::var("LIGHTBULB_PEBBLE_URL") else {
            crate::test_notice::skip_unless_required(
                "LIGHTBULB_REQUIRE_PEBBLE",
                "set LIGHTBULB_PEBBLE_URL (see tests/pebble/README.md) to run the ACME issuance test",
            );
            return;
        };
        assert!(
            loopback(&directory),
            "refusing {directory}: only a loopback Pebble directory is allowed, never a real CA"
        );
        let _ = super::crypto_provider().install_default();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/pebble/certs/pebble.minica.pem");
        let builder = Account::builder_with_root(&root).expect("Pebble root");
        let dir = tempfile::TempDir::new().unwrap();
        let domains = vec!["lightbulb-test.example".to_string()];
        let (chain, key) = issue(
            builder,
            AcmeChallengeHandler::new(),
            IssueParams {
                directory_url: &directory,
                contact_email: "",
                domains: &domains,
                account_dir: dir.path(),
                challenge_bind: "0.0.0.0:5002",
                responder_may_be_taken: false,
            },
        )
        .await
        .expect("issuance from Pebble");
        let chain = String::from_utf8(chain).unwrap();
        assert!(
            chain.matches("BEGIN CERTIFICATE").count() >= 1,
            "no certificate in the chain"
        );
        assert!(String::from_utf8(key).unwrap().contains("PRIVATE KEY"));
        assert!(
            dir.path().join("acme_account.json").exists(),
            "the account credentials must be kept for the next run"
        );

        // The renewal shape: a running server holds the challenge port and answers from the handler it was given.
        let held = tokio::net::TcpListener::bind("0.0.0.0:5002")
            .await
            .expect("the first responder has been stopped");
        let handler = AcmeChallengeHandler::new();
        let app = with_acme_challenge(Router::new(), handler.clone());
        let server = tokio::spawn(async move { axum::serve(held, app).await });
        let (again, _) = issue(
            Account::builder_with_root(&root).expect("Pebble root"),
            handler,
            IssueParams {
                directory_url: &directory,
                contact_email: "",
                domains: &domains,
                account_dir: dir.path(),
                challenge_bind: "0.0.0.0:5002",
                responder_may_be_taken: true,
            },
        )
        .await
        .expect("renewal while the server holds the challenge port");
        server.abort();
        assert_ne!(
            again,
            chain.into_bytes(),
            "a new certificate, not the old one"
        );
    }
}
