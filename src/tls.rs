// SPDX-License-Identifier: MIT OR Apache-2.0
//! TLS Certificate Management
//!
//! Provides flexible certificate management for different deployment scenarios:
//! 1. Existing certificates (production with reverse proxy)
//! 2. Self-signed certificates (development/internal use)
//! 3. ACME certificates (standalone with domain)
//! 4. HTTP-only mode (development/testing)

use anyhow::{Context, Result};
use rcgen::{CertificateParams, DistinguishedName, DnType, KeyPair, SanType};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::SystemTime;
use tokio::fs;
use tracing::{info, warn};

/// TLS configuration options
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TlsConfig {
    /// Enable TLS (if false, server runs HTTP-only)
    pub enabled: bool,

    /// Certificate source configuration
    pub cert_source: CertificateSource,

    /// Bind address for HTTPS (if different from HTTP)
    pub https_bind_address: Option<String>,

    /// Force HTTPS redirects (redirect HTTP to HTTPS)
    pub force_https: bool,
}

/// Certificate source configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum CertificateSource {
    /// Use existing certificate files
    Existing {
        cert_path: PathBuf,
        key_path: PathBuf,
    },

    /// Generate self-signed certificate
    SelfSigned {
        /// Common name (usually hostname)
        common_name: String,
        /// Subject Alternative Names
        san_list: Vec<String>,
        /// Certificate storage directory
        cert_dir: PathBuf,
    },

    /// ACME certificate (Let's Encrypt, etc.)
    Acme {
        /// ACME directory URL (e.g., Let's Encrypt staging/prod)
        directory_url: String,
        /// Domain names for the certificate
        domains: Vec<String>,
        /// Contact email for ACME account
        contact_email: String,
        /// Certificate storage directory
        cert_dir: PathBuf,
        /// Cache directory for ACME account keys
        cache_dir: PathBuf,
        /// ACME acquisition is NOT implemented yet (ROADMAP A8). With nothing cached, `false` (the default)
        /// REFUSES to start rather than serving a self-signed certificate the operator did not ask for; `true`
        /// opts in to that fallback, which is logged at WARN on every start.
        #[serde(default)]
        allow_self_signed_fallback: bool,
        /// Where the plain-HTTP challenge responder binds while a certificate is being issued (default `0.0.0.0:80`,
        /// the port a public CA validates against).
        #[serde(default)]
        challenge_bind_address: Option<String>,
    },
}

impl Default for TlsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            cert_source: CertificateSource::SelfSigned {
                common_name: "localhost".to_string(),
                san_list: vec!["127.0.0.1".to_string(), "::1".to_string()],
                cert_dir: PathBuf::from("./certs"),
            },
            https_bind_address: None,
            force_https: false,
        }
    }
}

/// The settings of one ACME certificate request (the fields of [`CertificateSource::Acme`], borrowed).
struct AcmeRequest<'a> {
    directory_url: &'a str,
    domains: &'a [String],
    contact_email: &'a str,
    cert_dir: &'a Path,
    cache_dir: &'a Path,
    allow_self_signed_fallback: bool,
    challenge_bind: &'a str,
}

const DAY_SECS: i64 = 24 * 3600;
/// A certificate with this long or less to live is due for replacement.
const RENEWAL_WINDOW_SECS: i64 = 30 * DAY_SECS;

/// Seconds until the LEAF (the first certificate of the chain) expires; zero or less once it has.
fn seconds_left(cert_pem: &[u8]) -> Result<i64> {
    let leaf = rustls_pemfile::certs(&mut std::io::Cursor::new(cert_pem))
        .next()
        .context("No certificate found in PEM file")??;
    let (_, cert) = x509_parser::parse_x509_certificate(&leaf)
        .map_err(|e| anyhow::anyhow!("Failed to parse certificate: {}", e))?;
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)?
        .as_secs();
    Ok(cert.validity.not_after.timestamp() - i64::try_from(now)?)
}

/// Certificate manager handles all certificate operations
pub struct CertificateManager {
    config: TlsConfig,
}

impl CertificateManager {
    /// Create a new certificate manager
    pub fn new(config: TlsConfig) -> Self {
        Self { config }
    }

    /// Get or create TLS server configuration (returns cert and key PEM bytes)
    pub async fn get_server_config(&self) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
        if !self.config.enabled {
            info!("TLS disabled, running HTTP-only");
            return Ok(None);
        }

        crate::acme_issue::ensure_crypto_provider();
        let (cert_pem, key_pem) = match &self.config.cert_source {
            CertificateSource::Existing {
                cert_path,
                key_path,
            } => {
                info!("Loading existing certificate from {:?}", cert_path);
                self.load_existing_certificate(cert_path, key_path).await?
            }

            CertificateSource::SelfSigned {
                common_name,
                san_list,
                cert_dir,
            } => {
                info!(
                    "Generating or loading self-signed certificate for {}",
                    common_name
                );
                self.get_self_signed_certificate(common_name, san_list, cert_dir)
                    .await?
            }

            CertificateSource::Acme { domains, .. } => {
                info!("Getting ACME certificate for domains: {:?}", domains);
                let req = self.acme_request().context("the source is ACME")?;
                self.get_acme_certificate(req).await?
            }
        };

        Ok(Some((cert_pem, key_pem)))
    }

    /// Load existing certificate files
    async fn load_existing_certificate(
        &self,
        cert_path: &Path,
        key_path: &Path,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let cert_pem = fs::read(cert_path)
            .await
            .with_context(|| format!("Failed to read certificate file: {:?}", cert_path))?;

        let key_pem = fs::read(key_path)
            .await
            .with_context(|| format!("Failed to read private key file: {:?}", key_path))?;

        Ok((cert_pem, key_pem))
    }

    /// Get or generate self-signed certificate
    async fn get_self_signed_certificate(
        &self,
        common_name: &str,
        san_list: &[String],
        cert_dir: &Path,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let cert_path = cert_dir.join("cert.pem");
        let key_path = cert_dir.join("key.pem");

        // Check if certificate exists and is still valid
        if cert_path.exists() && key_path.exists() {
            if let Ok((cert_pem, key_pem)) =
                self.load_existing_certificate(&cert_path, &key_path).await
            {
                if self.is_certificate_valid(&cert_pem).unwrap_or(false) {
                    info!("Using existing valid self-signed certificate");
                    return Ok((cert_pem, key_pem));
                }
            }
        }

        // Generate new certificate
        info!("Generating new self-signed certificate");
        let (cert_pem, key_pem) = self.generate_self_signed_certificate(common_name, san_list)?;

        // Ensure certificate directory exists
        if let Some(parent) = cert_path.parent() {
            fs::create_dir_all(parent)
                .await
                .context("Failed to create certificate directory")?;
        }

        // Save certificate and key
        fs::write(&cert_path, &cert_pem)
            .await
            .context("Failed to write certificate file")?;

        fs::write(&key_path, &key_pem)
            .await
            .context("Failed to write private key file")?;

        info!("Self-signed certificate saved to {:?}", cert_dir);
        Ok((cert_pem, key_pem))
    }

    /// Generate a new self-signed certificate
    fn generate_self_signed_certificate(
        &self,
        common_name: &str,
        san_list: &[String],
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut params = CertificateParams::new(vec![common_name.to_string()])?;

        // Set up distinguished name
        let mut dn = DistinguishedName::new();
        dn.push(DnType::CommonName, common_name);
        dn.push(DnType::OrganizationName, "Lightbulb");
        dn.push(DnType::OrganizationalUnitName, "AI Inference");
        params.distinguished_name = dn;

        // Add Subject Alternative Names
        params.subject_alt_names = san_list
            .iter()
            .map(|san| {
                if san.parse::<std::net::IpAddr>().is_ok() {
                    SanType::IpAddress(san.parse().unwrap())
                } else {
                    SanType::DnsName(san.as_str().try_into().unwrap())
                }
            })
            .collect();

        // Set validity period (1 year)
        let now = time::OffsetDateTime::now_utc();
        params.not_before = now;
        params.not_after = now + time::Duration::days(365);

        // Generate key pair and certificate
        let key_pair = KeyPair::generate()?;
        let cert = params.self_signed(&key_pair)?;

        let cert_pem = cert.pem().into_bytes();
        let key_pem = key_pair.serialize_pem().into_bytes();

        Ok((cert_pem, key_pem))
    }

    /// Get an ACME certificate: a valid cached one, else a new one from the CA (HTTP-01, see `acme_issue`). When issuance
    /// fails the server REFUSES to start unless `allow_self_signed_fallback` is set, in which case a self-signed
    /// certificate is generated and the failure is logged at WARN.
    async fn get_acme_certificate(&self, req: AcmeRequest<'_>) -> Result<(Vec<u8>, Vec<u8>)> {
        info!(
            "Starting ACME certificate acquisition for domains: {:?}",
            req.domains
        );
        let cached = self.cached(req.cert_dir).await;
        if let Some((cert_pem, key_pem, left)) = &cached
            && *left > RENEWAL_WINDOW_SECS
        {
            info!("Using existing valid ACME certificate");
            return Ok((cert_pem.clone(), key_pem.clone()));
        }
        let issued = self
            .issue_and_store(&req, AcmeChallengeHandler::new(), false)
            .await;
        match issued {
            Ok(pair) => Ok(pair),
            Err(e) if cached.as_ref().is_some_and(|c| c.2 > 0) => {
                let (cert_pem, key_pem, left) = cached.context("checked just above")?;
                warn!(
                    "ACME renewal failed ({e:#}); serving the cached certificate, which expires in {} days",
                    left / DAY_SECS
                );
                Ok((cert_pem, key_pem))
            }
            Err(e) if req.allow_self_signed_fallback => {
                let default_domain = "localhost".to_string();
                let common_name = req.domains.first().unwrap_or(&default_domain);
                warn!(
                    "SERVING A SELF-SIGNED CERTIFICATE for {common_name} instead of an ACME one: issuance failed ({e:#}) \
                     and `allow_self_signed_fallback` is set. Clients will not trust it."
                );
                self.generate_self_signed_certificate(common_name, req.domains)
            }
            Err(e) => anyhow::bail!(
                "ACME issuance failed ({e:#}) and no valid ACME certificate is cached in {:?}, so there is no certificate \
                 to serve. Not substituting a self-signed one: set `allow_self_signed_fallback` to opt in, or use \
                 CertificateSource::Existing or SelfSigned.",
                req.cert_dir
            ),
        }
    }

    /// The cached ACME certificate, its key and the seconds it has left (zero or less once expired). `None` when either
    /// file is missing or unreadable, or the key does not belong to the certificate (a write cut off between the two).
    async fn cached(&self, cert_dir: &Path) -> Option<(Vec<u8>, Vec<u8>, i64)> {
        let (cert_pem, key_pem) = self
            .load_existing_certificate(
                &cert_dir.join("acme_cert.pem"),
                &cert_dir.join("acme_key.pem"),
            )
            .await
            .ok()?;
        crate::acme_renew::certified_key(&cert_pem, &key_pem).ok()?;
        if let Err(e) = crate::acme_issue::restrict_to_owner(&cert_dir.join("acme_key.pem")) {
            warn!("Could not make the cached ACME key owner-only: {e}");
        }
        let left = seconds_left(&cert_pem).ok()?;
        Some((cert_pem, key_pem, left))
    }

    /// Issue a certificate and write it to `cert_dir`. `responder_may_be_taken`: the running server already answers
    /// challenges from `handler`, so the challenge address being in use (by that server) is not an error.
    async fn issue_and_store(
        &self,
        req: &AcmeRequest<'_>,
        handler: AcmeChallengeHandler,
        responder_may_be_taken: bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let (cert_pem, key_pem) = self
            .issue_certificate(req, handler, responder_may_be_taken)
            .await?;
        fs::create_dir_all(req.cert_dir).await?;
        // Both are written in full before either replaces the cached one.
        let cert_new = req.cert_dir.join("acme_cert.pem.new");
        let key_new = req.cert_dir.join("acme_key.pem.new");
        fs::write(&cert_new, &cert_pem).await?;
        crate::acme_issue::write_owner_only(&key_new, &key_pem)?;
        fs::rename(&key_new, req.cert_dir.join("acme_key.pem")).await?;
        fs::rename(&cert_new, req.cert_dir.join("acme_cert.pem")).await?;
        info!("Issued a new ACME certificate for {:?}", req.domains);
        Ok((cert_pem, key_pem))
    }

    /// For a running server: the certificate it should be serving. That is the cached one while it is outside the renewal
    /// window (another process sharing `cert_dir` may have replaced it), else a newly issued one. `None` when the source
    /// is not ACME. `handler` is the one the server's router answers from.
    pub(crate) async fn renew_acme_if_due(
        &self,
        handler: &AcmeChallengeHandler,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
        let Some(req) = self.acme_request() else {
            return Ok(None);
        };
        if let Some((cert_pem, key_pem, left)) = self.cached(req.cert_dir).await
            && left > RENEWAL_WINDOW_SECS
        {
            return Ok(Some((cert_pem, key_pem)));
        }
        self.issue_and_store(&req, handler.clone(), true)
            .await
            .map(Some)
    }

    /// How long the cached ACME certificate has, for a log line.
    pub(crate) async fn acme_days_left(&self) -> String {
        let cached = match self.acme_request() {
            Some(req) => self.cached(req.cert_dir).await,
            None => None,
        };
        match cached {
            Some((.., left)) if left > 0 => format!("{} days left", left / DAY_SECS),
            Some(_) => "EXPIRED".to_string(),
            None => "no cached ACME certificate".to_string(),
        }
    }

    /// The request the configuration describes, when its source is ACME.
    fn acme_request(&self) -> Option<AcmeRequest<'_>> {
        let CertificateSource::Acme {
            directory_url,
            domains,
            contact_email,
            cert_dir,
            cache_dir,
            allow_self_signed_fallback,
            challenge_bind_address,
        } = &self.config.cert_source
        else {
            return None;
        };
        Some(AcmeRequest {
            directory_url,
            domains,
            contact_email,
            cert_dir,
            cache_dir,
            allow_self_signed_fallback: *allow_self_signed_fallback,
            challenge_bind: challenge_bind_address.as_deref().unwrap_or("0.0.0.0:80"),
        })
    }

    /// One issuance against the configured directory, with the public roots (a local test CA's root is only ever given
    /// to `acme_issue::issue` by a test).
    async fn issue_certificate(
        &self,
        req: &AcmeRequest<'_>,
        handler: AcmeChallengeHandler,
        responder_may_be_taken: bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        crate::acme_issue::issue(
            instant_acme::Account::builder()?,
            handler,
            crate::acme_issue::IssueParams {
                directory_url: req.directory_url,
                contact_email: req.contact_email,
                domains: req.domains,
                account_dir: req.cache_dir,
                challenge_bind: req.challenge_bind,
                responder_may_be_taken,
            },
        )
        .await
    }

    /// Check if certificate is still valid (not expired)
    fn is_certificate_valid(&self, cert_pem: &[u8]) -> Result<bool> {
        Ok(seconds_left(cert_pem)? > RENEWAL_WINDOW_SECS)
    }

    /// Get HTTPS bind address
    pub fn https_bind_address(&self, http_bind_address: &str) -> String {
        self.config.https_bind_address.clone().unwrap_or_else(|| {
            // Default: change port from HTTP to HTTPS
            if http_bind_address.contains(":8080") {
                http_bind_address.replace(":8080", ":8443")
            } else if http_bind_address.contains(":80") {
                http_bind_address.replace(":80", ":443")
            } else {
                format!(
                    "{}:8443",
                    http_bind_address.split(':').next().unwrap_or("0.0.0.0")
                )
            }
        })
    }

    /// Check if HTTPS should be enforced
    pub fn should_force_https(&self) -> bool {
        self.config.enabled && self.config.force_https
    }
}

/// What the redirect needs from the server, put on each plain-HTTP request.
#[derive(Clone)]
pub(crate) struct RedirectSettings {
    /// The proxy addresses whose `X-Forwarded-Proto` is believed, beside loopback.
    pub trusted_proxies: std::sync::Arc<[std::net::IpAddr]>,
    /// The port the HTTPS listener is on.
    pub https_port: u16,
}

/// The `https://` URL for `request`: the host it asked for, on the HTTPS port. `None` when it names no usable host.
fn https_target(request: &axum::extract::Request) -> Option<String> {
    let uri = request.uri();
    let named = match uri.authority() {
        Some(authority) => authority.as_str(),
        None => request.headers().get("host")?.to_str().ok()?,
    };
    if named.contains('@') {
        return None;
    }
    let authority: axum::http::uri::Authority = named.parse().ok()?;
    let host = authority.host();
    if host.is_empty() {
        return None;
    }
    let port = request
        .extensions()
        .get::<RedirectSettings>()
        .map_or(443, |s| s.https_port);
    let port = if port == 443 {
        String::new()
    } else {
        format!(":{port}")
    };
    let path = uri.path_and_query().map_or("/", |pq| pq.as_str());
    Some(format!("https://{host}{port}{path}"))
}

/// Whether the request's peer is loopback or a listed proxy. `false` when the server did not record the peer.
fn from_trusted_peer(request: &axum::extract::Request) -> bool {
    let extensions = request.extensions();
    let Some(peer) = extensions.get::<axum::extract::ConnectInfo<std::net::SocketAddr>>() else {
        return false;
    };
    let ip = peer.0.ip().to_canonical();
    ip.is_loopback()
        || extensions
            .get::<RedirectSettings>()
            .is_some_and(|s| s.trusted_proxies.iter().any(|p| p.to_canonical() == ip))
}

/// HTTPS redirect middleware
///
/// Layer it on the plain-HTTP listener only. A single `X-Forwarded-Proto: https` (or an `https` request target) lets a
/// request through only when its peer is loopback or a listed proxy; the peer is read
/// from `ConnectInfo<SocketAddr>`, so a router served without it redirects such requests too.
///
/// The redirect target is the host the request named, on the HTTPS listener's port (443 when the server did not record
/// it). A request that names no usable host gets `400 Bad Request`.
pub async fn https_redirect_middleware(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::{IntoResponse, Redirect};

    // A trusted peer says the client reached it over HTTPS: an `https` request target, or exactly one
    // `X-Forwarded-Proto`, which is `https`.
    if from_trusted_peer(&request) {
        let mut protos = request.headers().get_all("x-forwarded-proto").iter();
        let forwarded = protos.next().is_some_and(|p| p == "https") && protos.next().is_none();
        if forwarded || request.uri().scheme_str() == Some("https") {
            return next.run(request).await;
        }
    }

    match https_target(&request) {
        Some(target) => Redirect::permanent(&target).into_response(),
        None => axum::http::StatusCode::BAD_REQUEST.into_response(),
    }
}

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

/// The routers of the two TLS listeners, `(plain HTTP, HTTPS)`. `force_https` redirects only requests that arrive over
/// HTTP, so its layer goes on the first router alone.
pub fn listener_apps<S>(
    app: axum::Router<S>,
    force_https: bool,
    trusted_proxies: &[std::net::IpAddr],
    https_port: u16,
    acme: Option<&AcmeChallengeHandler>,
) -> (axum::Router<S>, axum::Router<S>)
where
    S: Clone + Send + Sync + 'static,
{
    let http = if force_https {
        app.clone()
            .layer(axum::middleware::from_fn(https_redirect_middleware))
            .layer(axum::Extension(RedirectSettings {
                trusted_proxies: trusted_proxies.into(),
                https_port,
            }))
    } else {
        app.clone()
    };
    match acme {
        Some(handler) => (
            with_acme_challenge(http, handler.clone()),
            with_acme_challenge(app, handler.clone()),
        ),
        None => (http, app),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::ConnectInfo;
    use tempfile::TempDir;
    use x509_parser::prelude::*;

    /// Helper to decode PEM to DER for testing
    fn pem_to_der(pem: &[u8]) -> Vec<u8> {
        let pem_str = std::str::from_utf8(pem).unwrap();
        // Parse PEM and extract DER data (skip the BEGIN/END lines and decode base64)
        let lines: Vec<&str> = pem_str
            .lines()
            .filter(|line| !line.starts_with("-----"))
            .collect();
        let base64_str = lines.join("");
        use base64::Engine;
        base64::engine::general_purpose::STANDARD
            .decode(base64_str)
            .unwrap()
    }

    fn acme_config(dir: &Path, allow: bool) -> TlsConfig {
        TlsConfig {
            enabled: true,
            cert_source: CertificateSource::Acme {
                directory_url: "https://acme.invalid/directory".to_string(),
                domains: vec!["example.test".to_string()],
                contact_email: "ops@example.test".to_string(),
                cert_dir: dir.to_path_buf(),
                cache_dir: dir.to_path_buf(),
                allow_self_signed_fallback: allow,
                // A port the test can always bind: the CA address does not resolve, so issuance fails before any validation.
                challenge_bind_address: Some("127.0.0.1:0".to_string()),
            },
            https_bind_address: None,
            force_https: false,
        }
    }

    /// ACME is not implemented, so a configured ACME source with nothing cached must REFUSE rather than serve a
    /// self-signed certificate the operator never asked for (it used to fall back, with only a log line).
    #[tokio::test]
    async fn acme_without_a_cached_certificate_refuses_to_serve_self_signed() {
        let dir = TempDir::new().unwrap();
        let manager = CertificateManager::new(acme_config(dir.path(), false));
        let Err(err) = manager.get_server_config().await else {
            panic!("ACME is unimplemented: it must not hand back a self-signed certificate");
        };
        assert!(
            err.to_string().contains("allow_self_signed_fallback"),
            "{err}"
        );
        assert!(
            !dir.path().join("cert.pem").exists(),
            "nothing may be generated on refusal"
        );
    }

    /// The opt-in keeps today's behaviour for whoever asked for it: a self-signed certificate for the first domain.
    #[tokio::test]
    async fn acme_with_the_opt_in_serves_a_self_signed_certificate() {
        let dir = TempDir::new().unwrap();
        let manager = CertificateManager::new(acme_config(dir.path(), true));
        let (cert_pem, _key) = manager.get_server_config().await.unwrap().unwrap();
        let der = pem_to_der(&cert_pem);
        let (_, cert) = parse_x509_certificate(&der).unwrap();
        let cn = cert.subject().iter_common_name().next().unwrap();
        assert_eq!(cn.as_str().unwrap(), "example.test");
    }

    /// A valid cached ACME certificate is served with or without the opt-in: the refusal is only for "nothing to serve".
    #[tokio::test]
    async fn acme_serves_a_valid_cached_certificate_without_the_opt_in() {
        let dir = TempDir::new().unwrap();
        let seed = CertificateManager::new(acme_config(dir.path(), false));
        let (cert, key) = seed
            .generate_self_signed_certificate("example.test", &["example.test".to_string()])
            .unwrap();
        std::fs::write(dir.path().join("acme_cert.pem"), &cert).unwrap();
        std::fs::write(dir.path().join("acme_key.pem"), &key).unwrap();
        let served = seed.get_server_config().await.unwrap().unwrap();
        assert_eq!(
            served.0, cert,
            "the cached certificate must be what is served"
        );
    }

    /// The flag defaults to false when a config file predates it.
    #[test]
    fn the_fallback_flag_defaults_to_refusing() {
        let json = r#"{"type":"Acme","directory_url":"u","domains":["d"],"contact_email":"e","cert_dir":"c","cache_dir":"k"}"#;
        let src: CertificateSource = serde_json::from_str(json).unwrap();
        let CertificateSource::Acme {
            allow_self_signed_fallback,
            ..
        } = src
        else {
            panic!("not an Acme source");
        };
        assert!(!allow_self_signed_fallback);
    }

    #[tokio::test]
    async fn test_self_signed_certificate_generation() {
        let temp_dir = TempDir::new().unwrap();

        let config = TlsConfig {
            enabled: true,
            cert_source: CertificateSource::SelfSigned {
                common_name: "test.localhost".to_string(),
                san_list: vec!["127.0.0.1".to_string(), "test.localhost".to_string()],
                cert_dir: temp_dir.path().to_path_buf(),
            },
            https_bind_address: None,
            force_https: false,
        };

        let manager = CertificateManager::new(config);
        let result = manager.get_server_config().await.unwrap();

        assert!(result.is_some());
        let (cert_pem, key_pem) = result.unwrap();

        // Verify certificate and key were returned
        assert!(!cert_pem.is_empty());
        assert!(!key_pem.is_empty());

        // Verify files were created
        let cert_path = temp_dir.path().join("cert.pem");
        let key_path = temp_dir.path().join("key.pem");

        assert!(cert_path.exists());
        assert!(key_path.exists());

        // Parse and verify certificate details (convert PEM to DER first)
        let cert_der = pem_to_der(&cert_pem);
        let (_, cert) = parse_x509_certificate(&cert_der).unwrap();

        // Verify common name
        let common_name = cert.subject().iter_common_name().next().unwrap();
        assert_eq!(common_name.as_str().unwrap(), "test.localhost");

        // Verify validity period (should be ~365 days)
        let validity_duration =
            cert.validity().not_after.timestamp() - cert.validity().not_before.timestamp();
        let days = validity_duration / (24 * 3600);
        assert!(
            days >= 364 && days <= 366,
            "Certificate should be valid for ~365 days"
        );

        // Verify SAN extension exists
        let san_ext = cert
            .extensions()
            .iter()
            .find(|ext| ext.oid == x509_parser::oid_registry::OID_X509_EXT_SUBJECT_ALT_NAME);
        assert!(san_ext.is_some(), "Certificate should have SAN extension");
    }

    #[tokio::test]
    async fn test_certificate_caching() {
        let temp_dir = TempDir::new().unwrap();

        let config = TlsConfig {
            enabled: true,
            cert_source: CertificateSource::SelfSigned {
                common_name: "cache.test".to_string(),
                san_list: vec!["cache.test".to_string()],
                cert_dir: temp_dir.path().to_path_buf(),
            },
            https_bind_address: None,
            force_https: false,
        };

        let manager = CertificateManager::new(config.clone());

        // First generation
        let result1 = manager.get_server_config().await.unwrap();
        assert!(result1.is_some());
        let (cert1, _) = result1.unwrap();

        // Parse first certificate to get serial number
        let cert1_der = pem_to_der(&cert1);
        let (_, parsed_cert1) = parse_x509_certificate(&cert1_der).unwrap();
        let serial1 = parsed_cert1.serial.to_bytes_be();

        // Second call should use cached certificate
        let manager2 = CertificateManager::new(config);
        let result2 = manager2.get_server_config().await.unwrap();
        assert!(result2.is_some());
        let (cert2, _) = result2.unwrap();

        // Parse second certificate to get serial number
        let cert2_der = pem_to_der(&cert2);
        let (_, parsed_cert2) = parse_x509_certificate(&cert2_der).unwrap();
        let serial2 = parsed_cert2.serial.to_bytes_be();

        // Certificates should have same serial number (cached)
        assert_eq!(
            serial1, serial2,
            "Cached certificate should have same serial number"
        );
    }

    /// A CA answers with a CHAIN; validity is the leaf's. Six name lengths, so that the leaf block's base64 is padded in
    /// some and not in others.
    #[test]
    fn a_cached_chain_is_read_the_same_whether_or_not_its_base64_is_padded() {
        let manager = CertificateManager::new(TlsConfig::default());
        for i in 1..=6 {
            let name = format!("{}.test", "n".repeat(i));
            let (mut chain, _) = manager
                .generate_self_signed_certificate(&name, std::slice::from_ref(&name))
                .unwrap();
            let (issuer, _) = manager
                .generate_self_signed_certificate("issuer.test", &["issuer.test".to_string()])
                .unwrap();
            chain.extend_from_slice(&issuer);
            assert!(
                matches!(manager.is_certificate_valid(&chain), Ok(true)),
                "chain with a {i}-letter leaf name was not read as valid"
            );
        }
    }

    /// A cached ACME certificate of `days` from now, in `dir`.
    fn seed_cached(dir: &Path, days: i64) -> Vec<u8> {
        let key = KeyPair::generate().unwrap();
        let mut params = CertificateParams::new(vec!["example.test".to_string()]).unwrap();
        params.not_before = ::time::OffsetDateTime::now_utc() - ::time::Duration::days(60);
        params.not_after = ::time::OffsetDateTime::now_utc() + ::time::Duration::days(days);
        let cert = params.self_signed(&key).unwrap().pem().into_bytes();
        std::fs::write(dir.join("acme_cert.pem"), &cert).unwrap();
        std::fs::write(dir.join("acme_key.pem"), key.serialize_pem()).unwrap();
        cert
    }

    /// The directory does not resolve, so every issuance attempted here fails: an `Err` means one WAS attempted.
    #[tokio::test]
    async fn renewal_is_attempted_only_inside_the_window_and_a_failure_keeps_the_files() {
        let dir = TempDir::new().unwrap();
        let manager = CertificateManager::new(acme_config(dir.path(), false));
        let handler = AcmeChallengeHandler::new();
        let fresh = seed_cached(dir.path(), 31);
        let kept = manager.renew_acme_if_due(&handler).await.unwrap();
        assert_eq!(kept.unwrap().0, fresh);
        let old = seed_cached(dir.path(), 29);
        assert!(manager.renew_acme_if_due(&handler).await.is_err());
        assert_eq!(
            std::fs::read(dir.path().join("acme_cert.pem")).unwrap(),
            old
        );
    }

    /// Inside the window but not expired: a start whose renewal fails serves what it has instead of refusing. Expired:
    /// it refuses.
    #[tokio::test]
    async fn a_start_with_a_failing_renewal_serves_the_unexpired_certificate_only() {
        let dir = TempDir::new().unwrap();
        let manager = CertificateManager::new(acme_config(dir.path(), false));
        let due = seed_cached(dir.path(), 10);
        assert_eq!(manager.get_server_config().await.unwrap().unwrap().0, due);
        seed_cached(dir.path(), -1);
        assert!(manager.get_server_config().await.is_err());
    }

    #[tokio::test]
    async fn test_disabled_tls() {
        let config = TlsConfig {
            enabled: false,
            ..Default::default()
        };

        let manager = CertificateManager::new(config);
        let server_config = manager.get_server_config().await.unwrap();

        assert!(server_config.is_none());
    }

    #[tokio::test]
    async fn test_certificate_validation() {
        let temp_dir = TempDir::new().unwrap();

        // Create a valid certificate
        let config = TlsConfig {
            enabled: true,
            cert_source: CertificateSource::SelfSigned {
                common_name: "validation.test".to_string(),
                san_list: vec!["validation.test".to_string()],
                cert_dir: temp_dir.path().to_path_buf(),
            },
            https_bind_address: None,
            force_https: false,
        };

        let manager = CertificateManager::new(config);
        let result = manager.get_server_config().await.unwrap();
        let (cert_pem, _) = result.unwrap();

        // Verify certificate is valid (pass PEM directly)
        assert!(manager.is_certificate_valid(&cert_pem).unwrap());
    }

    #[test]
    fn test_https_bind_address() {
        let config = TlsConfig {
            enabled: true,
            cert_source: CertificateSource::SelfSigned {
                common_name: "test".to_string(),
                san_list: vec![],
                cert_dir: PathBuf::from("/tmp"),
            },
            https_bind_address: None,
            force_https: false,
        };

        let manager = CertificateManager::new(config);

        // Test port 8080 -> 8443
        assert_eq!(manager.https_bind_address("0.0.0.0:8080"), "0.0.0.0:8443");

        // Test port 80 -> 443
        assert_eq!(manager.https_bind_address("0.0.0.0:80"), "0.0.0.0:443");

        // Test custom port
        assert_eq!(manager.https_bind_address("0.0.0.0:3000"), "0.0.0.0:8443");
    }

    #[test]
    fn test_should_force_https() {
        let config_no_force = TlsConfig {
            enabled: true,
            cert_source: CertificateSource::SelfSigned {
                common_name: "test".to_string(),
                san_list: vec![],
                cert_dir: PathBuf::from("/tmp"),
            },
            https_bind_address: None,
            force_https: false,
        };

        let manager = CertificateManager::new(config_no_force);
        assert!(!manager.should_force_https());

        let config_force = TlsConfig {
            enabled: true,
            force_https: true,
            ..Default::default()
        };

        let manager_force = CertificateManager::new(config_force);
        assert!(manager_force.should_force_https());
    }

    // Middleware tests
    use axum::{
        Router,
        body::Body,
        http::{Request, StatusCode, header},
        middleware::{self, Next},
        response::Response,
        routing::get,
    };
    use tower::ServiceExt;

    async fn handler() -> &'static str {
        "OK"
    }

    #[tokio::test]
    async fn test_redirect_middleware_http_to_https() {
        let app = Router::new()
            .route("/test", get(handler))
            .layer(middleware::from_fn(super::https_redirect_middleware));

        let request = Request::builder()
            .uri("http://example.com/test")
            .body(Body::empty())
            .unwrap();

        let response = app.oneshot(request).await.unwrap();

        assert_eq!(response.status(), StatusCode::PERMANENT_REDIRECT);
        assert_eq!(
            response.headers().get(header::LOCATION).unwrap(),
            "https://example.com/test"
        );
    }

    fn app_with_redirect_and_challenge(handler: AcmeChallengeHandler) -> Router {
        let app = Router::new()
            .route("/test", get(handler_ok))
            .layer(middleware::from_fn(super::https_redirect_middleware));
        super::with_acme_challenge(app, handler)
    }

    async fn handler_ok() -> &'static str {
        "ok"
    }

    async fn get_plain_http(app: Router, path: &str) -> (StatusCode, String) {
        let request = Request::builder()
            .uri(format!("http://example.com{path}"))
            .body(Body::empty())
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
            .await
            .unwrap();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    /// The CA validates over PLAIN HTTP, so a known token must be answered, not redirected to HTTPS.
    #[tokio::test]
    async fn a_known_challenge_token_is_answered_over_plain_http_not_redirected() {
        let handler = AcmeChallengeHandler::new();
        handler.add_challenge("tok123".into(), "tok123.keyauth".into());
        let (status, body) = get_plain_http(
            app_with_redirect_and_challenge(handler),
            "/.well-known/acme-challenge/tok123",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "tok123.keyauth");
    }

    /// An unknown token is a 404 (never a redirect, never served by the app), and no other path loses its redirect.
    #[tokio::test]
    async fn an_unknown_token_is_404_and_every_other_path_still_redirects() {
        let handler = AcmeChallengeHandler::new();
        let (status, _) = get_plain_http(
            app_with_redirect_and_challenge(handler.clone()),
            "/.well-known/acme-challenge/nope",
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) =
            get_plain_http(app_with_redirect_and_challenge(handler.clone()), "/test").await;
        assert_eq!(
            status,
            StatusCode::PERMANENT_REDIRECT,
            "an ordinary path must still be redirected"
        );
        let (status, _) = get_plain_http(
            app_with_redirect_and_challenge(handler),
            "/.well-known/other",
        )
        .await;
        assert_eq!(
            status,
            StatusCode::PERMANENT_REDIRECT,
            "only the acme-challenge prefix is exempt"
        );
    }

    /// A request as a listener sees one over HTTP/1.1: a path-only URI.
    async fn status_of(app: Router, path: &str) -> StatusCode {
        let request = Request::builder()
            .uri(path)
            .header("host", "example.test")
            .body(Body::empty())
            .unwrap();
        app.oneshot(request).await.unwrap().status()
    }

    #[tokio::test]
    async fn force_https_redirects_only_requests_that_arrive_over_http() {
        let routes = || Router::new().route("/test", get(handler_ok));
        let (http, https) = super::listener_apps(routes(), true, &[], 8443, None);
        assert_eq!(status_of(https, "/test").await, StatusCode::OK);
        assert_eq!(
            status_of(http, "/test").await,
            StatusCode::PERMANENT_REDIRECT
        );
        let (http, _) = super::listener_apps(routes(), false, &[], 8443, None);
        assert_eq!(status_of(http, "/test").await, StatusCode::OK);
    }

    #[tokio::test]
    async fn the_listener_apps_are_given_the_listed_proxies() {
        let listed = ["203.0.113.7".parse().unwrap()];
        let routes = Router::new().route("/test", get(handler_ok));
        let (http, _) = super::listener_apps(routes, true, &listed, 8443, None);
        let mut request = Request::builder()
            .uri("/test")
            .header("x-forwarded-proto", "https")
            .body(Body::empty())
            .unwrap();
        let peer = std::net::SocketAddr::from(([203, 0, 113, 7], 4000));
        request.extensions_mut().insert(ConnectInfo(peer));
        assert_eq!(
            http.oneshot(request).await.unwrap().status(),
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn the_redirect_names_the_requested_host_and_the_https_port() {
        for (https_port, host, expected) in [
            (
                8443,
                "example.test:8080",
                Some("https://example.test:8443/a?b=1"),
            ),
            (443, "example.test", Some("https://example.test/a?b=1")),
            (8443, "[::1]:8080", Some("https://[::1]:8443/a?b=1")),
            (8443, "someone@example.test", None),
            (8443, "", None),
        ] {
            let routes = Router::new().route("/a", get(handler_ok));
            let (http, _) = super::listener_apps(routes, true, &[], https_port, None);
            let mut request = Request::builder().uri("/a?b=1");
            if !host.is_empty() {
                request = request.header("host", host);
            }
            let response = http
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            match expected {
                Some(target) => assert_eq!(response.headers()["location"], target, "{host}"),
                None => assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{host}"),
            }
        }
    }

    #[tokio::test]
    async fn what_an_untrusted_peer_writes_does_not_skip_the_redirect() {
        for (peer, uri, protos, expected) in [
            (
                [198, 51, 100, 1],
                "https://example.test/test",
                &[][..],
                StatusCode::PERMANENT_REDIRECT,
            ),
            (
                [127, 0, 0, 1],
                "/test",
                &["https", "http"][..],
                StatusCode::PERMANENT_REDIRECT,
            ),
            ([127, 0, 0, 1], "/test", &["https"][..], StatusCode::OK),
        ] {
            let routes = Router::new().route("/test", get(handler_ok));
            let (http, _) = super::listener_apps(routes, true, &[], 8443, None);
            let mut request = Request::builder()
                .uri(uri)
                .header("host", "example.test")
                .extension(ConnectInfo(std::net::SocketAddr::from((peer, 4000))));
            for proto in protos {
                request = request.header("x-forwarded-proto", *proto);
            }
            let response = http
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), expected, "{uri} {protos:?}");
        }
    }

    #[tokio::test]
    async fn test_redirect_middleware_https_passthrough() {
        let app = Router::new()
            .route("/test", get(handler))
            .layer(middleware::from_fn(super::https_redirect_middleware));

        let request = Request::builder()
            .uri("https://example.com/test")
            .extension(ConnectInfo(std::net::SocketAddr::from((
                [127, 0, 0, 1],
                4000,
            ))))
            .body(Body::empty())
            .unwrap();

        let response = app.oneshot(request).await.unwrap();

        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_redirect_middleware_x_forwarded_proto() {
        let app = Router::new()
            .route("/test", get(handler))
            .layer(middleware::from_fn(super::https_redirect_middleware));

        let request = Request::builder()
            .uri("http://example.com/test")
            .header("x-forwarded-proto", "https")
            .extension(ConnectInfo(std::net::SocketAddr::from((
                [127, 0, 0, 1],
                4000,
            ))))
            .body(Body::empty())
            .unwrap();

        let response = app.oneshot(request).await.unwrap();

        // Should pass through because X-Forwarded-Proto indicates HTTPS
        assert_eq!(response.status(), StatusCode::OK);
    }

    /// The status of a plain-HTTP request from `peer` that says it was forwarded from HTTPS.
    async fn forwarded_from(peer: &str, listed: &[std::net::IpAddr]) -> StatusCode {
        let app = Router::new()
            .route("/test", get(handler))
            .layer(middleware::from_fn(super::https_redirect_middleware))
            .layer(axum::Extension(super::RedirectSettings {
                trusted_proxies: listed.into(),
                https_port: 443,
            }));
        let mut request = Request::builder()
            .uri("/test")
            .header("host", "example.test")
            .header("x-forwarded-proto", "https")
            .body(Body::empty())
            .unwrap();
        let peer: std::net::SocketAddr = peer.parse().unwrap();
        request.extensions_mut().insert(ConnectInfo(peer));
        app.oneshot(request).await.unwrap().status()
    }

    #[tokio::test]
    async fn the_forwarded_protocol_header_counts_only_from_loopback_or_a_listed_proxy() {
        let listed = ["203.0.113.7".parse().unwrap()];
        assert_eq!(
            forwarded_from("198.51.100.1:4000", &listed).await,
            StatusCode::PERMANENT_REDIRECT
        );
        for peer in [
            "127.0.0.1:4000",
            "[::1]:4000",
            "[::ffff:127.0.0.1]:4000",
            "203.0.113.7:4000",
            "[::ffff:203.0.113.7]:4000",
        ] {
            assert_eq!(
                forwarded_from(peer, &listed).await,
                StatusCode::OK,
                "{peer}"
            );
        }
    }

    #[tokio::test]
    async fn test_redirect_middleware_preserves_path_and_query() {
        let app = Router::new()
            .route("/api/endpoint", get(handler))
            .layer(middleware::from_fn(super::https_redirect_middleware));

        let request = Request::builder()
            .uri("http://api.example.com/api/endpoint?key=value&foo=bar")
            .body(Body::empty())
            .unwrap();

        let response = app.oneshot(request).await.unwrap();

        assert_eq!(response.status(), StatusCode::PERMANENT_REDIRECT);
        let location = response.headers().get(header::LOCATION).unwrap();
        assert_eq!(
            location.to_str().unwrap(),
            "https://api.example.com/api/endpoint?key=value&foo=bar"
        );
    }
}
