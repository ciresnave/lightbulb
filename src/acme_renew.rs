// SPDX-License-Identifier: MIT OR Apache-2.0
//! ACME renewal while running (ROADMAP A8, `docs/A8-ACME-DESIGN.md` slice 3).
//!
//! The server's certificate sits behind [`SwappableCert`], so a renewed one is served to new handshakes without a restart.
//! [`renew_forever`] asks the manager for a replacement when the cached certificate is inside the renewal window. A failed
//! renewal keeps serving the current certificate and is retried.

use std::io::Cursor;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use anyhow::{Context, Result};
use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::CertifiedKey;

use crate::tls::{AcmeChallengeHandler, CertificateManager};

/// How often a running server looks at its certificate.
const CHECK_EVERY: Duration = Duration::from_secs(12 * 3600);
/// How soon a failed renewal is tried again.
const RETRY_AFTER: Duration = Duration::from_secs(3600);

/// The longest one renewal attempt may take.
const ATTEMPT_LIMIT: Duration = Duration::from_secs(600);

/// A certificate chain and its key as rustls wants them; refuses a key that does not belong to the certificate.
pub(crate) fn certified_key(cert_pem: &[u8], key_pem: &[u8]) -> Result<CertifiedKey> {
    crate::acme_issue::ensure_crypto_provider();
    let certs = rustls_pemfile::certs(&mut Cursor::new(cert_pem)).collect::<Result<Vec<_>, _>>()?;
    anyhow::ensure!(!certs.is_empty(), "No certificate found in PEM file");
    let key = rustls_pemfile::private_key(&mut Cursor::new(key_pem))?
        .context("No private key found in PEM file")?;
    Ok(CertifiedKey::from_der(
        certs,
        key,
        &rustls::crypto::ring::default_provider(),
    )?)
}

/// The certificate new handshakes are answered with.
#[derive(Debug)]
pub(crate) struct SwappableCert(RwLock<Arc<CertifiedKey>>);

impl SwappableCert {
    pub(crate) fn new(key: CertifiedKey) -> Self {
        Self(RwLock::new(Arc::new(key)))
    }

    /// Serve `key` from the next handshake on. `false` when its chain is the one already served.
    pub(crate) fn swap(&self, key: CertifiedKey) -> bool {
        // A poisoned lock still holds a whole `Arc`: there is no half-written state to refuse.
        let mut served = self.0.write().unwrap_or_else(|e| e.into_inner());
        let changed = served.cert != key.cert;
        *served = Arc::new(key);
        changed
    }

    fn current(&self) -> Arc<CertifiedKey> {
        self.0.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl ResolvesServerCert for SwappableCert {
    fn resolve(&self, _hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.current())
    }
}

/// One look at the certificate: swap in a replacement when there is one. Returns how long to wait before the next look.
async fn renew_once(
    manager: &CertificateManager,
    handler: &AcmeChallengeHandler,
    serving: &SwappableCert,
) -> Duration {
    let renewed = tokio::time::timeout(ATTEMPT_LIMIT, manager.renew_acme_if_due(handler))
        .await
        .unwrap_or_else(|_| Err(anyhow::anyhow!("the attempt did not finish in time")))
        .and_then(|new| new.map(|(c, k)| certified_key(&c, &k)).transpose());
    match renewed {
        Ok(Some(key)) => {
            if serving.swap(key) {
                tracing::info!("A replacement ACME certificate is now being served");
            }
            CHECK_EVERY
        }
        Ok(None) => CHECK_EVERY,
        Err(e) => {
            tracing::error!(
                "ACME renewal failed; still serving the current certificate ({}): {e:#}",
                manager.acme_days_left().await
            );
            RETRY_AFTER
        }
    }
}

/// Renew for as long as the server runs.
pub(crate) async fn renew_forever(
    manager: CertificateManager,
    handler: AcmeChallengeHandler,
    serving: Arc<SwappableCert>,
) {
    loop {
        let wait = renew_once(&manager, &handler, &serving).await;
        tokio::time::sleep(wait).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::pki_types::{CertificateDer, ServerName};

    fn pair(name: &str) -> (Vec<u8>, Vec<u8>) {
        let made = rcgen::generate_simple_self_signed(vec![name.to_string()]).unwrap();
        (
            made.cert.pem().into_bytes(),
            made.signing_key.serialize_pem().into_bytes(),
        )
    }

    fn der(cert_pem: &[u8]) -> CertificateDer<'static> {
        rustls_pemfile::certs(&mut Cursor::new(cert_pem))
            .next()
            .unwrap()
            .unwrap()
    }

    /// The certificate a client is shown by a real handshake against `config`, trusting every cert in `trusted`.
    async fn shown(
        config: Arc<rustls::ServerConfig>,
        trusted: &[&[u8]],
    ) -> CertificateDer<'static> {
        let mut roots = rustls::RootCertStore::empty();
        for pem in trusted {
            roots.add(der(pem)).unwrap();
        }
        let client = rustls::ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth();
        let (near, far) = tokio::io::duplex(16 * 1024);
        let server = tokio::spawn(tokio_rustls::TlsAcceptor::from(config).accept(far));
        let stream = tokio_rustls::TlsConnector::from(Arc::new(client))
            .connect(ServerName::try_from("localhost").unwrap(), near)
            .await
            .unwrap();
        server.await.unwrap().unwrap();
        stream.get_ref().1.peer_certificates().unwrap()[0].clone()
    }

    #[tokio::test]
    async fn a_swapped_certificate_is_what_the_next_handshake_shows() {
        let (old_cert, old_key) = pair("localhost");
        let (new_cert, new_key) = pair("localhost");
        let serving = Arc::new(SwappableCert::new(
            certified_key(&old_cert, &old_key).unwrap(),
        ));
        let config = Arc::new(
            rustls::ServerConfig::builder()
                .with_no_client_auth()
                .with_cert_resolver(serving.clone()),
        );
        let trusted: [&[u8]; 2] = [&old_cert, &new_cert];
        assert_eq!(shown(config.clone(), &trusted).await, der(&old_cert));
        assert!(serving.swap(certified_key(&new_cert, &new_key).unwrap()));
        assert!(!serving.swap(certified_key(&new_cert, &new_key).unwrap()));
        assert_eq!(shown(config, &trusted).await, der(&new_cert));
    }

    #[test]
    fn a_key_that_does_not_belong_to_the_certificate_is_refused() {
        let (cert, key) = pair("localhost");
        let (_, other_key) = pair("localhost");
        assert!(certified_key(&cert, &key).is_ok());
        assert!(certified_key(&cert, &other_key).is_err());
    }
}
