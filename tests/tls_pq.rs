//! TLS connections use a post-quantum key exchange, in both directions.
#![cfg(all(
    feature = "tls",
    feature = "x509",
    feature = "server",
    feature = "grpc"
))]

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use corrosive_agents::prelude::*;
use corrosive_agents::{grpc, server};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::rustls::crypto::{aws_lc_rs, CryptoProvider};
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use tokio_rustls::rustls::{ClientConfig, NamedGroup, RootCertStore, ServerConfig};
use tokio_rustls::{TlsAcceptor, TlsConnector};

struct Certificate {
    pem: String,
    der: CertificateDer<'static>,
    key: rcgen::KeyPair,
}

fn certificate() -> Certificate {
    let made = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
    Certificate {
        pem: made.cert.pem(),
        der: made.cert.der().clone(),
        key: made.signing_key,
    }
}

async fn unused_address() -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    listener.local_addr().unwrap()
}

/// Connect as an ordinary rustls client and report the key exchange group.
async fn negotiated_group(
    address: SocketAddr,
    certificate: &Certificate,
    alpn: &str,
) -> NamedGroup {
    let mut roots = RootCertStore::empty();
    roots.add(certificate.der.clone()).unwrap();
    let mut config = ClientConfig::builder_with_provider(Arc::new(aws_lc_rs::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.alpn_protocols = vec![alpn.into()];
    let socket = loop {
        match TcpStream::connect(address).await {
            Ok(socket) => break socket,
            Err(_) => tokio::time::sleep(Duration::from_millis(20)).await,
        }
    };
    let name = ServerName::try_from("localhost").unwrap();
    let stream = TlsConnector::from(Arc::new(config))
        .connect(name, socket)
        .await
        .unwrap();
    let group = stream.get_ref().1.negotiated_key_exchange_group();
    group.unwrap().name()
}

#[tokio::test]
async fn servers_prefer_a_post_quantum_key_exchange() {
    let certificate = certificate();
    let tls = || TlsConfig::from_pem(certificate.pem.clone(), certificate.key.serialize_pem());
    let agent = Agent::builder().name("tls").version("1.0.0");
    let agent = Arc::new(agent.build().unwrap());

    let (rest, rpc) = (unused_address().await, unused_address().await);
    let (rest_agent, rest_tls) = (Arc::clone(&agent), tls());
    tokio::spawn(async move {
        server::serve_tls(rest_agent, rest, &rest_tls)
            .await
            .unwrap()
    });
    let rpc_tls = tls();
    tokio::spawn(async move { grpc::serve_tls(agent, rpc, &rpc_tls).await.unwrap() });

    let connect = async {
        assert_eq!(
            negotiated_group(rest, &certificate, "http/1.1").await,
            NamedGroup::X25519MLKEM768
        );
        assert_eq!(
            negotiated_group(rpc, &certificate, "h2").await,
            NamedGroup::X25519MLKEM768
        );
    };
    tokio::time::timeout(Duration::from_secs(20), connect)
        .await
        .expect("TLS servers did not start");
}

#[tokio::test]
async fn outbound_requests_offer_a_post_quantum_key_exchange() {
    let certificate = certificate();
    // A server that accepts nothing else.
    let mut provider: CryptoProvider = aws_lc_rs::default_provider();
    provider
        .kx_groups
        .retain(|group| group.name() == NamedGroup::X25519MLKEM768);
    assert_eq!(provider.kx_groups.len(), 1);
    let key = PrivateKeyDer::try_from(certificate.key.serialize_der()).unwrap();
    let config = ServerConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![certificate.der.clone()], key)
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        let acceptor = TlsAcceptor::from(Arc::new(config));
        let mut stream = acceptor.accept(socket).await.unwrap();
        let _ = stream.read(&mut [0; 4096]).await.unwrap();
        let reply = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
        stream.write_all(reply).await.unwrap();
        stream.shutdown().await.unwrap();
    });

    let root = reqwest::Certificate::from_pem(certificate.pem.as_bytes()).unwrap();
    let client = reqwest::Client::builder()
        .tls_certs_only([root])
        .build()
        .unwrap();
    let response = client.get(format!("https://localhost:{port}/")).send();
    assert_eq!(response.await.unwrap().text().await.unwrap(), "ok");
}
