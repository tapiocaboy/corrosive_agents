//! MCP protocol negotiation: the stateless 2026-07-28 protocol, the fallback to
//! the `initialize` handshake, and the details of both transports.

mod common;

use std::sync::{Arc, Mutex};

use common::{mock_server, MockRequest, MockResponse};
use corrosive_agents::prelude::*;
use serde_json::{json, Value};

type Log = Arc<Mutex<Vec<MockRequest>>>;

fn result(id: &Value, result: Value) -> MockResponse {
    MockResponse::json(200, json!({ "jsonrpc": "2.0", "id": id, "result": result }))
}

fn error(status: u16, id: &Value, error: Value) -> MockResponse {
    MockResponse::json(
        status,
        json!({ "jsonrpc": "2.0", "id": id, "error": error }),
    )
}

/// A strict 2026-07-28 server that logs its requests.
fn modern(request: &MockRequest) -> MockResponse {
    let body = request.json();
    let id = &body["id"];
    let method = body["method"].as_str().unwrap();
    let params = &body["params"];

    let meta = &params["_meta"];
    assert_eq!(
        meta["io.modelcontextprotocol/protocolVersion"],
        "2026-07-28"
    );
    assert_eq!(
        meta["io.modelcontextprotocol/clientInfo"]["name"],
        "corrosive_agents"
    );
    assert!(meta["io.modelcontextprotocol/clientCapabilities"].is_object());
    assert_eq!(request.header("mcp-protocol-version"), Some("2026-07-28"));
    assert_eq!(request.header("mcp-method"), Some(method));
    assert_eq!(request.header("mcp-session-id"), None);

    match method {
        "server/discover" => result(
            id,
            json!({
                "resultType": "complete",
                "supportedVersions": ["2026-07-28"],
                "capabilities": { "tools": {} },
                "ttlMs": 0,
                "cacheScope": "private",
                "_meta": { "io.modelcontextprotocol/serverInfo": { "name": "modern", "version": "1" } },
            }),
        ),
        // Two pages; an empty cursor is a valid one.
        "tools/list" if params.get("cursor").is_none() => result(
            id,
            json!({
                "resultType": "complete",
                "nextCursor": "",
                "tools": [{
                    "name": "search",
                    "inputSchema": { "type": "object", "properties": {
                        "region": { "type": "string", "x-mcp-header": "Region" },
                    } },
                }],
            }),
        ),
        "tools/list" => {
            assert_eq!(params["cursor"], "");
            result(
                id,
                json!({
                    "resultType": "complete",
                    "tools": [
                        { "name": "plain", "inputSchema": { "type": "object" } },
                        { "name": "invalid", "inputSchema": { "x-mcp-header": "Root" } },
                    ],
                }),
            )
        }
        "tools/call" => {
            assert_eq!(request.header("mcp-name"), params["name"].as_str());
            let region = params["arguments"]["region"].as_str();
            if request.header("mcp-param-region") != region {
                return error(
                    400,
                    id,
                    json!({ "code": -32020, "message": "header mismatch" }),
                );
            }
            match params["name"].as_str().unwrap() {
                "ask" => result(
                    id,
                    json!({ "resultType": "input_required", "inputRequests": {} }),
                ),
                name => result(
                    id,
                    json!({ "resultType": "complete", "content": [{ "type": "text", "text": name }] }),
                ),
            }
        }
        _ => error(
            404,
            id,
            json!({ "code": -32601, "message": "Method not found" }),
        ),
    }
}

async fn logged(
    handler: impl Fn(&MockRequest) -> MockResponse + Send + Sync + 'static,
) -> (String, Log) {
    let log = Log::default();
    let requests = Arc::clone(&log);
    let url = mock_server(move |request| {
        requests.lock().unwrap().push(request.clone());
        handler(&request)
    })
    .await;
    (url, log)
}

fn methods(log: &Log) -> Vec<String> {
    let log = log.lock().unwrap();
    log.iter()
        .map(|r| match r.json()["method"].as_str() {
            Some(method) => method.to_string(),
            None => r.method.clone(),
        })
        .collect()
}

#[tokio::test]
async fn modern_http_server() {
    let (url, log) = logged(modern).await;
    let client = McpClient::connect(&McpServerConfig::http("m", url))
        .await
        .unwrap();
    assert_eq!(client.protocol_version(), Some("2026-07-28"));
    assert_eq!(client.server_info()["serverInfo"]["name"], "modern");

    // The tool with the invalid header annotation is left out.
    let tools = client.list_tools().await.unwrap();
    let names: Vec<_> = tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["search", "plain"]);

    let out = client
        .call_tool("search", json!({ "region": "eu" }))
        .await
        .unwrap();
    assert_eq!(out[0]["text"], "search");

    // A protocol error arrives as HTTP 404 with a JSON-RPC body.
    let err = client.list_prompts().await.unwrap_err().to_string();
    assert!(err.contains("Method not found"), "got: {err}");

    // A question from the server is not a result.
    let err = client.call_tool("ask", json!({})).await.unwrap_err();
    assert!(err.to_string().contains("input_required"), "got: {err}");

    client.shutdown().await.unwrap();
    assert_eq!(
        methods(&log),
        [
            "server/discover",
            "tools/list",
            "tools/list",
            "tools/call",
            "prompts/list",
            "tools/call"
        ]
    );
}

#[tokio::test]
async fn modern_http_call_learns_missing_headers() {
    let (url, log) = logged(modern).await;
    let client = McpClient::connect(&McpServerConfig::http("m", url))
        .await
        .unwrap();
    // Without a prior list_tools the client cannot know about `Mcp-Param-Region`.
    client
        .call_tool("search", json!({ "region": "eu" }))
        .await
        .unwrap();
    assert_eq!(
        methods(&log),
        [
            "server/discover",
            "tools/call",
            "tools/list",
            "tools/list",
            "tools/call"
        ]
    );
}

/// An `initialize`-era server with sessions, answering in SSE. `unknown` is its
/// answer to methods it does not know.
fn legacy(request: &MockRequest, unknown: fn(&Value) -> MockResponse) -> MockResponse {
    if request.method == "DELETE" {
        assert_eq!(request.header("mcp-session-id"), Some("s1"));
        return MockResponse::default();
    }
    let body = request.json();
    let id = &body["id"];
    let method = body["method"].as_str().unwrap();
    if method == "server/discover" {
        return unknown(id);
    }
    assert!(body["params"].get("_meta").is_none());
    assert_eq!(request.header("mcp-method"), None);
    if method == "initialize" {
        assert_eq!(body["params"]["protocolVersion"], "2025-11-25");
        assert_eq!(request.header("mcp-protocol-version"), None);
        let mut response = result(
            id,
            json!({ "protocolVersion": "2025-06-18", "serverInfo": { "name": "old" } }),
        );
        response.headers = "Mcp-Session-Id: s1\r\n".into();
        return response;
    }
    assert_eq!(request.header("mcp-session-id"), Some("s1"));
    assert_eq!(request.header("mcp-protocol-version"), Some("2025-06-18"));
    match method {
        "notifications/initialized" => MockResponse {
            status: 202,
            body: String::new(),
            ..Default::default()
        },
        "tools/list" => {
            // A notification and a request of the server's own, with our id.
            let note = json!({ "jsonrpc": "2.0", "method": "notifications/message", "params": {} });
            let ping = json!({ "jsonrpc": "2.0", "id": id, "method": "ping" });
            let answer =
                json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": [{ "name": "t" }] } });
            MockResponse::sse(format!(
                "data: {note}\n\ndata: {ping}\n\ndata: {answer}\n\n"
            ))
        }
        _ => unknown(id),
    }
}

#[tokio::test]
async fn legacy_http_servers() {
    // Servers have refused unknown methods in all of these ways.
    let refusals: [fn(&Value) -> MockResponse; 5] = [
        |id| error(200, id, json!({ "code": -32601, "message": "unknown" })),
        |id| error(400, id, json!({ "code": -32600, "message": "no session" })),
        |_| MockResponse::json(400, json!({ "error": "Bad Request" })),
        |_| MockResponse {
            status: 404,
            body: "not found".into(),
            ..Default::default()
        },
        |id| {
            let supported = json!({ "supported": ["2025-11-25", "2025-06-18"] });
            error(
                400,
                id,
                json!({ "code": -32022, "message": "version", "data": supported }),
            )
        },
    ];
    for unknown in refusals {
        let (url, log) = logged(move |r| legacy(r, unknown)).await;
        let client = McpClient::connect(&McpServerConfig::http("m", url))
            .await
            .unwrap();
        assert_eq!(client.protocol_version(), Some("2025-06-18"));
        assert_eq!(client.server_info()["serverInfo"]["name"], "old");
        assert_eq!(client.list_tools().await.unwrap()[0].name, "t");
        client.shutdown().await.unwrap();
        assert_eq!(
            methods(&log),
            [
                "server/discover",
                "initialize",
                "notifications/initialized",
                "tools/list",
                "DELETE"
            ]
        );
    }
}

#[tokio::test]
async fn no_common_version_is_an_error() {
    let (url, log) = logged(|r| {
        let data = json!({ "supported": ["2030-01-01"] });
        let body = json!({ "code": -32022, "message": "version", "data": data });
        error(400, &r.json()["id"], body)
    })
    .await;
    let err = McpClient::connect(&McpServerConfig::http("m", url))
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("2030-01-01"), "got: {err}");
    assert_eq!(methods(&log), ["server/discover"]);
}

#[tokio::test]
async fn endless_pagination_is_an_error() {
    let (url, _) = logged(|r| {
        let body = r.json();
        if body["method"] == "tools/list" {
            return result(&body["id"], json!({ "tools": [], "nextCursor": "again" }));
        }
        modern(r)
    })
    .await;
    let client = McpClient::connect(&McpServerConfig::http("m", url))
        .await
        .unwrap();
    assert!(client.list_tools().await.is_err());
}

#[tokio::test]
async fn unusable_answers_are_errors() {
    let (url, _) = logged(|r| {
        let body = r.json();
        match body["params"]["name"].as_str() {
            Some("garbage") => MockResponse {
                body: "<html>".into(),
                ..MockResponse::json(200, Value::Null)
            },
            // A notification, and then the stream ends.
            Some("silent") => {
                MockResponse::sse("data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/x\"}\n\n")
            }
            Some("down") => MockResponse::json(503, json!("maintenance")),
            Some("refused") => error(
                200,
                &body["id"],
                json!({ "code": -32602, "message": "Unknown tool" }),
            ),
            _ => modern(r),
        }
    })
    .await;
    let client = McpClient::connect(&McpServerConfig::http("m", url))
        .await
        .unwrap();
    for (tool, expected) in [
        ("garbage", "invalid JSON from 'm'"),
        ("silent", "ended without a response"),
        ("down", "maintenance"),
        ("refused", "Unknown tool"),
    ] {
        let err = client.call_tool(tool, json!({})).await.unwrap_err();
        assert!(matches!(err, Error::Mcp(_)), "{tool}: {err}");
        assert!(err.to_string().contains(expected), "{tool}: {err}");
    }
}

#[tokio::test]
async fn debug_shows_the_server_but_no_headers() {
    let (url, _) = logged(modern).await;
    let config = McpServerConfig::http("m", url).with_header("Authorization", "Bearer secret");
    let client = McpClient::connect(&config).await.unwrap();
    let printed = format!("{client:?}");
    for part in ["\"m\"", "http", "2026-07-28", "modern"] {
        assert!(printed.contains(part), "{part} is not in {printed}");
    }
    assert!(!printed.contains("secret"), "{printed}");
}

/// Servers written in shell, so that the tests need nothing installed.
#[cfg(unix)]
mod stdio {
    use super::*;
    use std::time::{Duration, Instant};

    const DISCOVERY: &str = r#"{"jsonrpc":"2.0","id":1,"result":{"supportedVersions":["2026-07-28"],"_meta":{"io.modelcontextprotocol/serverInfo":{"name":"new"}}}}"#;

    fn shell(script: impl Into<String>) -> McpServerConfig {
        McpServerConfig::new("sh", "sh", ["-c".to_string(), script.into()])
    }

    /// An `initialize`-era server. `unknown` handles any other first request.
    fn legacy_script(unknown: &str) -> String {
        format!(
            r#"
            while read -r line; do
                id=$(echo "$line" | sed -E 's/.*"id":([0-9]+).*/\1/')
                case "$line" in
                    *'"initialize"'*) echo '{{"jsonrpc":"2.0","id":'$id',"result":{{"protocolVersion":"2024-11-05","serverInfo":{{"name":"old"}}}}}}';;
                    *'"notifications/'*) ;;
                    *'"tools/list"'*) echo '{{"jsonrpc":"2.0","id":'$id',"result":{{"tools":[{{"name":"t"}}]}}}}';;
                    *) {unknown};;
                esac
            done"#
        )
    }

    #[tokio::test]
    async fn modern_server_exits_when_its_input_closes() {
        let marker = std::env::temp_dir().join(format!("corrosive-mcp-{}", uuid::Uuid::new_v4()));
        let client = McpClient::connect(&shell(format!(
            r#"
            echo 'starting up (not JSON)'
            read -r line
            case "$line" in *'"server/discover"'*) echo '{DISCOVERY}';; esac
            read -r line
            case "$line" in *2026-07-28*) echo '{{"jsonrpc":"2.0","id":2,"result":{{"tools":[]}}}}';; esac
            cat > /dev/null
            echo bye > '{}'"#,
            marker.display()
        )))
        .await
        .unwrap();
        assert_eq!(client.protocol_version(), Some("2026-07-28"));
        assert_eq!(client.server_info()["serverInfo"]["name"], "new");
        assert!(client.list_tools().await.unwrap().is_empty());

        client.shutdown().await.unwrap();
        let clean_exit = std::fs::read_to_string(&marker);
        let _ = std::fs::remove_file(&marker);
        assert_eq!(clean_exit.unwrap(), "bye\n");

        client.shutdown().await.unwrap();
        assert!(client.list_tools().await.is_err());
    }

    #[tokio::test]
    async fn legacy_servers() {
        let refuses =
            r#"echo '{"jsonrpc":"2.0","id":'$id',"error":{"code":-32601,"message":"?"}}'"#;
        for unknown in [refuses, "exit 1"] {
            let client = McpClient::connect(&shell(legacy_script(unknown)))
                .await
                .unwrap();
            assert_eq!(client.protocol_version(), Some("2024-11-05"));
            assert_eq!(client.list_tools().await.unwrap()[0].name, "t");
        }
    }

    #[tokio::test]
    async fn silent_and_slow_servers() {
        // One ignores unknown requests; the other is new, but takes longer to
        // start than the client waits before it tries `initialize`, too.
        let silent = shell(legacy_script(":"));
        let slow = shell(format!(
            r#"
            sleep 6
            read -r line; echo '{DISCOVERY}'
            read -r line; echo '{{"jsonrpc":"2.0","id":2,"error":{{"code":-32601,"message":"?"}}}}'
            read -r line; echo '{{"jsonrpc":"2.0","id":3,"result":{{"tools":[]}}}}'"#
        ));
        let (silent, slow) = tokio::join!(McpClient::connect(&silent), McpClient::connect(&slow));

        let silent = silent.unwrap();
        assert_eq!(silent.protocol_version(), Some("2024-11-05"));
        assert_eq!(silent.list_tools().await.unwrap()[0].name, "t");

        let slow = slow.unwrap();
        assert_eq!(slow.protocol_version(), Some("2026-07-28"));
        assert!(slow.list_tools().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn an_abandoned_request_does_not_break_the_next() {
        // Half of the first answer arrives before the client gives up on it.
        let client = McpClient::connect(&shell(format!(
            r#"
            read -r line; echo '{DISCOVERY}'
            read -r line; printf '{{"jsonrpc":"2.0","id":2,'; sleep 1; echo '"result":{{"tools":[{{"name":"late"}}]}}}}'
            read -r line; echo '{{"jsonrpc":"2.0","id":3,"result":{{"tools":[{{"name":"next"}}]}}}}'
            cat > /dev/null"#
        )))
        .await
        .unwrap();
        let first = tokio::time::timeout(Duration::from_millis(300), client.list_tools()).await;
        assert!(first.is_err(), "should have timed out");
        assert_eq!(client.list_tools().await.unwrap()[0].name, "next");
    }

    #[tokio::test]
    async fn a_server_that_ignores_shutdown_is_killed() {
        let client = McpClient::connect(&shell(format!(
            "read -r line; echo '{DISCOVERY}'; exec sleep 60"
        )))
        .await
        .unwrap();
        let start = Instant::now();
        client.shutdown().await.unwrap();
        assert!(start.elapsed() < Duration::from_secs(10));
    }

    #[tokio::test]
    async fn a_server_that_exits_is_an_error() {
        let err = McpClient::connect(&shell("exit 0")).await.unwrap_err();
        assert!(matches!(err, Error::Mcp(_)), "got: {err}");
    }
}
