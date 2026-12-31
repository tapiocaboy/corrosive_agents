//! MCP: connect to a server, look at its tools, and give them to a model.
//!
//! ```sh
//! cargo run --example mcp
//! ```
//!
//! It runs offline. The server is this program, too, started with `--server`; to
//! try another one, change the command in `main`:
//!
//! ```text
//! McpServerConfig::new("fs", "npx", ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"])
//! McpServerConfig::http("docs", "https://mcp.example.com/mcp").with_header("Authorization", "Bearer …")
//! ```

use std::io::{BufRead, Write};
use std::sync::Arc;

use corrosive_agents::prelude::*;
use serde_json::{json, Value};

/// A tool of an MCP server as a skill. That makes it available to
/// `chat_with_tools`, and subject to the skill policy.
struct McpSkill {
    client: Arc<McpClient>,
    tool: McpTool,
}

#[async_trait::async_trait]
impl Skill for McpSkill {
    fn name(&self) -> &str {
        &self.tool.name
    }

    fn description(&self) -> &str {
        &self.tool.description
    }

    fn input_schema(&self) -> Value {
        self.tool.input_schema.clone()
    }

    fn required_permissions(&self) -> Vec<String> {
        vec![format!("mcp:{}", self.client.name())]
    }

    async fn execute(&self, input: Value) -> Result<Value> {
        self.client.call_tool(&self.tool.name, input).await
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    if std::env::args().any(|arg| arg == "--server") {
        return serve();
    }

    let this_program = std::env::current_exe()?.display().to_string();
    let config = McpServerConfig::new("clock", this_program, ["--server"]);
    let client = Arc::new(McpClient::connect(&config).await?);
    println!("server   : {}", client.server_info()["serverInfo"]);
    // `2026-07-28`, or what an older server chose.
    println!("protocol : {:?}", client.protocol_version());

    let mut builder = Agent::builder().name("mcp-agent").version("1.0.0");
    for tool in client.list_tools().await? {
        println!("tool     : {} - {}", tool.name, tool.description);
        builder = builder.skill(McpSkill {
            client: Arc::clone(&client),
            tool,
        });
    }
    let agent = builder
        // Without this grant, the agent refuses to run the server's tools.
        .skill_policy(SkillPolicy::new().grant("mcp:clock"))
        .build()?;

    // With an LLM provider, `agent.chat_with_tools(…)` would let the model do this.
    let output = agent
        .execute_skill("add_minutes", json!({ "time": "23:50", "minutes": 25 }))
        .await?;
    println!("result   : {}", output[0]["text"]);

    // If a tool reports a failure, that is an error.
    if let Err(error) = agent
        .execute_skill("add_minutes", json!({ "time": "late" }))
        .await
    {
        println!("failure  : {error}");
    }

    client.shutdown().await
}

/// A minimal server: one JSON-RPC message per line, no handshake.
fn serve() -> Result<()> {
    let mut stdout = std::io::stdout();
    for line in std::io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line?)?;
        let Some(id) = request.get("id") else {
            continue; // a notification
        };
        let result = match request["method"].as_str().unwrap_or_default() {
            "server/discover" => json!({
                "supportedVersions": ["2026-07-28"],
                "capabilities": { "tools": {} },
                "_meta": {
                    "io.modelcontextprotocol/serverInfo": { "name": "clock", "version": "1.0.0" }
                }
            }),
            "tools/list" => json!({
                "tools": [{
                    "name": "add_minutes",
                    "description": "Adds minutes to a time of day",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "time": { "type": "string", "description": "HH:MM" },
                            "minutes": { "type": "integer" }
                        },
                        "required": ["time", "minutes"]
                    }
                }]
            }),
            "tools/call" => match add_minutes(&request["params"]["arguments"]) {
                Some(time) => json!({ "content": [{ "type": "text", "text": time }] }),
                None => json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": "time must look like 09:30" }]
                }),
            },
            _ => {
                let error = json!({ "code": -32601, "message": "Method not found" });
                writeln!(
                    stdout,
                    "{}",
                    json!({ "jsonrpc": "2.0", "id": id, "error": error })
                )?;
                continue;
            }
        };
        writeln!(
            stdout,
            "{}",
            json!({ "jsonrpc": "2.0", "id": id, "result": result })
        )?;
        stdout.flush()?;
    }
    Ok(())
}

fn add_minutes(arguments: &Value) -> Option<String> {
    let (hours, minutes) = arguments["time"].as_str()?.split_once(':')?;
    let start = hours.parse::<i64>().ok()? * 60 + minutes.parse::<i64>().ok()?;
    let time = (start + arguments["minutes"].as_i64()?).rem_euclid(24 * 60);
    Some(format!("{:02}:{:02}", time / 60, time % 60))
}
