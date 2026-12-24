use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;

use crate::agent::{Agent, AgentOptions};
use crate::hooks::HookSpec;
use crate::mocks::mock_llm_client::MockLlmClient;
use crate::permissions::PermissionMode::{self, Allow, ReadOnly};
use crate::permissions::Permissions;
use crate::session::{Session, repair_tool_calls};
use crate::tool_registry::ToolRegistry;
use crate::types::{FunctionCall, Message, ToolCall};

fn opts(max_steps: usize, clip: usize, mode: PermissionMode) -> AgentOptions {
    AgentOptions {
        max_steps,
        permissions: Permissions::new(mode, true),
        step_timeout: Duration::from_secs(10),
        observation_clip: clip,
        plan_mode: mode == ReadOnly,
        auto_compact: false,
        compact_threshold_chars: 1_000_000,
        compact_keep_messages: 4,
        depth: 0,
        stream: true,
        save_sessions: false,
        disabled_tools: vec![],
        denied_commands: vec![],
        compact_threshold_tokens: None,
        include_legacy_tools: false,
        hooks: Default::default(),
        role_llms: Default::default(),
        stream_bash: false,
        cwd: None,
    }
}
fn turn() -> (Session, MockLlmClient) {
    let mut s = Session::new(None, None);
    s.add_message(Message::system("sys"));
    (s, MockLlmClient::new())
}
fn call(m: &mut MockLlmClient, tool: &str, args: Value) {
    m.add_tool_call_response(tool, &args.to_string());
}
fn last_tool(s: &Session) -> &str {
    s.messages.last().unwrap().content.as_deref().unwrap_or("")
}
fn run(m: MockLlmClient, o: AgentOptions) -> Agent {
    Agent::new(Box::new(m), ToolRegistry::new(), o)
}

#[test]
fn registry_and_repair_smoke() {
    fn names(s: &Value) -> Vec<&str> {
        s.as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
            .collect()
    }
    let ro_s = ToolRegistry::new().allowed_schemas(true, &[]);
    let ro = names(&ro_s);
    assert!(ro.contains(&"read_file") && !ro.contains(&"write_file") && !ro.contains(&"bash"));
    let def_s = ToolRegistry::new().allowed_schemas_with_legacy(false, &[], false);
    let def = names(&def_s);
    assert!(def.contains(&"lsp") && def.contains(&"oracle") && !def.contains(&"ask_orackle"));
    let mut s = Session::new(None, None);
    let function = FunctionCall {
        name: "read_file".into(),
        arguments: "{}".into(),
    };
    let tc = ToolCall {
        id: "c1".into(),
        call_type: "function".into(),
        function,
    };
    s.add_message(Message {
        role: "assistant".into(),
        tool_calls: Some(vec![tc]),
        ..Default::default()
    });
    s.add_message(Message::user("next"));
    repair_tool_calls(&mut s);
    assert_eq!(s.messages[1].tool_call_id.as_deref(), Some("c1"));
}

#[tokio::test]
async fn agent_turn_plan_and_compact_smoke() {
    let (mut s, mut m) = turn();
    m.add_text_response("hello");
    let r = run(m, opts(5, 100, Allow)).run_turn(&mut s).await.unwrap();
    assert_eq!(r.as_deref(), Some("hello"));
    let (mut s, mut m) = turn();
    call(
        &mut m,
        "write_file",
        json!({ "path": "x.txt", "content": "x" }),
    );
    run(m, opts(5, 100, ReadOnly))
        .run_turn(&mut s)
        .await
        .unwrap();
    assert!(last_tool(&s).contains("plan mode"));
    let (mut s, mut m) = turn();
    for i in 0..10 {
        s.add_message(Message::user(format!("u{i}")));
        s.add_message(Message::assistant(format!("a{i}")));
    }
    m.add_text_response("SUMMARY");
    assert!(
        run(m, opts(5, 100, Allow))
            .compact(&mut s, None)
            .await
            .unwrap()
            .summarized
    );
    assert_eq!(s.summary.as_deref(), Some("SUMMARY"));
}

#[tokio::test]
async fn stale_hooks_and_oracle_smoke() {
    let d = TempDir::new().unwrap();
    let f: PathBuf = d.path().join("stale.rs");
    let p = f.display().to_string();
    fs::write(&f, "pub fn hi() {}\n").unwrap();
    let (mut s, mut m) = turn();
    call(&mut m, "read_file", json!({ "path": p }));
    call(
        &mut m,
        "edit_file",
        json!({ "path": p, "old_str": "hi", "new_str": "yo" }),
    );
    let a = run(m, opts(5, 500, Allow));
    a.run_turn(&mut s).await.unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;
    fs::write(&f, "pub fn changed() {}\n").unwrap();
    a.run_turn(&mut s).await.unwrap();
    assert!(last_tool(&s).contains("changed on disk"));
    let (mut s, mut m) = turn();
    call(&mut m, "write_file", json!({ "path": p, "content": "no" }));
    let mut o = opts(5, 500, Allow);
    o.hooks.pre_tool.push(HookSpec {
        command: "exit 2".into(),
        ..Default::default()
    });
    run(m, o).run_turn(&mut s).await.unwrap();
    assert!(last_tool(&s).contains("Blocked by pre_tool hook"));
    let (mut s, mut m) = turn();
    call(&mut m, "oracle", json!({ "query": "why?" }));
    let (mut om, mut o) = (MockLlmClient::new(), opts(5, 500, Allow));
    om.add_text_response("ORACLE_OK");
    o.role_llms.insert("oracle".into(), Arc::new(om));
    run(m, o).run_turn(&mut s).await.unwrap();
    assert_eq!(last_tool(&s), "ORACLE_OK");
}
