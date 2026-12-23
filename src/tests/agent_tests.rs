use crate::agent::{Agent, AgentEvent, AgentOptions};
use crate::mocks::mock_llm_client::MockLlmClient;
use crate::permissions::{PermissionMode, Permissions};
use crate::session::Session;
use crate::tool_registry::ToolRegistry;
use crate::types::{Message, ToolCall};
use std::time::Duration;

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(max_steps: usize, clip: usize, mode: PermissionMode) -> AgentOptions {
        AgentOptions {
            max_steps,
            permissions: Permissions::new(mode, true),
            step_timeout: Duration::from_secs(10),
            observation_clip: clip,
            plan_mode: mode == PermissionMode::ReadOnly,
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

    fn create_test_agent_with_clip(clip: usize) -> Agent {
        Agent::new(
            Box::new(MockLlmClient::new()),
            ToolRegistry::new(),
            opts(5, clip, PermissionMode::Allow),
        )
    }

    #[tokio::test]
    async fn test_agent_compact_history() {
        let mut session = Session::new(None, None);
        let observation_clip = 50usize;

        session.add_message(Message {
            role: "tool".to_string(),
            content: Some("This is a very long tool response that definitely exceeds the observation clip limit of fifty characters and should be truncated".to_string()),
            tool_calls: None,
            tool_call_id: None,
            ..Default::default()
        });
        session.add_message(Message::user("Normal message"));

        let agent = create_test_agent_with_clip(observation_clip);
        agent.compact_history(&mut session);

        let tool_content = session.messages[0].content.as_ref().unwrap();
        assert!(tool_content.contains("… [truncated]"));
        assert!(tool_content.chars().count() <= observation_clip + "… [truncated]".chars().count());
        assert_eq!(
            session.messages[1].content,
            Some("Normal message".to_string())
        );
    }

    #[test]
    fn test_agent_options_creation() {
        let opts = opts(10, 2000, PermissionMode::Allow);
        assert_eq!(opts.max_steps, 10);
        assert_eq!(opts.permissions.mode, PermissionMode::Allow);
        assert_eq!(
            opts.step_timeout,
            Duration::from_secs(30).min(opts.step_timeout)
        );
        assert_eq!(opts.observation_clip, 2000);
    }

    #[test]
    fn test_tool_registry_creation() {
        let tools = ToolRegistry::new();
        let schemas = tools.schemas();
        assert!(schemas.is_array());
        let tool_names: Vec<String> = schemas
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|tool| tool["function"]["name"].as_str())
            .map(|name| name.to_string())
            .collect();

        for expected in [
            "list_dir",
            "read_file",
            "write_file",
            "run_shell",
            "search_in_files",
            "edit_file",
            "insert_in_file",
            "bash",
            "glob",
            "grep",
            "webfetch",
            "todowrite",
            "todoread",
            "task",
            "ask_user",
        ] {
            assert!(
                tool_names.contains(&expected.to_string()),
                "missing {}",
                expected
            );
        }
    }

    #[test]
    fn plan_mode_filters_schemas() {
        let tools = ToolRegistry::new();
        let schemas = tools.allowed_schemas(true, &[]);
        let names: Vec<&str> = schemas
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.pointer("/function/name").and_then(|v| v.as_str()))
            .collect();
        assert!(names.contains(&"read_file"));
        assert!(!names.contains(&"write_file"));
        assert!(!names.contains(&"bash"));
    }

    #[test]
    fn test_message_parsing() {
        let tool_args = r#"{"path": "/test/path", "content": "test content"}"#;
        let parsed: serde_json::Value = serde_json::from_str(tool_args).unwrap();
        assert_eq!(parsed["path"], "/test/path");
        assert_eq!(parsed["content"], "test content");
    }

    #[tokio::test]
    async fn test_agent_with_text_response() {
        let mut session = Session::new(None, None);
        session.add_message(Message::system("You are a helpful assistant"));

        let mut mock_client = MockLlmClient::new();
        mock_client.add_text_response("Hello! How can I help you today?");
        let observer = mock_client.clone();
        let agent = Agent::new(
            Box::new(mock_client),
            ToolRegistry::new(),
            opts(5, 1000, PermissionMode::Allow),
        );

        let result = agent.run_turn(&mut session).await.unwrap();
        assert_eq!(result, Some("Hello! How can I help you today?".to_string()));
        assert!(!observer.get_call_history().is_empty());
    }

    #[tokio::test]
    async fn test_agent_with_tool_call() {
        let mut session = Session::new(None, None);
        session.add_message(Message::system("You are a helpful assistant"));
        session.add_message(Message::user("List the current directory"));

        let mut mock_client = MockLlmClient::new();
        mock_client.add_tool_call_response("list_dir", r#"{"path": "."}"#);
        let agent = Agent::new(
            Box::new(mock_client),
            ToolRegistry::new(),
            opts(5, 1000, PermissionMode::Allow),
        );

        let result = agent.run_turn(&mut session).await.unwrap();
        assert!(result.is_none());

        let assistant_message = session
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "assistant")
            .unwrap();
        let tool_calls = assistant_message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "list_dir");
        let tool_message = session.messages.last().unwrap();
        assert_eq!(tool_message.role, "tool");
    }

    #[tokio::test]
    async fn plan_mode_denies_mutating_tool() {
        let mut session = Session::new(None, None);
        session.add_message(Message::system("system"));
        let mut mock = MockLlmClient::new();
        mock.add_tool_call_response("write_file", r#"{"path":"new.txt","content":"x"}"#);
        let agent = Agent::new(
            Box::new(mock),
            ToolRegistry::new(),
            opts(5, 1000, PermissionMode::ReadOnly),
        );
        agent.run_turn(&mut session).await.unwrap();
        let last = session.messages.last().unwrap();
        assert_eq!(last.role, "tool");
        assert!(last.content.as_deref().unwrap().contains("plan mode"));
    }

    #[tokio::test]
    async fn compact_replaces_old_messages_with_summary() {
        let mut session = Session::new(None, None);
        session.add_message(Message::system("system prompt"));
        for i in 0..12 {
            session.add_message(Message::user(format!("message {}", i)));
            session.add_message(Message::assistant(format!("reply {}", i)));
        }
        let mut mock = MockLlmClient::new();
        mock.add_text_response("SUMMARY OF EARLIER WORK");
        let mut options = opts(5, 1000, PermissionMode::Allow);
        options.compact_keep_messages = 4;
        let agent = Agent::new(Box::new(mock), ToolRegistry::new(), options);

        let stats = agent
            .compact(&mut session, Some("focus on tests"))
            .await
            .unwrap();
        assert!(stats.summarized);
        assert!(stats.after_messages < stats.before_messages);
        assert!(session.messages.iter().any(|m| {
            m.content
                .as_deref()
                .unwrap_or("")
                .contains("SUMMARY OF EARLIER WORK")
        }));
        assert_eq!(session.summary.as_deref(), Some("SUMMARY OF EARLIER WORK"));
        assert_eq!(session.messages[0].role, "system");
    }

    #[tokio::test]
    async fn apply_patch_is_snapshotted() {
        use std::sync::{Arc, Mutex};
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("patched.txt");
        let patch = format!(
            "*** Begin Patch\n*** Add File: {}\n+snapshot me\n*** End Patch",
            file.display()
        );
        let mut session = Session::new(None, None);
        session.add_message(Message::system("system"));
        let mut mock = MockLlmClient::new();
        mock.add_tool_call_response(
            "apply_patch",
            &serde_json::json!({ "patch": patch }).to_string(),
        );
        let snapshots = Arc::new(Mutex::new(crate::snapshot::SnapshotStore::with_root(
            "patch-test",
            dir.path().join("snapshots"),
        )));
        let agent = Agent::new(
            Box::new(mock),
            ToolRegistry::new(),
            opts(5, 1000, PermissionMode::Allow),
        )
        .with_snapshots(snapshots.clone());
        agent.run_turn(&mut session).await.unwrap();
        assert!(file.exists());
        snapshots.lock().unwrap().undo().unwrap();
        assert!(!file.exists());
    }

    #[tokio::test]
    async fn subagent_shares_snapshots_and_inherits_permissions() {
        use std::sync::{Arc, Mutex};
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("child.txt");
        let mut session = Session::new(None, None);
        session.add_message(Message::system("system"));

        let mut mock = MockLlmClient::new();
        mock.add_tool_call_response(
            "task",
            &serde_json::json!({
                "description": "write child file",
                "prompt": "write the file",
                "subagent_type": "general"
            })
            .to_string(),
        );
        mock.add_tool_call_response(
            "write_file",
            &serde_json::json!({
                "path": file.display().to_string(),
                "content": "from child\n"
            })
            .to_string(),
        );
        mock.add_text_response("child done");
        mock.add_text_response("parent done");

        let snapshots = Arc::new(Mutex::new(crate::snapshot::SnapshotStore::with_root(
            "subagent-test",
            dir.path().join("snapshots"),
        )));
        let agent = Agent::new(
            Box::new(mock),
            ToolRegistry::new(),
            opts(10, 1000, PermissionMode::Allow),
        )
        .with_snapshots(snapshots.clone());
        let result = agent
            .run_agent_loop("delegate".into(), &mut session)
            .await
            .unwrap();
        assert_eq!(result, "parent done");
        assert!(file.exists());
        snapshots.lock().unwrap().undo().unwrap();
        assert!(!file.exists());
    }

    #[tokio::test]
    async fn read_only_parent_forces_read_only_subagent() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("should-not-exist.txt");
        let mut session = Session::new(None, None);
        session.add_message(Message::system("system"));
        let mut mock = MockLlmClient::new();
        mock.add_tool_call_response(
            "task",
            &serde_json::json!({
                "description": "attempt write",
                "prompt": "write it",
                "subagent_type": "general"
            })
            .to_string(),
        );
        mock.add_tool_call_response(
            "write_file",
            &serde_json::json!({
                "path": file.display().to_string(),
                "content": "nope\n"
            })
            .to_string(),
        );
        mock.add_text_response("child denied");
        mock.add_text_response("parent done");
        let agent = Agent::new(
            Box::new(mock),
            ToolRegistry::new(),
            opts(10, 1000, PermissionMode::ReadOnly),
        );
        let result = agent
            .run_agent_loop("delegate".into(), &mut session)
            .await
            .unwrap();
        assert_eq!(result, "parent done");
        assert!(!file.exists());
    }

    #[tokio::test]
    async fn step_limit_fallback_is_emitted_to_sink() {
        use std::sync::{Arc, Mutex};
        let mut session = Session::new(None, None);
        session.add_message(Message::system("system"));
        let mut mock = MockLlmClient::new();
        mock.add_tool_call_response("list_dir", r#"{"path":"."}"#);
        mock.add_text_response("fallback answer");
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink_events = events.clone();
        let agent = Agent::new(
            Box::new(mock),
            ToolRegistry::new(),
            opts(1, 1000, PermissionMode::Allow),
        )
        .with_sink(Arc::new(move |event| {
            sink_events.lock().unwrap().push(event);
        }));
        let result = agent
            .run_agent_loop("go".into(), &mut session)
            .await
            .unwrap();
        assert_eq!(result, "fallback answer");
        assert!(events.lock().unwrap().iter().any(|event| matches!(
            event,
            AgentEvent::Assistant { content: Some(text), .. } if text == "fallback answer"
        )));
    }

    #[test]
    fn repair_adds_missing_tool_results() {
        let mut session = Session::new(None, None);
        let call = ToolCall {
            id: "call-1".into(),
            call_type: "function".into(),
            function: crate::types::FunctionCall {
                name: "read_file".into(),
                arguments: "{}".into(),
            },
        };
        session.add_message(Message {
            role: "assistant".into(),
            content: None,
            tool_calls: Some(vec![call]),
            tool_call_id: None,
            ..Default::default()
        });
        session.add_message(Message::user("next"));
        crate::session::repair_tool_calls(&mut session);
        assert_eq!(session.messages[1].role, "tool");
        assert_eq!(session.messages[1].tool_call_id.as_deref(), Some("call-1"));
        assert_eq!(session.messages[2].role, "user");
    }

    #[test]
    fn test_session_with_agent_workflow() {
        let mut session = Session::new(Some("Test Session"), Some("test-model"));
        session.add_message(Message::system("You are a helpful assistant"));
        session.add_message(Message::user("List the current directory"));

        assert_eq!(session.messages.len(), 2);
        assert_eq!(session.messages[0].role, "system");
        assert_eq!(session.messages[1].role, "user");
        assert_eq!(session.title, Some("Test Session".to_string()));
        assert_eq!(session.model, Some("test-model".to_string()));
    }

    #[tokio::test]
    async fn stale_file_detection_rejects_edit_after_external_change() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("stale.txt");
        let path_str = file.display().to_string();
        std::fs::write(&file, "hello\n").unwrap();

        let mut session = Session::new(None, None);
        session.add_message(Message::system("system"));

        let mut mock = MockLlmClient::new();
        mock.add_tool_call_response(
            "read_file",
            &serde_json::json!({ "path": path_str }).to_string(),
        );
        mock.add_tool_call_response(
            "edit_file",
            &serde_json::json!({
                "path": path_str,
                "old_str": "hello",
                "new_str": "agent"
            })
            .to_string(),
        );
        let agent = Agent::new(
            Box::new(mock),
            ToolRegistry::new(),
            opts(5, 1000, PermissionMode::Allow),
        );

        agent.run_turn(&mut session).await.unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        std::fs::write(&file, "hello changed externally!\n").unwrap();

        agent.run_turn(&mut session).await.unwrap();
        let last = session.messages.last().unwrap();
        assert_eq!(last.role, "tool");
        let content = last.content.as_deref().unwrap_or("");
        assert!(content.contains("changed on disk"), "got: {}", content);
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "hello changed externally!\n"
        );
    }

    #[tokio::test]
    async fn pre_tool_hook_blocks_tool_execution() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("blocked.txt");
        let path_str = file.display().to_string();

        let mut session = Session::new(None, None);
        session.add_message(Message::system("system"));

        let mut mock = MockLlmClient::new();
        mock.add_tool_call_response(
            "write_file",
            &serde_json::json!({
                "path": path_str,
                "content": "should not be written"
            })
            .to_string(),
        );
        let mut options = opts(5, 1000, PermissionMode::Allow);
        options.hooks.pre_tool.push(crate::hooks::HookSpec {
            command: "echo denied by policy >&2; exit 2".to_string(),
            tool: Some("write_file".to_string()),
            ..Default::default()
        });
        let agent = Agent::new(Box::new(mock), ToolRegistry::new(), options);

        agent.run_turn(&mut session).await.unwrap();
        assert!(!file.exists());
        let last = session.messages.last().unwrap();
        assert_eq!(last.role, "tool");
        let content = last.content.as_deref().unwrap_or("");
        assert!(
            content.contains("Blocked by pre_tool hook"),
            "got: {}",
            content
        );
        assert!(content.contains("denied by policy"), "got: {}", content);
    }

    #[tokio::test]
    async fn post_edit_hook_injects_output_into_tool_result() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("edited.txt");
        let path_str = file.display().to_string();

        let mut session = Session::new(None, None);
        session.add_message(Message::system("system"));

        let mut mock = MockLlmClient::new();
        mock.add_tool_call_response(
            "write_file",
            &serde_json::json!({
                "path": path_str,
                "content": "ok\n"
            })
            .to_string(),
        );
        let mut options = opts(5, 1000, PermissionMode::Allow);
        options.hooks.post_edit.push(crate::hooks::HookSpec {
            command: "echo LINT_WARN_MARKER; exit 1".to_string(),
            tool: Some("write_file".to_string()),
            ..Default::default()
        });
        let agent = Agent::new(Box::new(mock), ToolRegistry::new(), options);

        agent.run_turn(&mut session).await.unwrap();
        assert!(file.exists());
        let last = session.messages.last().unwrap();
        assert_eq!(last.role, "tool");
        let content = last.content.as_deref().unwrap_or("");
        assert!(content.contains("LINT_WARN_MARKER"), "got: {}", content);
    }

    #[tokio::test]
    async fn token_threshold_triggers_auto_compaction() {
        use std::sync::{Arc, Mutex};

        let mut session = Session::new(None, None);
        session.add_message(Message::system("system prompt"));
        for i in 0..8 {
            session.add_message(Message::user(format!("u{}", i)));
            session.add_message(Message::assistant(format!("a{}", i)));
        }
        session.usage.last_prompt_tokens = 5_000;

        let mut mock = MockLlmClient::new();
        mock.add_text_response("final reply");
        mock.add_text_response("TOKEN COMPACTED SUMMARY");

        let mut options = opts(5, 1000, PermissionMode::Allow);
        options.auto_compact = true;
        options.compact_threshold_chars = 10_000_000;
        options.compact_threshold_tokens = Some(4_000);
        options.compact_keep_messages = 4;

        let events = Arc::new(Mutex::new(Vec::new()));
        let sink_events = events.clone();
        let agent = Agent::new(Box::new(mock), ToolRegistry::new(), options).with_sink(Arc::new(
            move |event| {
                sink_events.lock().unwrap().push(event);
            },
        ));

        let result = agent
            .run_agent_loop("trigger".into(), &mut session)
            .await
            .unwrap();
        assert_eq!(result, "final reply");
        assert_eq!(session.summary.as_deref(), Some("TOKEN COMPACTED SUMMARY"));
        assert!(
            events
                .lock()
                .unwrap()
                .iter()
                .any(|event| matches!(event, AgentEvent::Compacted { .. }))
        );
    }

    #[tokio::test]
    async fn compact_uses_role_llm_when_configured() {
        use std::sync::Arc;

        let mut session = Session::new(None, None);
        session.add_message(Message::system("system prompt"));
        for i in 0..10 {
            session.add_message(Message::user(format!("msg {}", i)));
            session.add_message(Message::assistant(format!("reply {}", i)));
        }

        let mut main_mock = MockLlmClient::new();
        main_mock.add_text_response("MAIN CLIENT SUMMARY");
        let main_observer = main_mock.clone();

        let mut compact_mock = MockLlmClient::new();
        compact_mock.add_text_response("COMPACT ROLE SUMMARY");
        let compact_observer = compact_mock.clone();

        let mut options = opts(5, 1000, PermissionMode::Allow);
        options.compact_keep_messages = 4;
        options
            .role_llms
            .insert("compact".to_string(), Arc::new(compact_mock));

        let agent = Agent::new(Box::new(main_mock), ToolRegistry::new(), options);
        let stats = agent.compact(&mut session, None).await.unwrap();
        assert!(stats.summarized);
        assert_eq!(session.summary.as_deref(), Some("COMPACT ROLE SUMMARY"));
        assert!(main_observer.get_call_history().is_empty());
        assert_eq!(compact_observer.get_call_history().len(), 1);
    }

    #[test]
    fn default_schemas_include_lsp_and_oracle_and_omit_legacy() {
        let tools = ToolRegistry::new();
        let schemas = tools.allowed_schemas_with_legacy(false, &[], false);
        let names: Vec<&str> = schemas
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.pointer("/function/name").and_then(|v| v.as_str()))
            .collect();

        assert!(names.contains(&"lsp"));
        assert!(names.contains(&"oracle"));
        for legacy in [
            "search_in_files",
            "run_shell",
            "list_dir",
            "insert_in_file",
            "ask_orackle",
        ] {
            assert!(
                !names.contains(&legacy),
                "legacy tool {} should be omitted",
                legacy
            );
        }
    }

    #[tokio::test]
    async fn lsp_symbols_falls_back_to_outline() {
        let dir = tempfile::TempDir::new().unwrap();
        let file = dir.path().join("sample.rs");
        std::fs::write(
            &file,
            "pub struct Widget {\n    id: usize,\n}\n\npub fn build_widget() {}\n",
        )
        .unwrap();

        let mut session = Session::new(None, None);
        session.add_message(Message::system("system"));

        let mut mock = MockLlmClient::new();
        mock.add_tool_call_response(
            "lsp",
            &serde_json::json!({
                "action": "symbols",
                "path": file.display().to_string()
            })
            .to_string(),
        );
        let agent = Agent::new(
            Box::new(mock),
            ToolRegistry::new(),
            opts(5, 2000, PermissionMode::Allow),
        );

        agent.run_turn(&mut session).await.unwrap();
        let last = session.messages.last().unwrap();
        assert_eq!(last.role, "tool");
        let content = last.content.as_deref().unwrap_or("");
        assert!(content.contains("Widget"), "got: {}", content);
        assert!(content.contains("build_widget"), "got: {}", content);
    }

    #[tokio::test]
    async fn oracle_tool_routes_through_oracle_role_llm() {
        use std::sync::Arc;

        let mut session = Session::new(None, None);
        session.add_message(Message::system("system"));

        let mut main_mock = MockLlmClient::new();
        main_mock.add_tool_call_response(
            "oracle",
            &serde_json::json!({
                "query": "Why does this borrow checker error happen?"
            })
            .to_string(),
        );
        let main_observer = main_mock.clone();

        let mut oracle_mock = MockLlmClient::new();
        oracle_mock.add_text_response("ORACLE SECOND OPINION");
        let oracle_observer = oracle_mock.clone();

        let mut options = opts(5, 2000, PermissionMode::Allow);
        options
            .role_llms
            .insert("oracle".to_string(), Arc::new(oracle_mock));

        let agent = Agent::new(Box::new(main_mock), ToolRegistry::new(), options);
        agent.run_turn(&mut session).await.unwrap();

        let last = session.messages.last().unwrap();
        assert_eq!(last.role, "tool");
        assert_eq!(last.content.as_deref(), Some("ORACLE SECOND OPINION"));
        assert_eq!(main_observer.get_call_history().len(), 1);
        assert_eq!(oracle_observer.get_call_history().len(), 1);
    }
}
