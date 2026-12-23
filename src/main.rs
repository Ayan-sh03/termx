mod agent;
mod app;
mod cancel;
mod cli;
mod config;
mod custom_agents;
mod git_context;
mod hooks;
mod input;
mod line_editor;
mod llm_client;
mod lsp;
mod mcp;
mod nucage_tools;
mod outline;
mod permissions;
mod providers;
mod session;
mod skills;
mod snapshot;
mod tool_registry;
mod tools;
mod types;
mod ui;
mod utils;
mod worktree;

#[cfg(test)]
mod mocks;
#[cfg(test)]
mod tests;

use std::io::IsTerminal;

use app::App;
use cli::{Action, Cli, OutputFormat};
use config::Config;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = match Cli::parse() {
        Ok(cli) => cli,
        Err(err) => {
            eprintln!("error: {}\n", err);
            eprintln!("{}", cli::help_text());
            std::process::exit(2);
        }
    };

    if cli.action == Action::Help {
        println!("{}", cli::help_text());
        return Ok(());
    }
    if cli.action == Action::Version {
        println!("termx {}", cli::VERSION);
        return Ok(());
    }

    let mut cli = cli;
    // Piped input with no explicit prompt behaves like `-p` (pi/opencode do
    // the same). `-i` forces the interactive loop.
    if cli.action == Action::Interactive && !cli.interactive && !std::io::stdin().is_terminal() {
        cli.action = Action::Run(String::new());
    }

    if let Some(dir) = &cli.cwd
        && let Err(err) = std::env::set_current_dir(dir)
    {
        eprintln!("error: cannot change to '{}': {}", dir.display(), err);
        std::process::exit(2);
    }

    let trust = cli.trust || std::env::var("TERMX_TRUST_PROJECT").ok().as_deref() == Some("1");
    let loaded = Config::load(cli.config.as_deref(), trust);
    ui::init(cli.no_color, loaded.config.ui.color);

    let format = cli.output_format;
    let mut app = match App::new(cli, loaded) {
        Ok(app) => app,
        Err(err) => {
            if format == OutputFormat::Text {
                ui::error(err.to_string());
            } else {
                println!(
                    "{}",
                    serde_json::json!({
                        "type": "result",
                        "subtype": "error",
                        "is_error": true,
                        "result": err.to_string(),
                    })
                );
            }
            std::process::exit(1);
        }
    };

    let code = app.run().await?;
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}
