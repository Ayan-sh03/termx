use std::io;

/// Read one line from stdin asynchronously (used by approval prompts and `ask_user`
/// while the interactive `LineEditor` is not holding raw mode).
pub async fn read_line() -> Option<String> {
    tokio::task::spawn_blocking(|| {
        let mut line = String::new();
        match io::stdin().read_line(&mut line) {
            Ok(0) | Err(_) => None,
            Ok(_) => Some(line),
        }
    })
    .await
    .ok()
    .flatten()
}
