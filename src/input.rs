use std::io::{self, BufRead};
use std::sync::{Arc, OnceLock};

use tokio::sync::{Mutex, mpsc};

/// Single stdin reader shared by the prompt loop, approval prompts and the
/// `ask_user` tool. A dedicated thread queues lines and an async mutex makes
/// the receiver safe to await from different places without losing input.
pub struct Input {
    rx: Arc<Mutex<mpsc::UnboundedReceiver<String>>>,
}

static GLOBAL: OnceLock<Arc<Input>> = OnceLock::new();

impl Input {
    pub fn spawn() -> Arc<Self> {
        let (tx, rx) = mpsc::unbounded_channel();
        std::thread::spawn(move || {
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                match line {
                    Ok(line) => {
                        if tx.send(line).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Arc::new(Self {
            rx: Arc::new(Mutex::new(rx)),
        })
    }

    pub async fn recv(&self) -> Option<String> {
        self.rx.lock().await.recv().await
    }
}

/// Create (once) the shared input reader used by interactive mode.
pub fn init_global() -> Arc<Input> {
    GLOBAL.get_or_init(Input::spawn).clone()
}

pub fn global() -> Option<Arc<Input>> {
    GLOBAL.get().cloned()
}

/// Read one line, using the shared reader when interactive mode initialised
/// it and falling back to stdin otherwise.
pub async fn read_line() -> Option<String> {
    if let Some(input) = global() {
        return input.recv().await;
    }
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
