use std::sync::Arc;
use tokio::sync::watch;

/// Cooperative cancellation shared between the UI and the agent loop.
#[derive(Clone)]
pub struct Cancellation {
    tx: Arc<watch::Sender<bool>>,
    rx: watch::Receiver<bool>,
}
impl Default for Cancellation {
    fn default() -> Self {
        Self::new()
    }
}
impl Cancellation {
    pub fn new() -> Self {
        let (tx, rx) = watch::channel(false);
        Self {
            tx: Arc::new(tx),
            rx,
        }
    }
    pub fn cancel(&self) {
        let _ = self.tx.send(true);
    }
    pub fn reset(&self) {
        let _ = self.tx.send(false);
    }
    pub fn is_cancelled(&self) -> bool {
        *self.rx.borrow()
    }
    /// Resolves when cancelled (immediately if already cancelled) or sender dropped.
    pub async fn cancelled(&self) {
        let _ = self.rx.clone().wait_for(|v| *v).await;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn cancellation_is_sticky() {
        let c = Cancellation::new();
        c.cancel();
        tokio::time::timeout(std::time::Duration::from_secs(1), c.cancelled())
            .await
            .unwrap();
        assert!(c.is_cancelled());
        c.reset();
        assert!(!c.is_cancelled());
    }
}
