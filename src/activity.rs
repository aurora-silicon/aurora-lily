//! No-op process activity guard kept for API parity across the engine.
//!
//! Linux has no App Nap equivalent, so holding an [`Activity`] does nothing.

/// Guard held while a request runs.
pub struct Activity;

impl Activity {
    pub fn begin(_reason: &str) -> Self {
        Self
    }
}
