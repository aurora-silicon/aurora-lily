//! The token ids of chat prompt text already encoded once.
//!
//! An agent sends its whole conversation with every request, so all but the
//! last turns of a prompt are text the tokenizer has just encoded. A chat
//! prompt is encoded one piece at a time, split at the special tokens its
//! template writes ([`super::Tokenizer::encode_chat`]), and the ids of a
//! piece depend on the piece alone: no merge reaches across a special token.
//! That makes a whole piece, and nothing smaller, safe to remember. The key
//! is the piece's full text, compared in full, so a hit returns exactly the
//! ids that encoding would.
//!
//! The cache is bounded in entries and in bytes, whatever a client sends,
//! and drops the piece unused for longest. It holds request text in memory,
//! as the session cache does with ids, and never writes it anywhere.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// Enough for several agents at a few thousand turns each; past the
/// smallest pieces the byte bound is reached first.
const MAX_ENTRIES: usize = 8192;

/// Text and ids together take about two bytes per byte of text, so this
/// holds some 8 MB of conversation, around two million tokens.
const MAX_BYTES: usize = 16 << 20;

/// Shorter pieces (the newline between two turns) encode about as fast as
/// they are looked up, and would only crowd out longer ones.
const MIN_TEXT: usize = 16;

/// What an entry costs besides its text and ids: two reference counts for
/// each of the two allocations, the map slot and the recency node, rounded
/// up. Without it a flood of tiny pieces would be undercounted.
const ENTRY_OVERHEAD: usize = 192;

/// A bounded least-recently-used map from text to its ids, shared by the
/// request threads. The lock is held for a lookup or an insertion, never
/// while text is encoded; two threads that miss on the same piece both
/// encode it, to the same ids.
pub(super) struct SegmentCache {
    lru: Mutex<Lru>,
    max_entries: usize,
    max_bytes: usize,
}

#[derive(Default)]
struct Lru {
    entries: HashMap<Arc<str>, Entry>,
    /// Every entry's key by the tick it was last used at, oldest first.
    order: BTreeMap<u64, Arc<str>>,
    tick: u64,
    bytes: usize,
}

struct Entry {
    ids: Arc<[u32]>,
    used: u64,
}

impl Default for SegmentCache {
    fn default() -> Self {
        Self::with_limits(MAX_ENTRIES, MAX_BYTES)
    }
}

impl SegmentCache {
    pub(super) fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self { lru: Mutex::default(), max_entries, max_bytes }
    }

    /// Whether `text` is worth a lookup. One piece may take at most an
    /// eighth of the bytes, so a single huge message cannot empty the cache.
    fn admits(&self, text: &str) -> bool {
        text.len() >= MIN_TEXT && text.len() <= self.max_bytes / 8
    }

    /// The ids of `text`, if it is remembered.
    pub(super) fn get(&self, text: &str) -> Option<Arc<[u32]>> {
        if !self.admits(text) {
            return None;
        }
        // A poisoned lock only turns the cache off: encoding still works.
        let mut lru = self.lru.lock().ok()?;
        let Lru { entries, order, tick, .. } = &mut *lru;
        let entry = entries.get_mut(text)?;
        *tick += 1;
        if let Some(key) = order.remove(&entry.used) {
            order.insert(*tick, key);
        }
        entry.used = *tick;
        Some(entry.ids.clone())
    }

    /// Remembers `ids` as the encoding of `text`, dropping the entries
    /// unused for longest until both bounds hold.
    pub(super) fn insert(&self, text: &str, ids: &[u32]) {
        let bytes = cost(text, ids);
        if !self.admits(text) || bytes > self.max_bytes / 8 || self.max_entries == 0 {
            return;
        }
        let (key, ids): (Arc<str>, Arc<[u32]>) = (text.into(), ids.into());
        let Ok(mut lru) = self.lru.lock() else { return };
        // Another thread encoded the same piece in the meantime.
        if lru.entries.contains_key(&key) {
            return;
        }
        while lru.entries.len() >= self.max_entries
            || lru.bytes + bytes > self.max_bytes
        {
            let Some((_, oldest)) = lru.order.pop_first() else { break };
            if let Some(entry) = lru.entries.remove(&oldest) {
                lru.bytes -= cost(&oldest, &entry.ids);
            }
        }
        lru.tick += 1;
        let used = lru.tick;
        lru.bytes += bytes;
        lru.order.insert(used, key.clone());
        lru.entries.insert(key, Entry { ids, used });
    }

    /// Entries held and the bytes they are counted at.
    #[cfg(test)]
    pub(super) fn usage(&self) -> (usize, usize) {
        let lru = self.lru.lock().unwrap();
        (lru.entries.len(), lru.bytes)
    }
}

fn cost(text: &str, ids: &[u32]) -> usize {
    text.len() + size_of_val(ids) + ENTRY_OVERHEAD
}

#[cfg(test)]
#[path = "../../tests/unit/tokenizer/segment_cache.rs"]
mod tests;
