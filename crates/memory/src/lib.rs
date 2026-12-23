//! SQLite-backed memory for preferences, facts, conversations, and past tasks (Phase 6).

use anyhow::{Context, Result};
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryItem {
    pub id: i64,
    pub kind: String,
    pub content: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryIntent {
    Remember(String),
    RecallYesterday,
    Forget(Option<String>),
    Search(String),
}

pub fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Detects explicit voice commands for remembering, recalling yesterday, or forgetting.
pub fn detect_memory_intent(transcript: &str) -> Option<MemoryIntent> {
    let trimmed = transcript.trim();
    let lower = trimmed.to_ascii_lowercase();

    for prefix in [
        "remember this:",
        "remember that ",
        "remember this ",
        "remember ",
    ] {
        if lower.starts_with(prefix) {
            let fact = trimmed[prefix.len()..].trim().to_string();
            if !fact.is_empty() {
                return Some(MemoryIntent::Remember(fact));
            }
        }
    }

    if lower.contains("what did we do yesterday")
        || lower.contains("what happened yesterday")
        || lower.contains("from yesterday")
    {
        return Some(MemoryIntent::RecallYesterday);
    }

    for prefix in ["forget about ", "forget that ", "forget "] {
        if lower.starts_with(prefix) {
            let target = trimmed[prefix.len()..].trim().trim_end_matches('.').trim();
            if target.is_empty()
                || target.eq_ignore_ascii_case("that")
                || target.eq_ignore_ascii_case("it")
            {
                return Some(MemoryIntent::Forget(None));
            }
            return Some(MemoryIntent::Forget(Some(target.to_string())));
        }
    }

    for prefix in [
        "what do you remember about ",
        "do you remember ",
        "search memory for ",
    ] {
        if lower.starts_with(prefix) {
            let query = trimmed[prefix.len()..]
                .trim()
                .trim_end_matches('?')
                .trim()
                .to_string();
            if !query.is_empty() {
                return Some(MemoryIntent::Search(query));
            }
        }
    }

    None
}

pub struct MemoryStore {
    conn: Connection,
}

impl MemoryStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create memory directory {}", parent.display())
                })?;
            }
        }
        let conn = Connection::open(path)
            .with_context(|| format!("failed to open SQLite memory DB {}", path.display()))?;
        let store = Self { conn };
        store.init()?;
        Ok(store)
    }

    pub fn in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("failed to open in-memory SQLite DB")?;
        let store = Self { conn };
        store.init()?;
        Ok(store)
    }

    fn init(&self) -> Result<()> {
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at DESC);",
        )?;
        Ok(())
    }

    pub fn add(&self, kind: &str, content: &str) -> Result<i64> {
        self.add_at(kind, content, now_unix())
    }

    pub fn add_at(&self, kind: &str, content: &str, created_at: i64) -> Result<i64> {
        let cleaned = content.trim();
        self.conn.execute(
            "INSERT INTO memories (kind, content, created_at) VALUES (?1, ?2, ?3)",
            params![kind, cleaned, created_at],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn list(&self, limit: usize) -> Result<Vec<MemoryItem>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, kind, content, created_at FROM memories ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], row_to_item)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<MemoryItem>> {
        let pattern = format!("%{}%", query.trim().to_ascii_lowercase());
        let mut stmt = self.conn.prepare(
            "SELECT id, kind, content, created_at FROM memories
             WHERE LOWER(content) LIKE ?1 OR LOWER(kind) LIKE ?1
             ORDER BY id DESC LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![pattern, limit as i64], row_to_item)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn between(&self, start_ts: i64, end_ts: i64, limit: usize) -> Result<Vec<MemoryItem>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, kind, content, created_at FROM memories
             WHERE created_at >= ?1 AND created_at < ?2
             ORDER BY created_at DESC LIMIT ?3",
        )?;
        let rows = stmt
            .query_map(params![start_ts, end_ts, limit as i64], row_to_item)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Facts and preferences the assistant should keep in mind, newest first.
    pub fn facts(&self, limit: usize) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT content FROM memories WHERE kind IN ('fact', 'preference') ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn update(&self, id: i64, content: &str) -> Result<bool> {
        let changed = self.conn.execute(
            "UPDATE memories SET content = ?1 WHERE id = ?2",
            params![content.trim(), id],
        )?;
        Ok(changed > 0)
    }

    pub fn delete(&self, id: i64) -> Result<bool> {
        let changed = self
            .conn
            .execute("DELETE FROM memories WHERE id = ?1", params![id])?;
        Ok(changed > 0)
    }

    pub fn delete_matching(&self, query: &str) -> Result<usize> {
        // A one or two letter query would match almost everything.
        if query.trim().chars().count() < 3 {
            return Ok(0);
        }
        let pattern = format!("%{}%", query.trim().to_ascii_lowercase());
        let changed = self.conn.execute(
            "DELETE FROM memories WHERE kind IN ('fact', 'preference') AND LOWER(content) LIKE ?1",
            params![pattern],
        )?;
        Ok(changed)
    }

    pub fn delete_latest_fact(&self) -> Result<Option<MemoryItem>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, kind, content, created_at FROM memories
             WHERE kind IN ('fact', 'preference')
             ORDER BY id DESC LIMIT 1",
        )?;
        let mut rows = stmt.query_map([], row_to_item)?;
        if let Some(item) = rows.next().transpose()? {
            self.delete(item.id)?;
            Ok(Some(item))
        } else {
            Ok(None)
        }
    }
}

fn row_to_item(row: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryItem> {
    Ok(MemoryItem {
        id: row.get(0)?,
        kind: row.get(1)?,
        content: row.get(2)?,
        created_at: row.get(3)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persists_memories_across_reopen() {
        let tmp = std::env::temp_dir().join(format!("fulldive_mem_test_{}.db", now_unix()));
        let _ = fs::remove_file(&tmp);
        {
            let store = MemoryStore::open(&tmp).unwrap();
            store.add("fact", "User prefers concise replies").unwrap();
        }
        {
            let store = MemoryStore::open(&tmp).unwrap();
            let items = store.list(10).unwrap();
            assert_eq!(items.len(), 1);
            assert_eq!(items[0].content, "User prefers concise replies");
        }
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn searches_updates_and_deletes_memories() {
        let store = MemoryStore::in_memory().unwrap();
        let id = store.add("fact", "Favorite editor is VS Code").unwrap();
        store.add("task", "Opened Notepad").unwrap();

        let hits = store.search("editor", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, id);

        assert!(store.update(id, "Favorite editor is Helix").unwrap());
        assert_eq!(
            store.search("helix", 10).unwrap()[0].content,
            "Favorite editor is Helix"
        );

        let removed = store.delete_latest_fact().unwrap().unwrap();
        assert_eq!(removed.id, id);
        assert!(store.search("helix", 10).unwrap().is_empty());
    }

    #[test]
    fn queries_yesterday_window() {
        let store = MemoryStore::in_memory().unwrap();
        let now = 1_700_000_000i64;
        let day = 86_400i64;
        store
            .add_at("task", "Yesterday task", now - day - 3600)
            .unwrap();
        store.add_at("task", "Today task", now - 600).unwrap();

        let yesterday = store.between(now - 2 * day, now - day, 10).unwrap();
        assert_eq!(yesterday.len(), 1);
        assert_eq!(yesterday[0].content, "Yesterday task");
    }

    #[test]
    fn detects_remember_yesterday_and_forget_intents() {
        assert_eq!(
            detect_memory_intent("Remember that my dog is Milo"),
            Some(MemoryIntent::Remember("my dog is Milo".to_string()))
        );
        assert_eq!(
            detect_memory_intent("What did we do yesterday?"),
            Some(MemoryIntent::RecallYesterday)
        );
        assert_eq!(
            detect_memory_intent("Forget that"),
            Some(MemoryIntent::Forget(None))
        );
        assert_eq!(
            detect_memory_intent("Forget about Milo"),
            Some(MemoryIntent::Forget(Some("Milo".to_string())))
        );
        assert_eq!(
            detect_memory_intent("What do you remember about Milo?"),
            Some(MemoryIntent::Search("Milo".to_string()))
        );
    }
}
