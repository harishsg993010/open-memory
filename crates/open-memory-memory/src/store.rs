//! SQLite storage for sessions, turns, chunks, and summaries

use chrono::{DateTime, TimeZone, Utc};
use open_memory_core::{Chunk, ChunkId, Error, Result, Session, SessionId, Summary, Turn};
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio_rusqlite::Connection as AsyncConnection;
use tracing::{debug, info, instrument};

/// SQLite store for session state
pub struct SqliteStore {
    conn: Arc<Mutex<AsyncConnection>>,
}

impl SqliteStore {
    /// Create a new SQLite store
    pub async fn new(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();

        // Ensure parent directory exists
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| Error::Database(format!("Failed to create data directory: {}", e)))?;
        }

        let conn = AsyncConnection::open(&path)
            .await
            .map_err(|e| Error::Database(format!("Failed to open database: {}", e)))?;

        let store = SqliteStore {
            conn: Arc::new(Mutex::new(conn)),
        };

        store.initialize().await?;

        info!(path = %path.display(), "SQLite store initialized");
        Ok(store)
    }

    /// Create an in-memory store for testing
    pub async fn in_memory() -> Result<Self> {
        let conn = AsyncConnection::open(":memory:")
            .await
            .map_err(|e| Error::Database(format!("Failed to open in-memory database: {}", e)))?;

        let store = SqliteStore {
            conn: Arc::new(Mutex::new(conn)),
        };

        store.initialize().await?;
        Ok(store)
    }

    /// Initialize the database schema
    async fn initialize(&self) -> Result<()> {
        let conn = self.conn.lock().await;

        conn.call(|conn| {
            conn.execute_batch(include_str!("../../../migrations/001_init.sql"))
                .map_err(|e| tokio_rusqlite::Error::Rusqlite(e))
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to initialize schema: {}", e)))?;

        Ok(())
    }

    // === Session Operations ===

    /// Create or update a session
    #[instrument(skip(self))]
    pub async fn upsert_session(&self, session: &Session) -> Result<()> {
        let session = session.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            conn.execute(
                "INSERT INTO sessions (session_id, tenant_id, user_id, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(session_id) DO UPDATE SET
                     tenant_id = excluded.tenant_id,
                     user_id = excluded.user_id,
                     updated_at = excluded.updated_at",
                params![
                    session.session_id.0,
                    session.tenant_id,
                    session.user_id,
                    session.created_at.timestamp(),
                    session.updated_at.timestamp(),
                ],
            )
            .map_err(tokio_rusqlite::Error::Rusqlite)?;
            Ok(())
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to upsert session: {}", e)))
    }

    /// Get a session by ID
    #[instrument(skip(self))]
    pub async fn get_session(&self, session_id: &SessionId) -> Result<Option<Session>> {
        let session_id = session_id.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT session_id, tenant_id, user_id, created_at, updated_at
                     FROM sessions WHERE session_id = ?1",
                )
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            let session = stmt
                .query_row(params![session_id.0], |row| {
                    Ok(Session {
                        session_id: SessionId::from_string(row.get::<_, String>(0)?),
                        tenant_id: row.get(1)?,
                        user_id: row.get(2)?,
                        created_at: Utc.timestamp_opt(row.get(3)?, 0).unwrap(),
                        updated_at: Utc.timestamp_opt(row.get(4)?, 0).unwrap(),
                    })
                })
                .optional()
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            Ok(session)
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to get session: {}", e)))
    }

    // === Turn Operations ===

    /// Insert a new turn
    #[instrument(skip(self))]
    pub async fn insert_turn(&self, turn: &Turn) -> Result<i64> {
        let turn = turn.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            conn.execute(
                "INSERT INTO turns (session_id, role, content, tokens, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    turn.session_id.0,
                    turn.role,
                    turn.content,
                    turn.tokens as i64,
                    turn.created_at.timestamp(),
                ],
            )
            .map_err(tokio_rusqlite::Error::Rusqlite)?;

            Ok(conn.last_insert_rowid())
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to insert turn: {}", e)))
    }

    /// Get turns for a session
    #[instrument(skip(self))]
    pub async fn get_turns(&self, session_id: &SessionId, limit: Option<usize>) -> Result<Vec<Turn>> {
        let session_id = session_id.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            let sql = match limit {
                Some(n) => format!(
                    "SELECT id, session_id, role, content, tokens, created_at
                     FROM turns WHERE session_id = ?1 ORDER BY id DESC LIMIT {}",
                    n
                ),
                None => "SELECT id, session_id, role, content, tokens, created_at
                         FROM turns WHERE session_id = ?1 ORDER BY id ASC"
                    .to_string(),
            };

            let mut stmt = conn.prepare(&sql).map_err(tokio_rusqlite::Error::Rusqlite)?;

            let turns: Vec<Turn> = stmt
                .query_map(params![session_id.0], |row| {
                    Ok(Turn {
                        id: row.get(0)?,
                        session_id: SessionId::from_string(row.get::<_, String>(1)?),
                        role: row.get(2)?,
                        content: row.get(3)?,
                        tokens: row.get::<_, i64>(4)? as usize,
                        created_at: Utc.timestamp_opt(row.get(5)?, 0).unwrap(),
                    })
                })
                .map_err(tokio_rusqlite::Error::Rusqlite)?
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            // If we used DESC ordering, reverse to get chronological order
            let turns = if limit.is_some() {
                turns.into_iter().rev().collect()
            } else {
                turns
            };

            Ok(turns)
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to get turns: {}", e)))
    }

    /// Get the last turn ID for a session
    #[instrument(skip(self))]
    pub async fn get_last_turn_id(&self, session_id: &SessionId) -> Result<Option<i64>> {
        let session_id = session_id.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            let mut stmt = conn
                .prepare("SELECT MAX(id) FROM turns WHERE session_id = ?1")
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            let id: Option<i64> = stmt
                .query_row(params![session_id.0], |row| row.get(0))
                .optional()
                .map_err(tokio_rusqlite::Error::Rusqlite)?
                .flatten();

            Ok(id)
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to get last turn ID: {}", e)))
    }

    /// Get turns after a specific ID
    #[instrument(skip(self))]
    pub async fn get_turns_after(&self, session_id: &SessionId, after_id: i64) -> Result<Vec<Turn>> {
        let session_id = session_id.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT id, session_id, role, content, tokens, created_at
                     FROM turns WHERE session_id = ?1 AND id > ?2 ORDER BY id ASC",
                )
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            let turns = stmt
                .query_map(params![session_id.0, after_id], |row| {
                    Ok(Turn {
                        id: row.get(0)?,
                        session_id: SessionId::from_string(row.get::<_, String>(1)?),
                        role: row.get(2)?,
                        content: row.get(3)?,
                        tokens: row.get::<_, i64>(4)? as usize,
                        created_at: Utc.timestamp_opt(row.get(5)?, 0).unwrap(),
                    })
                })
                .map_err(tokio_rusqlite::Error::Rusqlite)?
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            Ok(turns)
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to get turns after ID: {}", e)))
    }

    // === Chunk Operations ===

    /// Insert a new chunk
    #[instrument(skip(self))]
    pub async fn insert_chunk(&self, chunk: &Chunk) -> Result<()> {
        let chunk = chunk.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            conn.execute(
                "INSERT INTO chunks (chunk_id, session_id, turn_start, turn_end, seq, text, tokens, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    chunk.chunk_id.0,
                    chunk.session_id.0,
                    chunk.turn_start,
                    chunk.turn_end,
                    chunk.seq,
                    chunk.text,
                    chunk.tokens as i64,
                    chunk.created_at.timestamp(),
                ],
            )
            .map_err(tokio_rusqlite::Error::Rusqlite)?;
            Ok(())
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to insert chunk: {}", e)))
    }

    /// Get chunks for a session
    #[instrument(skip(self))]
    pub async fn get_chunks(&self, session_id: &SessionId) -> Result<Vec<Chunk>> {
        let session_id = session_id.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT chunk_id, session_id, turn_start, turn_end, seq, text, tokens, created_at
                     FROM chunks WHERE session_id = ?1 ORDER BY seq ASC",
                )
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            let chunks = stmt
                .query_map(params![session_id.0], |row| {
                    Ok(Chunk {
                        chunk_id: ChunkId::from_string(row.get::<_, String>(0)?),
                        session_id: SessionId::from_string(row.get::<_, String>(1)?),
                        turn_start: row.get(2)?,
                        turn_end: row.get(3)?,
                        seq: row.get(4)?,
                        text: row.get(5)?,
                        tokens: row.get::<_, i64>(6)? as usize,
                        created_at: Utc.timestamp_opt(row.get(7)?, 0).unwrap(),
                    })
                })
                .map_err(tokio_rusqlite::Error::Rusqlite)?
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            Ok(chunks)
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to get chunks: {}", e)))
    }

    /// Get the last chunk sequence number
    #[instrument(skip(self))]
    pub async fn get_last_chunk_seq(&self, session_id: &SessionId) -> Result<Option<i64>> {
        let session_id = session_id.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            let mut stmt = conn
                .prepare("SELECT MAX(seq) FROM chunks WHERE session_id = ?1")
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            let seq: Option<i64> = stmt
                .query_row(params![session_id.0], |row| row.get(0))
                .optional()
                .map_err(tokio_rusqlite::Error::Rusqlite)?
                .flatten();

            Ok(seq)
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to get last chunk seq: {}", e)))
    }

    /// Get the last chunked turn ID
    #[instrument(skip(self))]
    pub async fn get_last_chunked_turn(&self, session_id: &SessionId) -> Result<Option<i64>> {
        let session_id = session_id.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            let mut stmt = conn
                .prepare("SELECT MAX(turn_end) FROM chunks WHERE session_id = ?1")
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            let turn_id: Option<i64> = stmt
                .query_row(params![session_id.0], |row| row.get(0))
                .optional()
                .map_err(tokio_rusqlite::Error::Rusqlite)?
                .flatten();

            Ok(turn_id)
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to get last chunked turn: {}", e)))
    }

    // === Summary Operations ===

    /// Upsert a session summary
    #[instrument(skip(self))]
    pub async fn upsert_summary(&self, summary: &Summary) -> Result<()> {
        let summary = summary.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            conn.execute(
                "INSERT INTO summaries (session_id, summary, updated_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(session_id) DO UPDATE SET
                     summary = excluded.summary,
                     updated_at = excluded.updated_at",
                params![
                    summary.session_id.0,
                    summary.summary,
                    summary.updated_at.timestamp(),
                ],
            )
            .map_err(tokio_rusqlite::Error::Rusqlite)?;
            Ok(())
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to upsert summary: {}", e)))
    }

    /// Get a session summary
    #[instrument(skip(self))]
    pub async fn get_summary(&self, session_id: &SessionId) -> Result<Option<Summary>> {
        let session_id = session_id.clone();
        let conn = self.conn.lock().await;

        conn.call(move |conn| {
            let mut stmt = conn
                .prepare("SELECT session_id, summary, updated_at FROM summaries WHERE session_id = ?1")
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            let summary = stmt
                .query_row(params![session_id.0], |row| {
                    Ok(Summary {
                        session_id: SessionId::from_string(row.get::<_, String>(0)?),
                        summary: row.get(1)?,
                        updated_at: Utc.timestamp_opt(row.get(2)?, 0).unwrap(),
                    })
                })
                .optional()
                .map_err(tokio_rusqlite::Error::Rusqlite)?;

            Ok(summary)
        })
        .await
        .map_err(|e| Error::Database(format!("Failed to get summary: {}", e)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_session_crud() {
        let store = SqliteStore::in_memory().await.unwrap();

        let session = Session::new(SessionId::from_string("test-session"))
            .with_tenant("tenant-1")
            .with_user("user-1");

        store.upsert_session(&session).await.unwrap();

        let loaded = store
            .get_session(&session.session_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded.session_id.0, "test-session");
        assert_eq!(loaded.tenant_id, Some("tenant-1".to_string()));
    }

    #[tokio::test]
    async fn test_turn_crud() {
        let store = SqliteStore::in_memory().await.unwrap();

        let session_id = SessionId::from_string("test-session");
        let session = Session::new(session_id.clone());
        store.upsert_session(&session).await.unwrap();

        let turn1 = Turn::new(session_id.clone(), "user", "Hello", 5);
        let turn2 = Turn::new(session_id.clone(), "assistant", "Hi there!", 8);

        store.insert_turn(&turn1).await.unwrap();
        store.insert_turn(&turn2).await.unwrap();

        let turns = store.get_turns(&session_id, None).await.unwrap();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].role, "user");
        assert_eq!(turns[1].role, "assistant");
    }

    #[tokio::test]
    async fn test_chunk_crud() {
        let store = SqliteStore::in_memory().await.unwrap();

        let session_id = SessionId::from_string("test-session");
        let session = Session::new(session_id.clone());
        store.upsert_session(&session).await.unwrap();

        let chunk = Chunk::new(session_id.clone(), 1, 2, 0, "Test chunk content", 10);
        store.insert_chunk(&chunk).await.unwrap();

        let chunks = store.get_chunks(&session_id).await.unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, "Test chunk content");
    }
}
