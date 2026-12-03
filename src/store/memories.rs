//! Memory storage: recording, querying, bookkeeping, and atomic supersession.

use rusqlite::{Connection, OptionalExtension, Transaction, params};

use crate::error::{Error, Result};
use crate::store::{SqliteStore, codec};
use crate::types::{
    EpisodeId, Memory, MemoryId, MemoryKind, MemoryStatus, NewMemory, Scope, StoredMemory,
    Timestamp, Trust,
};

/// Filter criteria for [`SqliteStore::list_memories`].
///
/// Unset fields impose no restriction: [`MemoryFilter::default()`] matches
/// every memory visible to the caller's scope, across all kinds, statuses, and
/// times.
///
/// ```
/// use std::sync::Arc;
///
/// use cortextual::ports::Clock;
/// use cortextual::store::{MemoryFilter, SqliteStore};
/// use cortextual::testing::ManualClock;
/// use cortextual::types::{MemoryKind, NewMemory, Scope, Timestamp};
///
/// let clock: Arc<dyn Clock> = Arc::new(ManualClock::new(Timestamp::from_secs(100).unwrap()));
/// let mut store = SqliteStore::open_in_memory(clock).unwrap();
/// let scope: Scope = "acme/alice//".parse().unwrap();
///
/// let draft =
///     NewMemory::authored(scope.clone(), MemoryKind::Semantic, "Alice lives in Paris").unwrap();
/// let saved = store.record_memory(draft).unwrap();
///
/// let active = store
///     .list_memories(&scope, &MemoryFilter::active(), 10)
///     .unwrap();
/// assert_eq!(active, [saved]);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryFilter {
    status: Option<MemoryStatus>,
    kind: Option<MemoryKind>,
    valid_at: Option<Timestamp>,
    believed_at: Option<Timestamp>,
}

impl MemoryFilter {
    /// A filter matching only [`Active`](MemoryStatus::Active) memories.
    pub fn active() -> Self {
        Self::default().with_status(MemoryStatus::Active)
    }

    /// Restricts results to memories with `status`.
    #[must_use]
    pub fn with_status(mut self, status: MemoryStatus) -> Self {
        self.status = Some(status);
        self
    }

    /// Restricts results to memories of `kind`.
    #[must_use]
    pub fn with_kind(mut self, kind: MemoryKind) -> Self {
        self.kind = Some(kind);
        self
    }

    /// Restricts results to memories whose valid interval contains `at`.
    #[must_use]
    pub fn with_valid_at(mut self, at: Timestamp) -> Self {
        self.valid_at = Some(at);
        self
    }

    /// Restricts results to memories held as current at record time `at`.
    #[must_use]
    pub fn with_believed_at(mut self, at: Timestamp) -> Self {
        self.believed_at = Some(at);
        self
    }

    /// The required status, if any.
    pub fn status(&self) -> Option<MemoryStatus> {
        self.status
    }

    /// The required kind, if any.
    pub fn kind(&self) -> Option<MemoryKind> {
        self.kind
    }

    /// The world-time instant being queried, if any.
    pub fn valid_at(&self) -> Option<Timestamp> {
        self.valid_at
    }

    /// The record-time instant being queried, if any.
    pub fn believed_at(&self) -> Option<Timestamp> {
        self.believed_at
    }
}

impl SqliteStore {
    /// Stamps `draft` with a fresh id and the current reading of the store's
    /// clock, and writes the memory and its provenance links inside one
    /// transaction.
    ///
    /// Source episodes referenced by `draft` must already exist in the episode
    /// table.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTimestamp`] if the store's clock is outside the
    /// range a [`MemoryId`] can represent, or [`Error::Storage`] if writing
    /// fails (such as when a source episode is missing)
    pub fn record_memory(&mut self, draft: NewMemory) -> Result<Memory> {
        let now = self.clock.now();
        let id = MemoryId::generate_at(now)?;
        let memory = draft.into_memory(id, now);

        let tx = self.conn.transaction().map_err(Error::storage)?;
        insert_memory(&tx, &memory)?;
        tx.commit().map_err(Error::storage)?;

        Ok(memory)
    }

    /// Reads one memory by `id` if it is visible to `scope`, or `None` if it
    /// does not exist or belongs to a narrower or unrelated scope.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Storage`] if querying SQLite fails, or
    /// [`Error::CorruptData`] if the stored row fails invariant checks.
    pub fn get_memory(&self, scope: &Scope, id: MemoryId) -> Result<Option<Memory>> {
        get_memory_conn(&self.conn, scope, id)
    }

    /// Lists up to `limit` memories visible to `scope` that match `filter`.
    ///
    /// Ordered newest-first by `recorded_at`, with ties broken by insertion
    /// order (newest first). Returns an empty vector when `limit` is zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Storage`] if querying SQLite fails, or
    /// [`Error::CorruptData`] if any returned row fails invariant checks.
    pub fn list_memories(
        &self,
        scope: &Scope,
        filter: &MemoryFilter,
        limit: usize,
    ) -> Result<Vec<Memory>> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let (tenant, user, agent, session) = codec::scope_parts(scope);
        let status = filter.status().map(MemoryStatus::as_str);
        let kind = filter.kind().map(MemoryKind::as_str);
        let valid_at = filter.valid_at().map(Timestamp::to_micros);
        let believed_at = filter.believed_at().map(Timestamp::to_micros);
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);

        let raw_rows = {
            let mut stmt = self
                .conn
                .prepare_cached(
                    "SELECT id, tenant_id, user_id, agent_id, session_id, kind, text,
                            importance, confidence, trust, status, valid_from, valid_to,
                            recorded_at, superseded_at, superseded_by, last_accessed, access_count
                     FROM memory
                     WHERE tenant_id = ?1
                       AND user_id = ?2
                       AND (agent_id IS NULL OR agent_id = ?3)
                       AND (session_id IS NULL OR session_id = ?4)
                       AND (?5 IS NULL OR status = ?5)
                       AND (?6 IS NULL OR kind = ?6)
                       AND (?7 IS NULL OR ((valid_from IS NULL OR valid_from <= ?7)
                                           AND (valid_to IS NULL OR ?7 < valid_to)))
                       AND (?8 IS NULL OR (recorded_at <= ?8
                                           AND (superseded_at IS NULL OR ?8 < superseded_at)))
                     ORDER BY recorded_at DESC, seq DESC
                     LIMIT ?9",
                )
                .map_err(Error::storage)?;

            let rows = stmt
                .query_map(
                    params![
                        tenant,
                        user,
                        agent,
                        session,
                        status,
                        kind,
                        valid_at,
                        believed_at,
                        limit
                    ],
                    RawMemoryRow::from_row,
                )
                .map_err(Error::storage)?;

            let mut collected = Vec::new();
            for row in rows {
                collected.push(row.map_err(Error::storage)?);
            }
            collected
        };

        let mut memories = Vec::with_capacity(raw_rows.len());
        for raw in raw_rows {
            let id: MemoryId = codec::decode_id(&raw.id)?;
            let sources = load_sources(&self.conn, id)?;
            memories.push(raw.into_memory(sources)?);
        }
        Ok(memories)
    }

    /// Records an access on a memory visible to `scope` using the store's
    /// clock, returning the updated memory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] if the memory does not exist or is outside
    /// `scope`, [`Error::CorruptData`] if the stored row fails invariant checks,
    /// or [`Error::Storage`] if reading or updating SQLite fails.
    pub fn touch_memory(&mut self, scope: &Scope, id: MemoryId) -> Result<Memory> {
        let now = self.clock.now();
        let tx = self.conn.transaction().map_err(Error::storage)?;
        let Some(mut memory) = get_memory_conn(&tx, scope, id)? else {
            return Err(Error::NotFound {
                kind: "memory",
                id: id.to_string(),
            });
        };

        memory.touch(now);
        {
            let mut stmt = tx
                .prepare_cached(
                    "UPDATE memory SET access_count = ?1, last_accessed = ?2 WHERE id = ?3",
                )
                .map_err(Error::storage)?;
            stmt.execute(params![
                i64::from(memory.access_count()),
                memory.last_accessed().to_micros(),
                memory.id().as_bytes().as_slice(),
            ])
            .map_err(Error::storage)?;
        }

        tx.commit().map_err(Error::storage)?;
        Ok(memory)
    }

    /// Moves a memory visible to `scope` among the active, archived, and
    /// quarantined states, returning the updated memory.
    ///
    /// See [`MemoryStatus::can_move_to`] for allowed transitions. To supersede
    /// an active memory, use [`supersede_memory`](Self::supersede_memory).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] if the memory does not exist or is outside
    /// `scope`, [`Error::InvalidMemory`] if the move is not allowed,
    /// [`Error::CorruptData`] if the stored row fails invariant checks, or
    /// [`Error::Storage`] if reading or updating SQLite fails.
    pub fn set_memory_status(
        &mut self,
        scope: &Scope,
        id: MemoryId,
        to: MemoryStatus,
    ) -> Result<Memory> {
        let tx = self.conn.transaction().map_err(Error::storage)?;
        let Some(mut memory) = get_memory_conn(&tx, scope, id)? else {
            return Err(Error::NotFound {
                kind: "memory",
                id: id.to_string(),
            });
        };

        memory.set_status(to)?;
        {
            let mut stmt = tx
                .prepare_cached("UPDATE memory SET status = ?1 WHERE id = ?2")
                .map_err(Error::storage)?;
            stmt.execute(params![
                memory.status().as_str(),
                memory.id().as_bytes().as_slice()
            ])
            .map_err(Error::storage)?;
        }

        tx.commit().map_err(Error::storage)?;
        Ok(memory)
    }

    /// Atomically marks `target` as superseded by `replacement` and stores
    /// `replacement` as a new active memory, returning `(superseded, replacement)`
    ///
    /// Both memories are stamped with the same clock reading. If `replacement`
    /// has a valid-time start (as memories derived from episodes always do),
    /// that instant closes `target`'s valid interval; otherwie the current
    /// clock reading is used.
    ///
    /// `target` must be visible to `scope`, and `replacement`'s scope must
    /// cover `target`'s scope so a replacement is never narrower than what it
    /// replaces or in a different tenant or user.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFound`] if `target` does not exist or is outside
    /// `scope`, [`Error::InvalidScope`] if `replacement`'s scope does not
    /// cover `target`'s scope, [`Error::InvalidTimestamp`] if the store's
    /// clock is outside the id range, [`Error::InvalidMemory`] or
    /// [`Error::InvalidInterval`] if the supersession is illegal,
    /// [`Error::CorruptData`] if the stored `target` row is corrupt, or
    /// [`Error::Storage`] if writing fails (such as a missing source episode).
    pub fn supersede_memory(
        &mut self,
        scope: &Scope,
        target: MemoryId,
        replacement: NewMemory,
    ) -> Result<(Memory, Memory)> {
        let now = self.clock.now();
        let successor_id = MemoryId::generate_at(now)?;

        let tx = self.conn.transaction().map_err(Error::storage)?;
        let Some(mut old) = get_memory_conn(&tx, scope, target)? else {
            return Err(Error::NotFound {
                kind: "memory",
                id: target.to_string(),
            });
        };

        if !replacement.scope().covers(old.scope()) {
            return Err(Error::InvalidScope(format!(
                "replacement scope {} does not cover superseded memory scope {}",
                replacement.scope(),
                old.scope()
            )));
        }

        let valid_end = replacement.valid().start().unwrap_or(now);
        let successor = replacement.into_memory(successor_id, now);
        old.supersede(successor.id(), valid_end, now)?;

        insert_memory(&tx, &successor)?;
        {
            let mut stmt = tx
                .prepare_cached(
                    "UPDATE memory
                     SET status = ?1, valid_to = ?2, superseded_at = ?3, superseded_by = ?4
                     WHERE id = ?5",
                )
                .map_err(Error::storage)?;
            stmt.execute(params![
                old.status().as_str(),
                old.valid().end().map(Timestamp::to_micros),
                old.superseded_at().map(Timestamp::to_micros),
                successor_id.as_bytes().as_slice(),
                old.id().as_bytes().as_slice(),
            ])
            .map_err(Error::storage)?;
        }

        tx.commit().map_err(Error::storage)?;
        Ok((old, successor))
    }
}

fn get_memory_conn(conn: &Connection, scope: &Scope, id: MemoryId) -> Result<Option<Memory>> {
    let (tenant, user, agent, session) = codec::scope_parts(scope);
    let raw = {
        let mut stmt = conn
            .prepare_cached(
                "SELECT id, tenant_id, user_id, agent_id, session_id, kind, text,
                        importance, confidence, trust, status, valid_from, valid_to,
                        recorded_at, superseded_at, superseded_by, last_accessed, access_count
                 FROM memory
                 WHERE id = ?1
                   AND tenant_id = ?2
                   AND user_id = ?3
                   AND (agent_id IS NULL OR agent_id = ?4)
                   AND (session_id IS NULL OR session_id = ?5)",
            )
            .map_err(Error::storage)?;

        stmt.query_row(
            params![id.as_bytes().as_slice(), tenant, user, agent, session],
            RawMemoryRow::from_row,
        )
        .optional()
        .map_err(Error::storage)?
    };

    let Some(raw) = raw else {
        return Ok(None);
    };
    let decoded_id: MemoryId = codec::decode_id(&raw.id)?;
    let sources = load_sources(conn, decoded_id)?;
    raw.into_memory(sources).map(Some)
}

fn load_sources(conn: &Connection, memory_id: MemoryId) -> Result<Vec<EpisodeId>> {
    let mut stmt = conn
        .prepare_cached(
            "SELECT episode_id
             FROM memory_source
             WHERE memory_id = ?1
             ORDER BY position ASC",
        )
        .map_err(Error::storage)?;

    let rows = stmt
        .query_map(params![memory_id.as_bytes().as_slice()], |row| {
            row.get::<_, Vec<u8>>(0)
        })
        .map_err(Error::storage)?;

    let mut sources = Vec::new();
    for row in rows {
        let bytes = row.map_err(Error::storage)?;
        sources.push(codec::decode_id(&bytes)?);
    }
    Ok(sources)
}

fn insert_memory(tx: &Transaction<'_>, memory: &Memory) -> Result<()> {
    let (tenant, user, agent, session) = codec::scope_parts(memory.scope());
    let superseded_by = memory.superseded_by();
    let superseded_by_bytes = superseded_by.as_ref().map(|id| id.as_bytes().as_slice());

    {
        let mut stmt = tx
            .prepare_cached(
                "INSERT INTO memory
                     (id, tenant_id, user_id, agent_id, session_id, kind, text,
                      importance, confidence, trust, status, valid_from, valid_to,
                      recorded_at, superseded_at, superseded_by, last_accessed, access_count)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13,
                         ?14, ?15, ?16, ?17, ?18)",
            )
            .map_err(Error::storage)?;

        stmt.execute(params![
            memory.id().as_bytes().as_slice(),
            tenant,
            user,
            agent,
            session,
            memory.kind().as_str(),
            memory.text(),
            memory.importance(),
            memory.confidence(),
            memory.trust().as_str(),
            memory.status().as_str(),
            memory.valid().start().map(Timestamp::to_micros),
            memory.valid().end().map(Timestamp::to_micros),
            memory.recorded_at().to_micros(),
            memory.superseded_at().map(Timestamp::to_micros),
            superseded_by_bytes,
            memory.last_accessed().to_micros(),
            i64::from(memory.access_count()),
        ])
        .map_err(Error::storage)?;
    }

    if !memory.sources().is_empty() {
        let mut link_stmt = tx
            .prepare_cached(
                "INSERT INTO memory_source (memory_id, episode_id, position)
                 VALUES (?1, ?2, ?3)",
            )
            .map_err(Error::storage)?;

        for (position, episode_id) in memory.sources().iter().enumerate() {
            let position = i64::try_from(position)
                .map_err(|_| Error::InvalidMemory("too many source episodes".to_owned()))?;
            link_stmt
                .execute(params![
                    memory.id().as_bytes().as_slice(),
                    episode_id.as_bytes().as_slice(),
                    position,
                ])
                .map_err(Error::storage)?;
        }
    }

    Ok(())
}

struct RawMemoryRow {
    id: Vec<u8>,
    tenant_id: String,
    user_id: String,
    agent_id: Option<String>,
    session_id: Option<String>,
    kind: String,
    text: String,
    importance: f32,
    confidence: f32,
    trust: String,
    status: String,
    valid_from: Option<i64>,
    valid_to: Option<i64>,
    recorded_at: i64,
    superseded_at: Option<i64>,
    superseded_by: Option<Vec<u8>>,
    last_accessed: i64,
    access_count: i64,
}

impl RawMemoryRow {
    fn from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            id: row.get(0)?,
            tenant_id: row.get(1)?,
            user_id: row.get(2)?,
            agent_id: row.get(3)?,
            session_id: row.get(4)?,
            kind: row.get(5)?,
            text: row.get(6)?,
            importance: row.get(7)?,
            confidence: row.get(8)?,
            trust: row.get(9)?,
            status: row.get(10)?,
            valid_from: row.get(11)?,
            valid_to: row.get(12)?,
            recorded_at: row.get(13)?,
            superseded_at: row.get(14)?,
            superseded_by: row.get(15)?,
            last_accessed: row.get(16)?,
            access_count: row.get(17)?,
        })
    }

    fn into_memory(self, sources: Vec<EpisodeId>) -> Result<Memory> {
        let id: MemoryId = codec::decode_id(&self.id)?;
        let scope =
            codec::decode_scope(self.tenant_id, self.user_id, self.agent_id, self.session_id)?;
        let kind: MemoryKind = codec::decode_enum(&self.kind)?;
        let trust: Trust = codec::decode_enum(&self.trust)?;
        let status: MemoryStatus = codec::decode_enum(&self.status)?;
        let superseded_by = self
            .superseded_by
            .as_deref()
            .map(codec::decode_id)
            .transpose()?;
        let access_count = u32::try_from(self.access_count).map_err(|_| {
            Error::CorruptData(format!(
                "memory {id} has invalid access count {}",
                self.access_count
            ))
        })?;

        Memory::restore(StoredMemory {
            id,
            scope,
            kind,
            text: self.text,
            importance: self.importance,
            confidence: self.confidence,
            trust,
            status,
            valid_from: self.valid_from.map(Timestamp::from_micros),
            valid_to: self.valid_to.map(Timestamp::from_micros),
            recorded_at: Timestamp::from_micros(self.recorded_at),
            superseded_at: self.superseded_at.map(Timestamp::from_micros),
            superseded_by,
            sources,
            last_accessed: Timestamp::from_micros(self.last_accessed),
            access_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;
    use crate::ports::Clock;
    use crate::testing::ManualClock;
    use crate::types::{Episode, EpisodeKind, Interval, NewEpisode};

    fn secs(s: i64) -> Timestamp {
        Timestamp::from_secs(s).unwrap()
    }

    fn scope(key: &str) -> Scope {
        key.parse().unwrap()
    }

    fn store_at(seconds: i64) -> (SqliteStore, Arc<ManualClock>) {
        let manual = Arc::new(ManualClock::new(secs(seconds)));
        let shared: Arc<dyn Clock> = manual.clone();
        let store = SqliteStore::open_in_memory(shared).unwrap();
        (store, manual)
    }

    fn append_episode(
        store: &mut SqliteStore,
        key: &str,
        kind: EpisodeKind,
        content: &str,
        occurred_at: i64,
    ) -> Episode {
        store
            .append_episode(
                NewEpisode::new(scope(key), kind, content)
                    .unwrap()
                    .with_occurred_at(secs(occurred_at)),
            )
            .unwrap()
    }

    fn count_rows(store: &SqliteStore, table: &str) -> i64 {
        let sql = format!("SELECT count(*) FROM {table}");
        store.conn.query_row(&sql, [], |row| row.get(0)).unwrap()
    }

    #[test]
    fn record_and_get_round_trips_derived_and_authored_memories() {
        let (mut store, clock) = store_at(1_000);
        let full_scope = scope("acme/alice/bot/s1");
        let bare_scope = scope("acme/alice//");

        let ep1 = append_episode(
            &mut store,
            "acme/alice/bot/s1",
            EpisodeKind::UserMessage,
            "I live in Paris",
            500,
        );
        let ep2 = append_episode(
            &mut store,
            "acme/alice/bot/s1",
            EpisodeKind::Document,
            "Passport issued in Paris",
            400,
        );

        let derived = store
            .record_memory(
                NewMemory::from_episodes(
                    full_scope.clone(),
                    MemoryKind::Semantic,
                    "Alice lives in Paris",
                    &[ep2.clone(), ep1.clone()],
                )
                .unwrap()
                .with_importance(8.5)
                .unwrap()
                .with_confidence(0.9)
                .unwrap(),
            )
            .unwrap();

        assert_eq!(derived.trust(), Trust::External);
        assert_eq!(derived.sources(), &[ep2.id(), ep1.id()]);
        assert_eq!(derived.valid(), Interval::since(secs(400)));
        assert_eq!(derived.recorded_at(), secs(1_000));
        assert_eq!(derived.id().timestamp(), Some(secs(1_000)));
        assert_eq!(
            store.get_memory(&full_scope, derived.id()).unwrap(),
            Some(derived)
        );

        clock.advance(Duration::from_secs(10));
        for kind in MemoryKind::ALL {
            let saved = store
                .record_memory(
                    NewMemory::authored(bare_scope.clone(), *kind, format!("authored {kind}"))
                        .unwrap(),
                )
                .unwrap();
            assert_eq!(saved.trust(), Trust::System);
            assert_eq!(saved.sources(), []);
            assert_eq!(
                store.get_memory(&bare_scope, saved.id()).unwrap(),
                Some(saved)
            );
        }
    }

    #[test]
    fn get_memory_returns_none_when_missing() {
        let (store, _) = store_at(1_000);
        assert_eq!(
            store
                .get_memory(&scope("acme/alice//"), MemoryId::generate())
                .unwrap(),
            None
        );
    }

    #[test]
    fn record_fails_before_writing_if_clock_is_outside_id_range() {
        let manual = Arc::new(ManualClock::new(Timestamp::from_micros(-1)));
        let clock: Arc<dyn Clock> = manual;
        let mut store = SqliteStore::open_in_memory(clock).unwrap();

        let err = store
            .record_memory(
                NewMemory::authored(scope("acme/alice//"), MemoryKind::Semantic, "fact").unwrap(),
            )
            .unwrap_err();
        assert!(matches!(err, Error::InvalidTimestamp(_)), "{err}");
        assert_eq!(count_rows(&store, "memory"), 0);
    }

    #[test]
    fn record_rolls_back_completely_if_a_source_episode_is_missing() {
        let (mut store, _) = store_at(1_000);
        let saved_ep = append_episode(
            &mut store,
            "acme/alice//",
            EpisodeKind::UserMessage,
            "saved",
            900,
        );
        let unsaved_ep = NewEpisode::new(
            scope("acme/alice//"),
            EpisodeKind::UserMessage,
            "never stored",
        )
        .unwrap()
        .into_episode(EpisodeId::generate_at(secs(950)).unwrap(), secs(950));

        let draft = NewMemory::from_episodes(
            scope("acme/alice//"),
            MemoryKind::Semantic,
            "orphan fact",
            &[saved_ep, unsaved_ep],
        )
        .unwrap();

        let err = store.record_memory(draft).unwrap_err();
        assert!(matches!(err, Error::Storage(_)), "{err}");
        assert_eq!(count_rows(&store, "memory"), 0);
        assert_eq!(count_rows(&store, "memory_source"), 0);

        let fts_hits: i64 = store
            .conn
            .query_row(
                "SELECT count(*) FROM memory_fts WHERE memory_fts MATCH 'orphan'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(fts_hits, 0);
    }

    #[test]
    fn list_memories_filters_by_status_kind_and_limit_in_newest_first_order() {
        let (mut store, clock) = store_at(1_000);
        let s = scope("acme/alice//");

        let first = store
            .record_memory(NewMemory::authored(s.clone(), MemoryKind::Semantic, "first").unwrap())
            .unwrap();
        let second = store
            .record_memory(NewMemory::authored(s.clone(), MemoryKind::Episodic, "second").unwrap())
            .unwrap();
        clock.advance(Duration::from_secs(5));
        let third = store
            .record_memory(NewMemory::authored(s.clone(), MemoryKind::Procedural, "third").unwrap())
            .unwrap();
        let archived = store
            .set_memory_status(&s, second.id(), MemoryStatus::Archived)
            .unwrap();

        assert_eq!(
            store
                .list_memories(&s, &MemoryFilter::default(), 0)
                .unwrap(),
            []
        );
        assert_eq!(
            store
                .list_memories(&s, &MemoryFilter::default(), 10)
                .unwrap(),
            [third.clone(), archived.clone(), first.clone()]
        );
        assert_eq!(
            store
                .list_memories(&s, &MemoryFilter::default(), 2)
                .unwrap(),
            [third.clone(), archived.clone()]
        );
        assert_eq!(
            store
                .list_memories(&s, &MemoryFilter::active(), 10)
                .unwrap(),
            [third, first]
        );
        assert_eq!(
            store
                .list_memories(
                    &s,
                    &MemoryFilter::default().with_kind(MemoryKind::Episodic),
                    10
                )
                .unwrap(),
            [archived]
        );
        assert_eq!(
            store
                .list_memories(
                    &s,
                    &MemoryFilter::active().with_kind(MemoryKind::Episodic),
                    10
                )
                .unwrap(),
            []
        );
    }

    #[test]
    fn queries_and_mutations_enforce_scope_coverage() {
        let (mut store, _) = store_at(1_000);
        let save = |store: &mut SqliteStore, key: &str| {
            store
                .record_memory(NewMemory::authored(scope(key), MemoryKind::Semantic, key).unwrap())
                .unwrap()
        };

        let user_wide = save(&mut store, "acme/alice//");
        let agent_wide = save(&mut store, "acme/alice/bot/");
        let session_wide = save(&mut store, "acme/alice//s1");
        let narrow = save(&mut store, "acme/alice/bot/s1");
        let other_session = save(&mut store, "acme/alice/bot/s2");
        let other_agent = save(&mut store, "acme/alice/other/");
        let other_user = save(&mut store, "acme/bob//");
        let other_tenant = save(&mut store, "globex/alice//");

        let reader = scope("acme/alice/bot/s1");
        assert_eq!(
            store
                .list_memories(&reader, &MemoryFilter::default(), 20)
                .unwrap(),
            [
                narrow.clone(),
                session_wide.clone(),
                agent_wide.clone(),
                user_wide.clone(),
            ]
        );

        for forbidden in [&other_session, &other_agent, &other_user, &other_tenant] {
            assert_eq!(store.get_memory(&reader, forbidden.id()).unwrap(), None);
            assert!(matches!(
                store.touch_memory(&reader, forbidden.id()),
                Err(Error::NotFound { kind: "memory", .. })
            ));
            assert!(matches!(
                store.set_memory_status(&reader, forbidden.id(), MemoryStatus::Archived),
                Err(Error::NotFound { kind: "memory", .. })
            ));
            let replacement =
                NewMemory::authored(reader.clone(), MemoryKind::Semantic, "replacement").unwrap();
            assert!(matches!(
                store.supersede_memory(&reader, forbidden.id(), replacement),
                Err(Error::NotFound { kind: "memory", .. })
            ));
        }

        // Broad readers cannot touch or read narrower memories.
        let broad_reader = scope("acme/alice//");
        assert_eq!(
            store
                .list_memories(&broad_reader, &MemoryFilter::default(), 20)
                .unwrap(),
            [user_wide]
        );
        assert_eq!(
            store.get_memory(&broad_reader, agent_wide.id()).unwrap(),
            None
        );
        assert!(matches!(
            store.touch_memory(&broad_reader, agent_wide.id()),
            Err(Error::NotFound { kind: "memory", .. })
        ));
    }

    #[test]
    fn list_memories_matches_rust_valid_at_and_believed_at_across_the_timeline() {
        let (mut store, clock) = store_at(110);
        let s = scope("acme/alice//");

        let ep_paris = append_episode(
            &mut store,
            "acme/alice//",
            EpisodeKind::UserMessage,
            "I live in Paris",
            100,
        );
        let paris = store
            .record_memory(
                NewMemory::from_episodes(
                    s.clone(),
                    MemoryKind::Semantic,
                    "Alice lives in Paris",
                    std::slice::from_ref(&ep_paris),
                )
                .unwrap(),
            )
            .unwrap();

        // A bounded memory that gets archived at t=220; archiving never erases
        // what we believed at earlier or later times.
        clock.set(secs(120));
        let trip = store
            .record_memory(
                NewMemory::authored(s.clone(), MemoryKind::Episodic, "Visiting Lyon")
                    .unwrap()
                    .with_valid(Interval::between(secs(50), secs(150)).unwrap()),
            )
            .unwrap();

        clock.set(secs(210));
        let ep_berlin = append_episode(
            &mut store,
            "acme/alice//",
            EpisodeKind::UserMessage,
            "I moved to Berlin",
            200,
        );
        let (paris_after, berlin) = store
            .supersede_memory(
                &s,
                paris.id(),
                NewMemory::from_episodes(
                    s.clone(),
                    MemoryKind::Semantic,
                    "Alice lives in Berlin",
                    std::slice::from_ref(&ep_berlin),
                )
                .unwrap(),
            )
            .unwrap();

        clock.set(secs(220));
        let trip_after = store
            .set_memory_status(&s, trip.id(), MemoryStatus::Archived)
            .unwrap();

        let all = [berlin, trip_after, paris_after];

        for t in [
            50, 99, 100, 109, 110, 120, 149, 150, 199, 200, 209, 210, 220, 300,
        ] {
            let at = secs(t);

            let sql_valid = store
                .list_memories(&s, &MemoryFilter::default().with_valid_at(at), 10)
                .unwrap();
            let rust_valid: Vec<Memory> = all.iter().filter(|m| m.valid_at(at)).cloned().collect();
            assert_eq!(sql_valid, rust_valid, "valid_at({t})");

            let sql_believed = store
                .list_memories(&s, &MemoryFilter::default().with_believed_at(at), 10)
                .unwrap();
            let rust_believed: Vec<Memory> =
                all.iter().filter(|m| m.believed_at(at)).cloned().collect();
            assert_eq!(sql_believed, rust_believed, "believed_at({t})");
        }
    }

    #[test]
    fn touch_memory_increments_access_count_and_keeps_last_accessed_monotonic() {
        let (mut store, clock) = store_at(100);
        let s = scope("acme/alice//");
        let saved = store
            .record_memory(NewMemory::authored(s.clone(), MemoryKind::Semantic, "fact").unwrap())
            .unwrap();

        clock.set(secs(150));
        let touched = store.touch_memory(&s, saved.id()).unwrap();
        assert_eq!(touched.access_count(), 1);
        assert_eq!(touched.last_accessed(), secs(150));

        clock.set(secs(120));
        let skewed = store.touch_memory(&s, saved.id()).unwrap();
        assert_eq!(skewed.access_count(), 2);
        assert_eq!(skewed.last_accessed(), secs(150));
        assert_eq!(store.get_memory(&s, saved.id()).unwrap(), Some(skewed));
    }

    #[test]
    fn set_memory_status_moves_among_reversible_states_and_rejects_illegal_moves() {
        let (mut store, clock) = store_at(100);
        let s = scope("acme/alice//");
        let saved = store
            .record_memory(NewMemory::authored(s.clone(), MemoryKind::Semantic, "fact").unwrap())
            .unwrap();

        let archived = store
            .set_memory_status(&s, saved.id(), MemoryStatus::Archived)
            .unwrap();
        assert_eq!(archived.status(), MemoryStatus::Archived);

        let quarantined = store
            .set_memory_status(&s, saved.id(), MemoryStatus::Quarantined)
            .unwrap();
        assert_eq!(quarantined.status(), MemoryStatus::Quarantined);

        let reactivated = store
            .set_memory_status(&s, saved.id(), MemoryStatus::Active)
            .unwrap();
        assert_eq!(reactivated.status(), MemoryStatus::Active);

        let err = store
            .set_memory_status(&s, saved.id(), MemoryStatus::Superseded)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidMemory(_)), "{err}");
        assert_eq!(store.get_memory(&s, saved.id()).unwrap(), Some(reactivated));

        clock.advance(Duration::from_secs(10));
        let replacement =
            NewMemory::authored(s.clone(), MemoryKind::Semantic, "newer fact").unwrap();
        let (superseded, _) = store.supersede_memory(&s, saved.id(), replacement).unwrap();
        for &to in MemoryStatus::ALL {
            assert!(matches!(
                store.set_memory_status(&s, superseded.id(), to),
                Err(Error::InvalidMemory(_))
            ));
        }
    }

    #[test]
    fn supersede_memory_is_atomic_and_rejects_invalid_attempts() {
        let (mut store, clock) = store_at(100);
        let user_scope = scope("acme/alice//");
        let agent_scope = scope("acme/alice/bot/");
        let other_user = scope("acme/bob//");

        let original = store
            .record_memory(
                NewMemory::authored(user_scope.clone(), MemoryKind::Semantic, "user fact")
                    .unwrap()
                    .with_valid(Interval::since(secs(50))),
            )
            .unwrap();

        // Missing target.
        let missing = store
            .supersede_memory(
                &user_scope,
                MemoryId::generate(),
                NewMemory::authored(user_scope.clone(), MemoryKind::Semantic, "x").unwrap(),
            )
            .unwrap_err();
        assert!(matches!(missing, Error::NotFound { kind: "memory", .. }));
        assert_eq!(count_rows(&store, "memory"), 1);

        // Replacement narrower than target (agent replacing user-wide).
        let narrower = store
            .supersede_memory(
                &user_scope,
                original.id(),
                NewMemory::authored(agent_scope, MemoryKind::Semantic, "narrower").unwrap(),
            )
            .unwrap_err();
        assert!(matches!(narrower, Error::InvalidScope(_)), "{narrower}");
        assert_eq!(count_rows(&store, "memory"), 1);

        // Replacement in another user's scope
        let cross_user = store
            .supersede_memory(
                &user_scope,
                original.id(),
                NewMemory::authored(other_user, MemoryKind::Semantic, "other").unwrap(),
            )
            .unwrap_err();
        assert!(matches!(cross_user, Error::InvalidScope(_)), "{cross_user}");
        assert_eq!(count_rows(&store, "memory"), 1);

        // Rewound clock before recorded_at.
        clock.set(secs(99));
        let before_record = store
            .supersede_memory(
                &user_scope,
                original.id(),
                NewMemory::authored(user_scope.clone(), MemoryKind::Semantic, "too early").unwrap(),
            )
            .unwrap_err();
        assert!(matches!(before_record, Error::InvalidMemory(_)));
        assert_eq!(count_rows(&store, "memory"), 1);

        // Replacement starts before target's valid_from.
        clock.set(secs(150));
        let inverted = store
            .supersede_memory(
                &user_scope,
                original.id(),
                NewMemory::authored(user_scope.clone(), MemoryKind::Semantic, "inverted")
                    .unwrap()
                    .with_valid(Interval::since(secs(40))),
            )
            .unwrap_err();
        assert!(matches!(inverted, Error::InvalidInterval(_)));
        assert_eq!(count_rows(&store, "memory"), 1);
        assert_eq!(count_rows(&store, "memory_source"), 0);
        assert_eq!(
            store.get_memory(&user_scope, original.id()).unwrap(),
            Some(original.clone())
        );

        // Valid supersession succeeds, and a second attempt is refused
        let (superseded, replacement) = store
            .supersede_memory(
                &user_scope,
                original.id(),
                NewMemory::authored(user_scope.clone(), MemoryKind::Semantic, "updated").unwrap(),
            )
            .unwrap();

        assert_eq!(superseded.status(), MemoryStatus::Superseded);
        assert_eq!(superseded.superseded_by(), Some(replacement.id()));
        assert_eq!(superseded.valid().end(), Some(secs(150)));
        assert_eq!(count_rows(&store, "memory"), 2);

        let second_attempt = store
            .supersede_memory(
                &user_scope,
                original.id(),
                NewMemory::authored(user_scope.clone(), MemoryKind::Semantic, "third").unwrap(),
            )
            .unwrap_err();
        assert!(matches!(second_attempt, Error::InvalidMemory(_)));
        assert_eq!(count_rows(&store, "memory"), 2);
    }

    #[test]
    fn memories_and_provenance_survive_reopening_a_file_database() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memories.db");
        let s = scope("acme/alice/bot/");

        let (superseded, successor) = {
            let manual = Arc::new(ManualClock::new(secs(5_000)));
            let clock: Arc<dyn Clock> = manual.clone();
            let mut store = SqliteStore::open(&path, clock).unwrap();

            let ep1 = append_episode(
                &mut store,
                "acme/alice/bot/",
                EpisodeKind::UserMessage,
                "first",
                4_900,
            );
            let old = store
                .record_memory(
                    NewMemory::from_episodes(
                        s.clone(),
                        MemoryKind::Semantic,
                        "old fact",
                        std::slice::from_ref(&ep1),
                    )
                    .unwrap(),
                )
                .unwrap();

            manual.advance(Duration::from_secs(100));
            let ep2 = append_episode(
                &mut store,
                "acme/alice/bot/",
                EpisodeKind::UserMessage,
                "second",
                5_050,
            );
            store
                .supersede_memory(
                    &s,
                    old.id(),
                    NewMemory::from_episodes(
                        s.clone(),
                        MemoryKind::Semantic,
                        "new fact",
                        &[ep2, ep1],
                    )
                    .unwrap(),
                )
                .unwrap()
        };

        let clock: Arc<dyn Clock> = Arc::new(ManualClock::new(secs(6_000)));
        let reopened = SqliteStore::open(&path, clock).unwrap();
        assert_eq!(
            reopened.get_memory(&s, superseded.id()).unwrap(),
            Some(superseded.clone())
        );
        assert_eq!(
            reopened.get_memory(&s, successor.id()).unwrap(),
            Some(successor.clone())
        );
        assert_eq!(
            reopened
                .list_memories(&s, &MemoryFilter::default(), 10)
                .unwrap(),
            [successor, superseded]
        );
    }

    #[test]
    #[expect(clippy::too_many_lines)]
    fn corrupt_memory_rows_are_rejected_with_corrupt_data() {
        struct BadMemory<'a> {
            label: &'a str,
            id: Vec<u8>,
            kind: &'a str,
            importance: f64,
            trust: &'a str,
            status: &'a str,
            valid_from: Option<i64>,
            valid_to: Option<i64>,
            superseded_at: Option<i64>,
            superseded_by: Option<Vec<u8>>,
            access_count: i64,
        }

        let valid_id = MemoryId::generate().as_bytes().to_vec();
        let other_id = MemoryId::generate().as_bytes().to_vec();
        let base = || BadMemory {
            label: "",
            id: valid_id.clone(),
            kind: "semantic",
            importance: 5.0,
            trust: "user",
            status: "active",
            valid_from: None,
            valid_to: None,
            superseded_at: None,
            superseded_by: None,
            access_count: 0,
        };

        let bad_rows = [
            BadMemory {
                label: "short id",
                id: vec![1, 2, 3],
                ..base()
            },
            BadMemory {
                label: "unknown kind",
                kind: "fact",
                ..base()
            },
            BadMemory {
                label: "unknown trust",
                trust: "root",
                ..base()
            },
            BadMemory {
                label: "unknown status",
                status: "gone",
                ..base()
            },
            BadMemory {
                label: "out of range importance",
                importance: 11.0,
                ..base()
            },
            BadMemory {
                label: "negative access count",
                access_count: -1,
                ..base()
            },
            BadMemory {
                label: "inverted validity",
                valid_from: Some(200),
                valid_to: Some(100),
                ..base()
            },
            BadMemory {
                label: "superseded missing successor",
                status: "superseded",
                superseded_at: Some(200),
                ..base()
            },
            BadMemory {
                label: "malformed successor id",
                status: "superseded",
                superseded_at: Some(200),
                superseded_by: Some(vec![1, 2, 3]),
                ..base()
            },
            BadMemory {
                label: "active memory carrying successor",
                superseded_at: Some(200),
                superseded_by: Some(other_id),
                ..base()
            },
        ];

        let reader = scope("acme/alice//");
        for row in bad_rows {
            let (store, _) = store_at(1_000);
            store
                .conn
                .pragma_update(None, "foreign_keys", false)
                .unwrap();
            store
                .conn
                .pragma_update(None, "ignore_check_constraints", true)
                .unwrap();
            store
                .conn
                .execute(
                    "INSERT INTO memory
                         (id, tenant_id, user_id, agent_id, session_id, kind, text,
                          importance, confidence, trust, status, valid_from, valid_to,
                          recorded_at, superseded_at, superseded_by, last_accessed, access_count)
                     VALUES (?1, 'acme', 'alice', NULL, NULL, ?2, 'fact',
                             ?3, 1.0, ?4, ?5, ?6, ?7, 1000, ?8, ?9, 1000, ?10)",
                    params![
                        row.id,
                        row.kind,
                        row.importance,
                        row.trust,
                        row.status,
                        row.valid_from,
                        row.valid_to,
                        row.superseded_at,
                        row.superseded_by,
                        row.access_count,
                    ],
                )
                .unwrap();

            let err = store
                .list_memories(&reader, &MemoryFilter::default(), 10)
                .unwrap_err();
            assert!(matches!(err, Error::CorruptData(_)), "{}: {err}", row.label);
        }
    }
}
