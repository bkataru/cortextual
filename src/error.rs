//! Error type for the whole crate.

use thiserror::Error;

/// Everything that can go wrong in contextual
///
/// This enum is `#[non_exhaustive]`: new variants will be added as needed
/// as the crate grows, and downstream, consuming `match` expressions must include a wildcard arm.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// A string could not be parsed as an identifier of the given kind.
    #[error("invalid {kind} id {input:?}: {reason}")]
    InvalidId {
        /// Which kind of id was being parsed, such as `"memory"` or `"episode"`.
        kind: &'static str,
        /// The offending input.
        input: String,
        /// Why parsing failed.
        reason: String,
    },

    /// A scope field failed validation.
    #[error("invalid scope: {0}")]
    InvalidScope(String),

    /// A timestamp is out of range, or arithmetic on it overflowed.
    #[error("invalid timestamp: {0}")]
    InvalidTimestamp(String),

    /// An interval's start is after its end.
    #[error("invalid interval: {0}")]
    InvalidInterval(String),

    /// An embedding failed validation: wrong shape, non-finite values, or a
    /// vector that cannot be normalized.
    #[error("invalid embedding: {0}")]
    InvalidEmbedding(String),

    /// An episode failed validation: empty or oversized content, or an
    /// unknown kind.
    #[error("invalid episode: {0}")]
    InvalidEpisode(String),

    /// A memory, or something about one such as its trust level or status,
    /// failed validation.
    #[error("invalid memory: {0}")]
    InvalidMemory(String),

    /// A requested record does not exist in the store, or is outside the
    /// caller's scope.
    #[error("{kind} {id} not found")]
    NotFound {
        /// Which kind of record was requested, such as `"memory"`.
        kind: &'static str,
        /// The identifier that was requested.
        id: String,
    },

    /// An embedder adapter failed, for example on a network error or a
    /// missing model file. The underlying error is available through
    /// [`std::error::Error::source`].
    #[error("embedder failed")]
    Embedder(#[source] Box<dyn std::error::Error + Send + Sync>),

    /// The storage layer failed: a database could not be opened, or a query
    /// or write was rejected. The underlying error is available through
    /// [`std::error::Error::source`].
    #[error("storage failed")]
    Storage(#[source] Box<dyn std::error::Error + Send + Sync>),

    /// The database file cannot be used by this build: it is not a cortextual
    /// database, or it was written by a newer version.
    #[error("incompatible database: {0}")]
    IncompatibleDatabase(String),

    /// Stored data failed an invariant check when read back, such as a
    /// mismatched content hash, an invalid id, or an out-of-range score.
    #[error("corrupt data in store: {0}")]
    CorruptData(String),
}

impl Error {
    /// Wraps a failure from an embedder adapter.
    ///
    /// Accepts anything convertible into a boxed error: a `&str`, a `String`,
    /// or any error type that is `Send + Sync + 'static`.
    pub fn embedder(source: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> Self {
        Self::Embedder(source.into())
    }

    /// Wraps a failure from the storage layer.
    ///
    /// Accepts anything convertible into a boxed error, so callers write
    /// `.map_err(Error::storage)` without this crate exposing the database
    /// library's own error type.
    pub fn storage(source: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> Self {
        Self::Storage(source.into())
    }
}

/// Crate-wide result type.
///
/// The second parameter defaults to [`Error`](enum@Error). so `Result<T>` means
/// `Result<T, cortextual::Error>`; and `Result<T, OtherError>` still works.
pub type Result<T, E = Error> = std::result::Result<T, E>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_is_send_sync_static() {
        fn check<T: Send + Sync + 'static>(_: &T) {}
        let err = Error::InvalidScope(String::new());
        check(&err);
    }

    #[test]
    fn invalid_id_message_names_kind_and_input() {
        let err = Error::InvalidId {
            kind: "memory",
            input: "not-a-uuid".to_owned(),
            reason: "expected 36 characters".to_owned(),
        };
        assert_eq!(
            err.to_string(),
            r#"invalid memory id "not-a-uuid": expected 36 characters"#
        );
    }

    #[test]
    fn not_found_names_kind_and_id() {
        let err = Error::NotFound {
            kind: "memory",
            id: "018f0000-0000-7000-8000-000000000000".to_owned(),
        };
        assert_eq!(
            err.to_string(),
            "memory 018f0000-0000-7000-8000-000000000000 not found"
        );
    }

    #[test]
    fn tuple_variants_render_their_payload() {
        assert_eq!(
            Error::InvalidScope("tenant must not be empty".to_owned()).to_string(),
            "invalid scope: tenant must not be empty"
        );
        assert_eq!(
            Error::InvalidTimestamp("overflow".to_owned()).to_string(),
            "invalid timestamp: overflow"
        );
        assert_eq!(
            Error::InvalidInterval("start after end".to_owned()).to_string(),
            "invalid interval: start after end"
        );
        assert_eq!(
            Error::InvalidEmbedding("zero vector".to_owned()).to_string(),
            "invalid embedding: zero vector"
        );
        assert_eq!(
            Error::InvalidEpisode("content must not be empty".to_owned()).to_string(),
            "invalid episode: content must not be empty"
        );
        assert_eq!(
            Error::InvalidMemory("unknown trust level \"root\"".to_owned()).to_string(),
            "invalid memory: unknown trust level \"root\""
        );
        assert_eq!(
            Error::IncompatibleDatabase("schema is newer".to_owned()).to_string(),
            "incompatible database: schema is newer"
        );
        assert_eq!(
            Error::CorruptData("episode hash mismatch".to_owned()).to_string(),
            "corrupt data in store: episode hash mismatch"
        );
    }

    #[test]
    fn embedder_error_keeps_its_source() {
        use std::error::Error as _;

        let err = Error::embedder("model file missing");
        assert_eq!(err.to_string(), "embedder failed");
        assert_eq!(err.source().unwrap().to_string(), "model file missing");
    }

    #[test]
    fn storage_error_keeps_its_source() {
        use std::error::Error as _;

        let err = Error::storage("disk is full");
        assert_eq!(err.to_string(), "storage failed");
        assert_eq!(err.source().unwrap().to_string(), "disk is full");
    }

    #[test]
    fn result_alias_defaults_to_crate_error() {
        fn assert_defaults_to_crate_error<T>(_: &Result<T, Error>) {}

        let ok: Result<u8> = Ok(1);
        let custom: Result<u8, &str> = Err("other error type");

        // basic checks
        assert!(ok.is_ok());
        assert!(custom.is_err());

        assert_defaults_to_crate_error(&ok);
    }
}
