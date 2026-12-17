"""Exception types shared across layers."""

from __future__ import annotations


class YtmSyncError(Exception):
    """Base class for expected ytm-sync errors."""


class ConfigError(YtmSyncError):
    """Invalid or incomplete configuration (fatal for the command)."""


class StateError(YtmSyncError):
    """The state store is corrupt, inconsistent or unavailable."""


class LockError(YtmSyncError):
    """A per-root job lock could not be acquired."""


class ReadOnlyViolation(PermissionError):
    """A filesystem mutation was attempted while read-only mode is active.

    This is a programming/invariant error: services are expected to plan
    read-only runs instead of attempting writes.  The audit hook installed by
    the CLI turns any accidental mutation attempt into this exception.
    """


class LegacyArchiveError(YtmSyncError):
    """A legacy ``downloaded.txt`` could not be read safely."""


class EssentiaTaggingError(YtmSyncError):
    """Content tagging of a newly encoded track failed.

    Raised before the track is published.  The sync treats it as a retryable
    per-track failure so an untagged file is never committed as READY and the
    track is tried again on a later pass.
    """
