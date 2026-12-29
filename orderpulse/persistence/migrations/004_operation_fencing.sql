-- Every execution attempt owns a distinct token, independent of request/trace IDs.
-- Existing in-flight requests must reacquire their lease after this migration.
ALTER TABLE idempotent_operations ADD COLUMN lease_token TEXT;
