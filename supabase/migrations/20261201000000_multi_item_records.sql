-- One bullet can now yield several records (one per item). The original row keeps its
-- record_id (sub_idx 0); siblings point back to it via parent_record_id.
ALTER TABLE records ADD COLUMN IF NOT EXISTS parent_record_id text;
ALTER TABLE records ADD COLUMN IF NOT EXISTS sub_idx int NOT NULL DEFAULT 0;
CREATE INDEX IF NOT EXISTS records_parent_record_idx ON records (parent_record_id)
  WHERE parent_record_id IS NOT NULL;

-- search_ro already has SELECT on records; new columns inherit table-level grants.
-- If you granted per-column, add: GRANT SELECT (parent_record_id, sub_idx) ON records TO search_ro;
