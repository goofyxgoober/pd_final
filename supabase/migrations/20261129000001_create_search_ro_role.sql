-- Migration: Create read-only role for Lambda search service
-- The password is a placeholder and MUST be altered out-of-band in production.

do $$
begin
  if not exists (select 1 from pg_roles where rolname = 'search_ro') then
    create role search_ro with login password 'PLACEHOLDER_SET_OUT_OF_BAND';
  end if;
end $$;

-- Schema USAGE
grant usage on schema public to search_ro;

-- SELECT-only permissions on search tables
grant select on table games, records, embeddings, meta to search_ro;
