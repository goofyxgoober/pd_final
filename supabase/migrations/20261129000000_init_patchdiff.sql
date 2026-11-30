-- Supabase / Postgres Migration for PatchDiff v2
-- Extensions
create extension if not exists vector;

-- Games table
create table if not exists games (
  appid text primary key,
  name text not null default '',
  slug text not null default '',
  status text not null default 'pending', -- pending | ingesting | ready | failed
  last_job_id text,
  last_synced_at timestamptz
);

-- Records table
create table if not exists records (
  record_id text primary key,
  appid text not null,
  game text not null default '',
  gid text not null default '',
  url text not null default '',
  date date,
  post_title text not null default '',
  version text not null default '',
  section text not null default '',
  parent text not null default '',
  text text not null default '',
  full_text text not null default '',
  seg_idx integer,
  seg_pos real,
  depth integer,
  seg_label text, -- change | non_change | null
  seg_score real,
  seg_source text, -- student | heuristic | llm_fallback
  item text,
  item_canon text,
  stat text,
  change_type text, -- buff | nerf | bug_fix | new_content | other
  old_value text,
  new_value text,
  validated boolean default false,
  flags text default '',
  extracted boolean default false
);

create index if not exists idx_records_appid on records (appid);
create index if not exists idx_records_gid on records (gid);
create index if not exists idx_records_state on records (extracted, seg_label);
create index if not exists records_game_type on records (appid, change_type) where extracted;

-- Embeddings table (fixed 384 dims for bge-small-en-v1.5)
create table if not exists embeddings (
  record_id text references records(record_id) on delete cascade,
  model text not null,
  vec vector(384) not null,
  primary key (record_id, model)
);

create index if not exists embeddings_hnsw on embeddings
  using hnsw (vec vector_cosine_ops)
  with (m = 16, ef_construction = 64);

-- Jobs table
create table if not exists jobs (
  job_id text primary key,
  appid text not null,
  game text not null default '',
  status text not null, -- queued | running | done | failed
  stage text not null default '',
  done integer not null default 0,
  total integer not null default 0,
  stages_json jsonb not null default '{}'::jsonb,
  error text not null default '',
  params_json jsonb not null default '{}'::jsonb,
  client_ip text not null default '',
  created_at timestamptz default now(),
  started_at timestamptz,
  finished_at timestamptz,
  heartbeat_at timestamptz default now()
);

create index if not exists idx_jobs_status on jobs (status, created_at);
create index if not exists idx_jobs_appid on jobs (appid);
create index if not exists idx_jobs_client_ip on jobs (client_ip, created_at);

-- Meta key-value table
create table if not exists meta (
  key text primary key,
  value text
);

-- Row Level Security (RLS)
alter table games enable row level security;
alter table records enable row level security;
alter table embeddings enable row level security;
alter table jobs enable row level security;
alter table meta enable row level security;

-- Public read policies for client access
do $$
begin
  if not exists (select 1 from pg_policies where tablename = 'records' and policyname = 'allow_public_read_records') then
    create policy allow_public_read_records on records for select using (true);
  end if;
  if not exists (select 1 from pg_policies where tablename = 'games' and policyname = 'allow_public_read_games') then
    create policy allow_public_read_games on games for select using (true);
  end if;
  if not exists (select 1 from pg_policies where tablename = 'embeddings' and policyname = 'allow_public_read_embeddings') then
    create policy allow_public_read_embeddings on embeddings for select using (true);
  end if;
end $$;
