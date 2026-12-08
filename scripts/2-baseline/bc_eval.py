"""
BIRD-CRITIC-SQLite one-shot eval harness.

What it does
  1. Downloads the 15 SQLite DBs that ship with birdsql/bird-critic-1.0-sqlite (~2 GB).
  2. For each task: runs preprocess_sql + issue_sql in a rolled-back transaction to get the
     real error / wrong output, pulls the relevant schema (+ sample rows), builds the prompt.
  3. Generates fixes in batches and caches them to JSONL (safe to resume).
  4. Scores:
       - always: proxy metrics (parses, executes, no-op, fixed-a-crash) per category
       - with GT (sol_sql from the BIRD email): approximate success rate
           * result-set match vs sol_sql (Soft-EX style, order-insensitive unless gold has a
             top-level ORDER BY, column names ignored)
           * for state-changing tasks: final contents of every table sol_sql touches must match
         This approximates the official test cases. Report the official scorer's number for
         anything you publish.

Every statement runs inside BEGIN ... ROLLBACK on a scratch copy of the DB, so nothing persists
and the downloaded originals are never touched. Transaction-control statements in model output
(BEGIN/COMMIT/END) are stripped; ROLLBACK/SAVEPOINT/VACUUM/ATTACH are treated as failures.
"""
import os, re, json, time, shutil, sqlite3
from collections import Counter, defaultdict
from contextlib import contextmanager

DATA_DIR = "./bird-critic-sqlite"
WORK_DIR = "./bc_work"
TIMEOUT_S = 15            # per execution block; kills runaway recursive CTEs etc.
MAX_SCHEMA_CHARS = 6000
SAMPLE_ROWS = 3


# ----------------------------------------------------------------------------- data
def download_dbs(local_dir=DATA_DIR):
    from huggingface_hub import snapshot_download
    snapshot_download("birdsql/bird-critic-1.0-sqlite", repo_type="dataset",
                      allow_patterns=["database/*"], local_dir=local_dir)


def load_gt(path):
    """GT file from the BIRD email. Accepts .jsonl or .json (list). Keyed by instance_id.
    Check the field names once it arrives; expected: instance_id, sol_sql, test_cases."""
    with open(path) as f:
        txt = f.read().strip()
    recs = json.loads(txt) if txt.startswith("[") else [json.loads(l) for l in txt.splitlines() if l.strip()]
    return {r["instance_id"]: r for r in recs}


def as_list(v):
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple)) else [str(v)]


# ----------------------------------------------------------------------------- sandbox
_conns = {}

def _db_file(db_id):
    src = os.path.join(DATA_DIR, "database", db_id, f"{db_id}_template.sqlite")
    dst = os.path.join(WORK_DIR, f"{db_id}.sqlite")
    if not os.path.exists(dst):
        os.makedirs(WORK_DIR, exist_ok=True)
        shutil.copy(src, dst)
    return dst

def get_conn(db_id):
    if db_id not in _conns:
        _conns[db_id] = sqlite3.connect(_db_file(db_id), isolation_level=None, check_same_thread=False)
    return _conns[db_id]

@contextmanager
def sandbox(db_id, timeout=TIMEOUT_S):
    conn = get_conn(db_id)
    deadline = time.time() + timeout
    conn.set_progress_handler(lambda: int(time.time() > deadline), 20000)
    conn.execute("BEGIN")
    try:
        yield conn
    finally:
        conn.set_progress_handler(None, 0)
        if conn.in_transaction:          # interrupts on writes auto-rollback; nothing can commit
            conn.execute("ROLLBACK")

_TXN_NOOP = re.compile(r"^\s*(begin|commit|end)(\s+(deferred|immediate|exclusive))?(\s+transaction)?\s*;?\s*$", re.I)
_TXN_BAD = re.compile(r"^\s*(rollback|savepoint|release|vacuum|attach|detach)\b", re.I)

def clean_stmts(stmts):
    out = []
    for s in as_list(stmts):
        if _TXN_NOOP.match(s):
            continue
        if _TXN_BAD.match(s):
            raise ValueError(f"disallowed statement: {s[:40]}")
        if re.sub(r"--[^\n]*|/\*.*?\*/", "", s, flags=re.S).strip():   # skip comment-only
            out.append(s)
    return out

def _norm_val(v):
    return round(v, 6) if isinstance(v, float) else v

def _norm_row(r):
    return tuple(_norm_val(v) for v in r)

def snapshot(conn, table):
    try:
        cols = tuple(r[1] for r in conn.execute(f'PRAGMA table_info("{table}")'))
        if not cols:
            return None
        rows = conn.execute(f'SELECT * FROM "{table}"').fetchall()
        return (cols, Counter(map(_norm_row, rows)))
    except sqlite3.Error:
        return None

PREPROCESS_SKIPPED = {}   # statement -> SQLite error, for setup statements SQLite can't run

def run_preprocess(conn, pre):
    for s in as_list(pre):
        for part in split_sql(s):
            try:
                conn.execute(part)
            except sqlite3.Error as e:
                PREPROCESS_SKIPPED.setdefault(part.strip()[:200], str(e))


def execute(db_id, pre, stmts, tables=(), timeout=TIMEOUT_S):
    """Run preprocess_sql then stmts in one rolled-back transaction.
    Returns dict(ok, error, rows=result of last row-returning stmt, state={table: snapshot})."""
    out = {"ok": False, "error": None, "rows": None, "state": None}
    try:
        stmts = clean_stmts(stmts)
    except ValueError as e:
        out["error"] = str(e)
        return out
    if not stmts:
        out["error"] = "empty prediction"
        return out
    try:
        with sandbox(db_id, timeout) as conn:
            run_preprocess(conn, pre)
            rows = None
            for s in stmts:
                cur = conn.execute(s)
                if cur.description is not None:
                    rows = cur.fetchall()
            out["rows"] = rows
            if tables:
                out["state"] = {t: snapshot(conn, t) for t in tables}
            out["ok"] = True
    except Exception as e:
        msg = str(e)
        out["error"] = "timeout" if "interrupted" in msg else f"{type(e).__name__}: {msg}"
    return out


# ----------------------------------------------------------------------------- SQL parsing
def split_sql(body):
    """Split on semicolons that end a complete statement (handles strings, triggers)."""
    stmts, buf = [], ""
    for ch in body:
        buf += ch
        if ch == ";" and sqlite3.complete_statement(buf):
            s = buf.strip().rstrip(";").strip()
            if s:
                stmts.append(s)
            buf = ""
    if buf.strip():
        stmts.append(buf.strip())
    return stmts

def extract_sql(text):
    """Last ```sql block (tolerates a missing closing fence); falls back to the whole text."""
    blocks = re.findall(r"```(?:sql|sqlite)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S | re.I)
    body = blocks[-1] if blocks else text
    return split_sql(body)

def norm_sql(stmts):
    return ";".join(re.sub(r"\s+", " ", s).strip().rstrip(";").lower() for s in as_list(stmts))

_WRITE_TABLE = re.compile(
    r"(?:insert\s+(?:or\s+\w+\s+)?into|replace\s+into|update(?:\s+or\s+\w+)?|delete\s+from|"
    r"alter\s+table|create\s+(?:temp(?:orary)?\s+)?table(?:\s+if\s+not\s+exists)?|"
    r"drop\s+table(?:\s+if\s+exists)?)\s+[\"`\[]?(\w+)", re.I)

def touched_tables(stmts):
    return sorted({m.group(1) for s in as_list(stmts) for m in _WRITE_TABLE.finditer(s)})

def has_top_level_order_by(sql):
    s = re.sub(r"'(?:[^']|'')*'", "''", sql)
    prev = None
    while prev != s:
        prev, s = s, re.sub(r"\([^()]*\)", "", s)
    return re.search(r"\border\s+by\b", s, re.I) is not None

def same_rows(a, b, ordered):
    if a is None or b is None:
        return a is None and b is None
    a, b = [_norm_row(r) for r in a], [_norm_row(r) for r in b]
    return a == b if ordered else Counter(a) == Counter(b)


# ----------------------------------------------------------------------------- prompt context
def _fmt_rows(rows, k=5, width=60):
    return "\n".join(str(tuple(str(v)[:width] for v in r)) for r in rows[:k])

def buggy_feedback(ex):
    r = execute(ex["db_id"], ex.get("preprocess_sql"), ex["issue_sql"])
    if not r["ok"]:
        return r, f"Error: {r['error']}"
    if r["rows"] is None:
        return r, "Ran without error (no result set returned)."
    return r, f"Ran without error. {len(r['rows'])} rows returned. First rows:\n{_fmt_rows(r['rows'])}"

def schema_context(ex):
    text = " ".join(as_list(ex["issue_sql"]) + as_list(ex.get("preprocess_sql")) + [ex.get("query", "")]).lower()
    with sandbox(ex["db_id"]) as conn:
        run_preprocess(conn, ex.get("preprocess_sql"))
        tabs = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
            "UNION ALL SELECT name, sql FROM sqlite_temp_master WHERE type='table'").fetchall()
        hit = [t for t in tabs if re.search(r"\b" + re.escape(t[0].lower()) + r"\b", text)] or tabs
        parts = []
        for name, ddl in hit:
            rows = conn.execute(f'SELECT * FROM "{name}" LIMIT {SAMPLE_ROWS}').fetchall()
            parts.append(ddl.strip() + (f"\n-- sample rows:\n{_fmt_rows(rows, SAMPLE_ROWS, 40)}" if rows else ""))
    s = "\n\n".join(parts)
    return s[:MAX_SCHEMA_CHARS] + ("\n-- (schema truncated)" if len(s) > MAX_SCHEMA_CHARS else "")


# ----------------------------------------------------------------------------- generation
def make_prompt(ex, build_prompt, informed=True):
    buggy = "\n".join(s.rstrip(";") + ";" for s in as_list(ex["issue_sql"]))
    if informed:
        schema, (_, fb) = schema_context(ex), buggy_feedback(ex)
    else:
        schema, fb = "(not provided)", "(not run)"
    return build_prompt(schema, ex["query"], buggy, fb)

def generate_all(examples, build_prompt, generate, out_path, batch=16, informed=True, limit=None):
    """build_prompt(schema, issue, buggy_sql, error) -> str ; generate(list[str]) -> list[list[str]]"""
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["instance_id"] for l in open(out_path) if l.strip()}
    todo = [ex for ex in examples if ex["instance_id"] not in done][:limit]
    print(f"{len(done)} cached, {len(todo)} to generate")
    t0 = time.time()
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        prompts = [make_prompt(ex, build_prompt, informed) for ex in chunk]
        outs = generate(prompts)
        with open(out_path, "a") as f:
            for ex, o in zip(chunk, outs):
                raw = o[0] if isinstance(o, (list, tuple)) else o
                f.write(json.dumps({"instance_id": ex["instance_id"], "db_id": ex["db_id"],
                                    "category": ex["category"], "raw": raw,
                                    "pred_sqls": extract_sql(raw)}) + "\n")
        n = i + len(chunk)
        print(f"  {n}/{len(todo)}  ({(time.time() - t0) / n:.1f}s/example)")


# ----------------------------------------------------------------------------- scoring
def score_one(ex, pred_stmts, gt=None):
    pre = ex.get("preprocess_sql")
    rec = {"instance_id": ex["instance_id"], "category": ex["category"]}
    rec["parsed"] = bool(pred_stmts)
    rec["noop"] = norm_sql(pred_stmts) == norm_sql(ex["issue_sql"])
    b = execute(ex["db_id"], pre, ex["issue_sql"])
    p = execute(ex["db_id"], pre, pred_stmts)
    rec["buggy_errors"], rec["pred_runs"], rec["pred_error"] = not b["ok"], p["ok"], p["error"]
    rec["fixed_crash"] = (not b["ok"]) and p["ok"]
    if gt is not None:
        sol = as_list(gt["sol_sql"])
        tables = touched_tables(sol)
        g = execute(ex["db_id"], pre, sol, tables)
        if not g["ok"]:
            rec["correct"], rec["gold_error"] = None, g["error"]       # excluded from accuracy
            return rec
        p = execute(ex["db_id"], pre, pred_stmts, tables)
        ok = p["ok"]
        if ok and g["rows"] is not None:
            ok = same_rows(p["rows"], g["rows"], has_top_level_order_by(clean_stmts(sol)[-1]))
        if ok and tables:
            ok = p["state"] == g["state"]
        rec["correct"] = int(ok)
    return rec

def evaluate(examples, preds, gt=None):
    """preds: {instance_id: list[str]} ; gt: {instance_id: {...sol_sql...}} or None"""
    import pandas as pd
    recs = []
    for ex in examples:
        iid = ex["instance_id"]
        if iid not in preds:
            continue
        recs.append(score_one(ex, preds[iid], gt.get(iid) if gt else None))
    df = pd.DataFrame(recs)
    cols = ["parsed", "pred_runs", "noop", "buggy_errors", "fixed_crash"] + (["correct"] if gt else [])
    summ = df.groupby("category")[cols].mean().mul(100).round(1)
    summ.loc["ALL"] = df[cols].mean().mul(100).round(1)
    summ.insert(0, "n", list(df.groupby("category").size()) + [len(df)])
    if gt is not None and df["correct"].isna().any():
        print(f"warning: gold failed to execute on {df['correct'].isna().sum()} tasks (excluded); see df.gold_error")
    return df, summ

def load_preds(path):
    return {r["instance_id"]: r["pred_sqls"] for r in map(json.loads, open(path)) if r}


def grpo_signal(examples, build_prompt, generate, gt, k=4, temperature=0.8, batch=4):
    """Sample k fixes per task and grade each against GT. A task is useful for GRPO only if
    some samples pass and some fail. generate must accept (prompts, n=, temperature=)."""
    import pandas as pd
    recs, t0 = [], time.time()
    for i in range(0, len(examples), batch):
        chunk = examples[i:i + batch]
        outs = generate([make_prompt(ex, build_prompt) for ex in chunk], n=k, temperature=temperature)
        for ex, samples in zip(chunk, outs):
            res = [score_one(ex, extract_sql(s), gt[ex["instance_id"]]).get("correct") for s in samples]
            n_ok = sum(r == 1 for r in res)
            recs.append({"instance_id": ex["instance_id"], "category": ex["category"], "n_correct": n_ok,
                         "signal": "mixed" if 0 < n_ok < k else ("always" if n_ok == k else "never")})
        print(f"  {i + len(chunk)}/{len(examples)}  ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(recs)
    summ = pd.crosstab(df["category"], df["signal"], normalize="index").mul(100).round(1)
    summ.loc["ALL"] = df["signal"].value_counts(normalize=True).mul(100).round(1)
    return df, summ.fillna(0)
