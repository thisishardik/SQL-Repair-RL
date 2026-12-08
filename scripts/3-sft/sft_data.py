"""
SFT distillation-data builder for RL-SQL Repair.

Teacher: BIRD-Talon-14B (vLLM). Data: SIX-GYM-SQLite. Verifier: the OFFICIAL BIRD-CRITIC
test-case functions (test_utils / db_utils from the bird-rl repo), run inside a transaction
that is always rolled back, so databases never change and no per-task DB copy is needed.

Two teacher passes:
  1. unhinted : Talon solves the task in its native single-turn format (<thought> + <solution>),
                K samples; every sample is verified with the task's test cases.
  2. hinted   : for tasks no unhinted sample solved, Talon sees the gold SQL and writes a short
                debugging thought (BIRD-RL Stage-1 prompt, shortened). The thought is kept only if
                Talon, given the thought but NOT the gold SQL, regenerates SQL that passes the tests.
"""
import os, re, sys, json, time, shutil, sqlite3, threading, importlib
from datetime import date
from concurrent.futures import ThreadPoolExecutor

# ------------------------------------------------------------------ paths (set by the notebook)
DATA_DIR = "/content/six-gym-sqlite"          # HF snapshot: train.jsonl + database/<db>/<db>_template.sqlite
WORK_DIR = "/content/sft_work"                # per-worker DB copies (originals never touched)
BIRD_RL_DIR = "/content/bird-rl"              # git clone of bird-bench/bird-rl
CANDIDATE_TIMEOUT_S = 60                      # whole verification of one candidate
SCHEMA_MAX_CHARS = 12000
CELL_MAX_CHARS = 80
N_WORKERS = 8

# ------------------------------------------------------------------ official helpers, patched
_tl = threading.local()
_off = {}

def load_official_helpers():
    """Import test_utils/db_utils from the bird-rl repo and patch query execution so that
    nothing is committed (everything runs inside our rolled-back transaction)."""
    src = os.path.join(BIRD_RL_DIR, "evaluation", "critic", "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    db_utils = importlib.import_module("db_utils")
    test_utils = importlib.import_module("test_utils")

    def perform_query_on_sqlite_databases(query, db_path, conn=None, query_timeout=30):
        # same behaviour as the official function, minus commit/rollback/PRAGMAs
        MAX_ROWS = 10000
        if conn is None:                      # a test opening its own connection must see our state
            conn = getattr(_tl, "conn", None)
            if conn is None:
                raise RuntimeError("no active sandbox connection")
        lower_q = query.strip().lower()
        cur = conn.cursor()
        try:
            cur.execute(query)
            if lower_q.startswith(("select", "with")):
                result = cur.fetchall()
                if result and len(result) > MAX_ROWS:
                    result = result[:MAX_ROWS]
            else:
                try:
                    result = cur.fetchall()
                except Exception:
                    result = None
            return (result, conn)
        finally:
            cur.close()

    def execute_queries(queries, db_path, conn, logger=None, section_title="", return_error=False):
        query_result, execution_error, timeout_error, error_message = None, False, False, ""
        if isinstance(queries, str):
            queries = [queries]
        for i, q in enumerate(queries):
            try:
                query_result, conn = perform_query_on_sqlite_databases(q, db_path, conn=conn)
            except sqlite3.OperationalError as e:
                s = str(e).lower()
                if "interrupted" in s or "locked" in s or "timeout" in s:
                    timeout_error = True
                else:
                    execution_error = True
                error_message += f"query {i+1}: {e}\n"
                break
            except Exception as e:
                execution_error = True
                error_message += f"query {i+1}: {e}\n"
                break
        if return_error:
            return query_result, execution_error, timeout_error, error_message
        return query_result, execution_error, timeout_error

    # ex_base inside test_utils looks these names up in its own module namespace
    db_utils.perform_query_on_sqlite_databases = perform_query_on_sqlite_databases
    db_utils.execute_queries = execute_queries
    test_utils.perform_query_on_sqlite_databases = perform_query_on_sqlite_databases
    test_utils.execute_queries = execute_queries
    _off.update(dict(
        perform_query_on_sqlite_databases=perform_query_on_sqlite_databases,
        execute_queries=execute_queries, ex_base=test_utils.ex_base,
        check_sql_function_usage=test_utils.check_sql_function_usage,
        remove_distinct=test_utils.remove_distinct, remove_comments=test_utils.remove_comments,
        remove_round=test_utils.remove_round, preprocess_results=test_utils.preprocess_results,
        TEST_CASE_DEFAULT=test_utils.TEST_CASE_DEFAULT,
    ))
    return _off

# ------------------------------------------------------------------ sandbox (per worker thread)
def _db_template(db_id):
    return os.path.join(DATA_DIR, "database", db_id, f"{db_id}_template.sqlite")

def _worker_conn(db_id):
    """One connection per (thread, db) on a private copy of the template."""
    if not hasattr(_tl, "conns"):
        _tl.conns, _tl.wid = {}, threading.get_ident()
    if db_id not in _tl.conns:
        d = os.path.join(WORK_DIR, f"w{_tl.wid}")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{db_id}.sqlite")
        if not os.path.exists(path):
            shutil.copy(_db_template(db_id), path)
        c = sqlite3.connect(path, isolation_level=None)
        _tl.conns[db_id] = (c, path)
    return _tl.conns[db_id]

_TXN_NOOP = re.compile(r"^\s*(begin|commit|end)(\s+(deferred|immediate|exclusive))?(\s+transaction)?\s*;?\s*$", re.I)
_TXN_BAD = re.compile(r"^\s*(rollback|savepoint|release|vacuum|attach|detach)\b", re.I)

def as_list(v):
    if v is None:
        return []
    if hasattr(v, "tolist"):
        v = v.tolist()
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]

def split_sql(body):
    """Split on semicolons that end a complete statement (respects strings, triggers)."""
    out, buf = [], ""
    for ch in body:
        buf += ch
        if ch == ";" and sqlite3.complete_statement(buf):
            s = buf.strip().rstrip(";").strip()
            if s:
                out.append(s)
            buf = ""
    if buf.strip():
        out.append(buf.strip())
    return out

def clean_stmts(stmts):
    out = []
    for s in stmts:
        if _TXN_NOOP.match(s):
            continue
        if _TXN_BAD.match(s):
            raise ValueError(f"disallowed statement: {s[:40]}")
        if re.sub(r"--[^\n]*|/\*.*?\*/", "", s, flags=re.S).strip():
            out.append(s)
    return out

def verify(task, pred_sqls):
    """Official-style check of one candidate. Returns dict(passed, stage, error, seconds)."""
    t0 = time.time()
    res = {"passed": False, "stage": "", "error": "", "seconds": 0.0}
    try:
        pred_sqls = clean_stmts(as_list(pred_sqls))
    except ValueError as e:
        res.update(stage="disallowed", error=str(e)); return res
    if not pred_sqls:
        res.update(stage="empty"); return res
    sol_sqls = as_list(task["sol_sql"])
    tests = as_list(task.get("test_cases")) or [_off["TEST_CASE_DEFAULT"]]
    kwargs = {"conditions": task.get("conditions") or {}}
    conn, path = _worker_conn(task["db_id"])
    deadline = time.time() + CANDIDATE_TIMEOUT_S
    conn.set_progress_handler(lambda: int(time.time() > deadline), 20000)
    _tl.conn = conn
    conn.execute("BEGIN")
    try:
        for s in as_list(task.get("preprocess_sql")):           # official: errors here are ignored
            for part in split_sql(s):
                try:
                    conn.execute(part)
                except sqlite3.Error:
                    pass
        pred_res, err, to, msg = _off["execute_queries"](pred_sqls, path, conn, return_error=True)
        if err or to:
            res.update(stage="timeout" if to else "exec_error", error=msg.strip()[:300]); return res
        for code in tests:
            g = {k: _off[k] for k in ("perform_query_on_sqlite_databases", "execute_queries", "ex_base",
                                      "check_sql_function_usage", "remove_distinct", "remove_comments",
                                      "remove_round", "preprocess_results")}
            g.update(pred_query_result=pred_res, date=date)
            l = {"conn": conn, "pred_sqls": pred_sqls, "sol_sqls": sol_sqls, "db_path": path, "kwargs": kwargs}
            src = ("import datetime\nfrom datetime import date\n" + code +
                   "\n__r__ = test_case(pred_sqls, sol_sqls, db_path, conn, **kwargs)")
            try:
                exec(src, g, l)
            except AssertionError as e:
                res.update(stage="test_failed", error=str(e)[:300]); return res
            except Exception as e:
                s = str(e).lower()
                res.update(stage="timeout" if "interrupted" in s else "test_error", error=str(e)[:300]); return res
        res.update(passed=True, stage="passed")
        return res
    finally:
        conn.set_progress_handler(None, 0)
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        _tl.conn = None
        res["seconds"] = round(time.time() - t0, 2)

_pool = None
def verify_many(pairs):
    """pairs: list of (task, pred_sqls) -> list of result dicts, in order."""
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=N_WORKERS)
    return list(_pool.map(lambda p: verify(*p), pairs))

# ------------------------------------------------------------------ schema text (BIRD-RL format)
def schema_text(task):
    """CREATE statements + first 3 rows per table, after running preprocess_sql (as BIRD-RL's
    'after_preprocess_schema'). Includes temp tables created by preprocess. Long cells clipped."""
    conn, _ = _worker_conn(task["db_id"])
    _tl.conn = conn
    conn.execute("BEGIN")
    parts = []
    try:
        for s in as_list(task.get("preprocess_sql")):
            for p in split_sql(s):
                try:
                    conn.execute(p)
                except sqlite3.Error:
                    pass
        tabs = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL "
                            "AND name NOT LIKE 'sqlite_%' UNION ALL "
                            "SELECT name, sql FROM sqlite_temp_master WHERE type='table' ORDER BY 1").fetchall()
        for name, ddl in tabs:
            parts.append(ddl.strip() + ";")
            cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{name}")')]
            try:
                rows = conn.execute(f'SELECT * FROM "{name}" LIMIT 3').fetchall()
            except sqlite3.Error:
                rows = []
            if rows:
                parts.append(f"First {len(rows)} rows:")
                parts.append("  " + "\t".join(cols))
                for r in rows:
                    parts.append("  " + "\t".join("NULL" if v is None else str(v)[:CELL_MAX_CHARS] for v in r))
            parts.append("")
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        _tl.conn = None
    s = "\n".join(parts)
    return s if len(s) <= SCHEMA_MAX_CHARS else s[:SCHEMA_MAX_CHARS] + "\n... (schema truncated)"

# ------------------------------------------------------------------ prompts
def load_prompts():
    sys.path.insert(0, BIRD_RL_DIR)
    cr = importlib.import_module("bird_rl.prompts.critic_reasoning")
    tg = importlib.import_module("bird_rl.prompts.critic_thought_generation")
    return cr, tg

def unhinted_messages(task, schema, cr):
    user = cr.USER_PROMPT.format(query=task["query"].strip(), schema=schema.strip() or "(No schema provided)",
                                 issue_sql="\n".join(as_list(task["issue_sql"])).strip())
    return [{"role": "system", "content": cr.SYSTEM_PROMPT}, {"role": "user", "content": user}]

def hinted_messages(task, schema, tg, words="80-150"):
    user = tg.USER_PROMPT.format(query=task["query"].strip(), schema=schema.strip(),
                                 issue_sql="\n".join(as_list(task["issue_sql"])).strip(),
                                 solution_sql=";\n".join(as_list(task["sol_sql"])).strip())
    user = user.replace("Keep your reasoning between 300-500 words", f"Keep your reasoning between {words} words")
    return [{"role": "system", "content": tg.SYSTEM_PROMPT}, {"role": "user", "content": user}]

def regen_messages(task, schema, thought, cr):
    msgs = unhinted_messages(task, schema, cr)
    msgs[1]["content"] += ("\n\n## Debugging Notes\n" + thought.strip() +
                           "\n\nUse these notes. Reply with the <thought> and <solution> format.")
    return msgs

# ------------------------------------------------------------------ parsing / filters
def parse_response(text):
    """Official parse: <thought>...</thought>, <solution>...</solution> (code fences stripped)."""
    t = re.search(r"<thought>(.*?)</thought>", text or "", re.S | re.I)
    s = re.search(r"<solution>(.*?)</solution>", text or "", re.S | re.I)
    thought = t.group(1).strip() if t else None
    sol = s.group(1).strip() if s else None
    if sol:
        sol = re.sub(r"^```(?:sql)?\s*\n", "", sol, flags=re.M)
        sol = re.sub(r"\n```\s*$", "", sol, flags=re.M).strip()
    return thought, (split_sql(sol) if sol else [])

_LEAK = re.compile(r"\b(correct (solution|answer|query)|reference (solution|sql|query)|gold|ground[- ]truth|"
                   r"provided solution|given solution|the solution (shows|uses|provided))\b", re.I)

def leaks(thought):
    return bool(_LEAK.search(thought or ""))

def norm_sql(stmts):
    return ";".join(re.sub(r"\s+", " ", s).strip().rstrip(";").lower() for s in stmts)

# ------------------------------------------------------------------ jsonl helpers (resumable)
def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

def append_jsonl(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
