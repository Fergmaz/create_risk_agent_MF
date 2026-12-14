"""
Northbridge Bank - Credit Risk Natural-Language Query Engine (Streamlit app)

Pipeline (same logic as the notebook):
    1. Intent classification  -> verified template (VQ1-VQ10) or generated SQL
    2. Query construction     -> load template SQL or generate fresh read-only SQL
    3. Validation gate        -> read-only, schema, parse/plan, LLM relevance, template integrity
    4. Retry once (generated route only), otherwise escalate to a human analyst
    5. Execution              -> read-only SQLite connection
    6. Response generation    -> concise narrative, with SQL, raw data and confidence displayed

Every run is appended to an audit log (audit_log.jsonl).

Required files (same folder as app.py):
    credit_risk_portfolio.db   - SQLite database
    test_queries.csv           - optional, used for the sample-question buttons
Credentials (first one found is used):
    1. Streamlit secrets  (.streamlit/secrets.toml or the Streamlit Cloud secrets page)
    2. Environment variables OPENAI_API_KEY / OPENAI_API_BASE
    3. config.json        (local development only; do not commit it to GitHub)
"""

# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import datetime as dt          # Timestamps for the audit trail
import json                    # Parse LLM JSON output and write the audit log
import os                      # File paths and environment variables
import re                      # Regex helpers for SQL checks and output cleanup
import sqlite3                 # Read-only connection to the credit risk database
from typing import Any, Dict, List, Optional

import pandas as pd            # Tabular results
import streamlit as st         # Web UI
from langchain_openai import ChatOpenAI  # OpenAI chat models through LangChain

# ----------------------------------------------------------------------------
# Page configuration (must be the first Streamlit call)
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Northbridge Credit Risk Query Engine",
    page_icon="🏦",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DB_PATH = "credit_risk_portfolio.db"      # SQLite database file
TEST_CSV_PATH = "test_queries.csv"        # Ground-truth test cases (optional)
CONFIG_PATH = "config.json"               # Local credentials fallback
AUDIT_LOG_PATH = "audit_log.jsonl"        # One JSON record per pipeline run
MAX_ROWS_FOR_NARRATIVE = 50               # Cap rows sent to the LLM for the narrative


# ----------------------------------------------------------------------------
# Credentials and model setup
# ----------------------------------------------------------------------------
def load_credentials():
    """Return (api_key, base_url) from Streamlit secrets, env vars, or config.json."""
    api_key, base_url = None, None

    # 1) Streamlit secrets (raises if no secrets file exists, so guard it)
    try:
        api_key = st.secrets.get("OPENAI_API_KEY")
        base_url = st.secrets.get("OPENAI_API_BASE")
    except Exception:
        pass

    # 2) Environment variables
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    base_url = base_url or os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL")

    # 3) Local config.json (same format as the notebook)
    if not api_key and os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            cfg = json.load(f)
        api_key = cfg.get("OPENAI_API_KEY")
        base_url = base_url or cfg.get("OPENAI_API_BASE")

    return api_key, base_url


@st.cache_resource
def get_llms():
    """Create the two LLMs once per server process.

    llm            - routing, SQL generation, retry, response writing
    evaluator_llm  - independent relevance judge (stronger model)
    temperature=0 so the same question gives the same answer.
    """
    api_key, base_url = load_credentials()
    if not api_key:
        return None, None
    os.environ["OPENAI_API_KEY"] = api_key
    if base_url:
        os.environ["OPENAI_BASE_URL"] = base_url
    return (
        ChatOpenAI(model="gpt-4o-mini", temperature=0),
        ChatOpenAI(model="gpt-4o", temperature=0),
    )


@st.cache_resource
def get_connection():
    """Open the database in READ-ONLY mode (?mode=ro) so no write can ever succeed.

    check_same_thread=False is needed because Streamlit serves sessions from different threads.
    """
    if not os.path.exists(DB_PATH):
        return None
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, check_same_thread=False)


llm, evaluator_llm = get_llms()
conn = get_connection()

# ----------------------------------------------------------------------------
# Database schema given to the LLM
# ----------------------------------------------------------------------------
database_schema = """
sector_master:
  sector_code (TEXT, PK): internal sector identifier (e.g., SEC_RE, SEC_INFRA)
  sector_name (TEXT): human-readable sector name (e.g., Real Estate, Infrastructure)
  naics_code (TEXT): NAICS industry classification code
  naics_description (TEXT): NAICS code description
  is_sensitive_sector (INTEGER): 1 if sensitive sector, 0 otherwise

loan_master:
  loan_account_number (TEXT, PK): unique loan identifier
  borrower_id (TEXT): borrower identifier (joins to borrower_rating.borrower_id)
  borrower_name (TEXT): registered legal name of the borrower
  borrower_type (TEXT): entity type (C-Corporation, S-Corporation, LLC, LP, Partnership, Sole Proprietorship)
  group_name (TEXT): business group affiliation, NULL if standalone
  state (TEXT): state of registered office
  product_type (TEXT): Term Loan, Working Capital, Cash Credit, Overdraft, Bill Discounting, Letter of Credit
  loan_category (TEXT): Corporate, Mid-Corporate, SME
  sector_code (TEXT, FK): joins to sector_master.sector_code
  sanctioned_amount (REAL): original approved loan amount in USD
  disbursed_amount (REAL): total amount disbursed in USD
  outstanding_principal (REAL): current principal outstanding in USD
  outstanding_interest (REAL): accrued interest outstanding in USD
  total_outstanding (REAL): outstanding_principal + outstanding_interest in USD
  interest_rate (REAL): current interest rate as percentage
  rate_type (TEXT): Fixed, Floating, MCLR-linked, Repo-linked
  sanction_date (DATE): date of original sanction
  maturity_date (DATE): contractual maturity date
  repayment_frequency (TEXT): Monthly, Quarterly, Bullet
  branch_code (TEXT): originating branch identifier
  branch_name (TEXT): originating branch name
  relationship_manager (TEXT): assigned relationship manager name
  is_consortium (INTEGER): 1 if consortium loan, 0 otherwise
  is_restructured (INTEGER): 1 if restructured, 0 otherwise
  restructuring_date (DATE): date of last restructuring, NULL if not restructured
  is_secured (INTEGER): 1 if secured, 0 if unsecured
  days_past_due (INTEGER): current maximum days past due for the loan
  asset_classification (TEXT): Pass, Special Mention, Substandard, Doubtful, Loss
  classification_date (DATE): date current classification was assigned

borrower_rating:
  rating_id (INTEGER, PK): auto-increment identifier
  borrower_id (TEXT, FK): joins to loan_master.borrower_id
  rating_date (DATE): date of rating assessment
  internal_rating (TEXT): bank's internal rating grade (AAA through D, 18-grade scale)
  previous_rating (TEXT): rating grade from prior assessment
  rating_direction (TEXT): Upgraded, Downgraded, Maintained
  external_rating_agency (TEXT): S&P, Moody's, Fitch, DBRS Morningstar, Kroll, or NULL
  external_rating (TEXT): external agency rating
  pd_estimate (REAL): probability of default (decimal, e.g., 0.02 for 2%)
  rating_model_version (TEXT): internal rating model version

provisioning:
  provision_id (INTEGER, PK): auto-increment identifier
  loan_account_number (TEXT, FK): joins to loan_master.loan_account_number
  reporting_date (DATE): quarter-end reporting date
  ifrs9_stage (INTEGER): IFRS 9 stage (1, 2, or 3)
  stage_rationale (TEXT): reason for stage assignment
  pd_12_month (REAL): 12-month probability of default
  pd_lifetime (REAL): lifetime probability of default
  lgd_estimate (REAL): loss given default (decimal)
  ead_amount (REAL): exposure at default in USD
  ecl_amount (REAL): expected credit loss in USD
  provision_held (REAL): provision amount held in USD
  provision_coverage_ratio (REAL): provision_held / total_outstanding * 100
  is_individually_assessed (INTEGER): 1 if individually assessed, 0 if modeled

Available reporting_date values in provisioning: 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Available rating_date values in borrower_rating: 2024-09-30, 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Latest reporting_date: 2025-09-30
Latest rating_date: 2025-09-30
NPA definition: asset_classification IN ('Substandard', 'Doubtful', 'Loss')
"""

# ----------------------------------------------------------------------------
# Verified query templates (pre-approved, tested, version-controlled SQL)
# ----------------------------------------------------------------------------
# VQ1: Sector-wise Outstanding and NPA Breakdown
sql_1 = """SELECT
    sm.sector_name,
    ROUND(SUM(lm.total_outstanding) / 1000000.0, 2) AS total_outstanding_mn,
    ROUND(
        SUM(CASE
                WHEN lm.asset_classification IN ('Substandard', 'Doubtful', 'Loss')
                THEN lm.total_outstanding
                ELSE 0
            END) / 1000000.0, 2
    ) AS npa_exposure_mn
FROM loan_master AS lm
JOIN sector_master AS sm
    ON lm.sector_code = sm.sector_code
GROUP BY sm.sector_code, sm.sector_name
ORDER BY SUM(lm.total_outstanding) DESC"""

# VQ2: Portfolio Outstanding by Loan Category
sql_2 = """SELECT
    lm.loan_category,
    ROUND(SUM(lm.total_outstanding) / 1000000.0, 2) AS total_outstanding_mn,
    COUNT(lm.loan_account_number) AS loan_count
FROM loan_master AS lm
GROUP BY lm.loan_category
ORDER BY SUM(lm.total_outstanding) DESC"""

# VQ3: IFRS 9 Stage-wise Exposure and ECL (latest reporting quarter)
sql_3 = """SELECT
    p.ifrs9_stage,
    COUNT(p.loan_account_number) AS loan_count,
    ROUND(SUM(p.ead_amount) / 1000000.0, 2) AS total_ead_mn,
    ROUND(SUM(p.ecl_amount) / 1000000.0, 2) AS total_ecl_mn
FROM provisioning AS p
WHERE p.reporting_date = '2025-09-30'
GROUP BY p.ifrs9_stage
ORDER BY p.ifrs9_stage"""

# VQ4: Sector-wise Average Provision Coverage Ratio (latest reporting quarter)
sql_4 = """SELECT
    sm.sector_name,
    ROUND(AVG(p.provision_coverage_ratio), 4) AS avg_provision_coverage_ratio
FROM provisioning AS p
JOIN loan_master AS lm
    ON p.loan_account_number = lm.loan_account_number
JOIN sector_master AS sm
    ON lm.sector_code = sm.sector_code
WHERE p.reporting_date = '2025-09-30'
GROUP BY sm.sector_code, sm.sector_name
ORDER BY AVG(p.provision_coverage_ratio) DESC"""

# VQ5: Top 10 Individual Loans by Outstanding Exposure
sql_5 = """SELECT
    lm.loan_account_number,
    lm.borrower_name,
    sm.sector_name,
    ROUND(lm.total_outstanding / 1000000.0, 2) AS total_outstanding_mn,
    lm.asset_classification
FROM loan_master AS lm
LEFT JOIN sector_master AS sm
    ON lm.sector_code = sm.sector_code
ORDER BY lm.total_outstanding DESC, lm.loan_account_number
LIMIT 10"""

# VQ6: Top 5 Business Groups by Total Outstanding Exposure
sql_6 = """SELECT
    lm.group_name,
    COUNT(DISTINCT lm.loan_account_number) AS loan_count,
    ROUND(SUM(lm.total_outstanding) / 1000000.0, 2) AS total_outstanding_mn
FROM loan_master AS lm
WHERE lm.group_name IS NOT NULL
  AND TRIM(lm.group_name) <> ''
GROUP BY lm.group_name
ORDER BY SUM(lm.total_outstanding) DESC, lm.group_name
LIMIT 5"""

# VQ7: Currently Overdue Loans with Delinquency Information
sql_7 = """SELECT
    lm.loan_account_number,
    lm.borrower_name,
    sm.sector_name,
    ROUND(lm.total_outstanding / 1000000.0, 2) AS total_outstanding_mn,
    lm.days_past_due,
    lm.asset_classification
FROM loan_master AS lm
LEFT JOIN sector_master AS sm
    ON lm.sector_code = sm.sector_code
WHERE lm.days_past_due > 0
ORDER BY lm.days_past_due DESC, lm.total_outstanding DESC, lm.loan_account_number"""

# VQ8: Loan and Exposure Distribution by Days Past Due Bucket
sql_8 = """SELECT
    CASE
        WHEN lm.days_past_due = 0 THEN '0 (Current)'
        WHEN lm.days_past_due BETWEEN 1 AND 30 THEN '1-30'
        WHEN lm.days_past_due BETWEEN 31 AND 60 THEN '31-60'
        WHEN lm.days_past_due BETWEEN 61 AND 90 THEN '61-90'
        WHEN lm.days_past_due > 90 THEN '90+'
    END AS dpd_bucket,
    COUNT(lm.loan_account_number) AS loan_count,
    ROUND(SUM(lm.total_outstanding) / 1000000.0, 2) AS total_outstanding_mn
FROM loan_master AS lm
GROUP BY dpd_bucket
ORDER BY
    CASE dpd_bucket
        WHEN '0 (Current)' THEN 1
        WHEN '1-30' THEN 2
        WHEN '31-60' THEN 3
        WHEN '61-90' THEN 4
        WHEN '90+' THEN 5
        ELSE 6
    END"""

# VQ9: Borrowers Downgraded in the Latest Rating Cycle
sql_9 = """SELECT
    br.borrower_id,
    br.previous_rating,
    br.internal_rating AS current_internal_rating,
    br.pd_estimate
FROM borrower_rating AS br
WHERE br.rating_date = '2025-09-30'
  AND br.rating_direction = 'Downgraded'
ORDER BY br.pd_estimate DESC, br.borrower_id"""

# VQ10: Total Expected Credit Loss by Reporting Quarter
sql_10 = """SELECT
    p.reporting_date,
    ROUND(SUM(p.ecl_amount) / 1000000.0, 2) AS total_ecl_mn
FROM provisioning AS p
GROUP BY p.reporting_date
ORDER BY p.reporting_date ASC"""

# Library: template ID -> description (used for intent matching) + SQL (run unmodified)
verified_query_library = {
    "VQ1": {"description": "Sector-wise total outstanding and NPA amount breakdown across all sectors", "sql": sql_1},
    "VQ2": {"description": "Total portfolio outstanding broken down by loan category (Corporate, Mid-Corporate, SME)", "sql": sql_2},
    "VQ3": {"description": "IFRS 9 stage-wise summary showing loan count, exposure at default, and expected credit loss for the latest quarter", "sql": sql_3},
    "VQ4": {"description": "Average provision coverage ratio by sector for the latest reporting quarter", "sql": sql_4},
    "VQ5": {"description": "Top 10 largest loan exposures by outstanding amount at the borrower level", "sql": sql_5},
    "VQ6": {"description": "Top 5 largest exposures aggregated at the business group level", "sql": sql_6},
    "VQ7": {"description": "All overdue loan accounts with their days past due and asset classification", "sql": sql_7},
    "VQ8": {"description": "Distribution of loans across days-past-due buckets showing aging profile of the portfolio", "sql": sql_8},
    "VQ9": {"description": "Borrowers whose internal rating was downgraded in the latest rating cycle", "sql": sql_9},
    "VQ10": {"description": "Expected credit loss trend across all reporting quarters showing provisioning movement over time", "sql": sql_10},
}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def extract_json(text: str) -> Optional[dict]:
    """Pull the first JSON object out of an LLM reply (handles markdown fences). None if unparseable."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


def strip_sql_fences(sql: str) -> str:
    """Remove ```sql ... ``` fences if the model added them despite instructions."""
    sql = re.sub(r"^```sql\s*|\s*```$", "", sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    sql = re.sub(r"^```\s*|\s*```$", "", sql, flags=re.MULTILINE).strip()
    return sql


# ----------------------------------------------------------------------------
# Tool 1: Intent classification
# ----------------------------------------------------------------------------
def classify_intent(user_question: str, query_library: dict) -> dict:
    """Route the question to a verified template or to fresh SQL generation.

    Returns {'route': 'verified'|'generated', 'query_id': 'VQn'|None, 'match_reason': str}
    """
    library_descriptions = "\n".join(
        f"{qid}: {entry['description']}" for qid, entry in query_library.items()
    )

    classification_prompt = f"""
### ROLE
You are a query router for a credit risk analytics system. Your job is to decide whether a business user's question can be answered by one of the pre-approved query templates, or whether it needs fresh SQL generation.

### INPUT
User Question:
{user_question}

Available Verified Query Templates:
{library_descriptions}

### INSTRUCTIONS
1. Read the user question carefully and identify the analytical intent.
2. Compare the intent against each template description.
3. Match on semantic meaning, not exact wording. For example:
   - 'bad loans', 'non-performing', 'NPAs', or 'stressed assets' means asset_classification IN ('Substandard', 'Doubtful', 'Loss').
   - 'overdue', 'delinquent', 'late on payments', or 'behind on payments' means days_past_due > 0.
   - 'industry' or 'segment' refers to sector (sector_name).
   - 'exposure' or 'how much is owed' means total_outstanding.
   - 'expected losses', 'provisions', or 'ECL' refers to the provisioning table (ecl_amount, provision_held).
   - 'downgraded' or 'rating got worse' means rating_direction = 'Downgraded'.
   - 'latest quarter' or 'current quarter' means the 2025-09-30 reporting date.
   - 'conglomerate' or 'parent group' refers to group_name.
4. If a template genuinely answers the question, return that template ID.
5. If no template covers the question, return null for the query_id and set the route to generated.
6. Be careful about the shape of the answer. A question asking for row-level detail should NOT match a template that returns an aggregate, and the reverse also applies. For example:
   - "Show me the overdue loans" wants individual loans, so match VQ7, not the DPD bucket summary VQ8.
   - "How many loans are overdue by bucket?" wants an aggregate, so match VQ8, not VQ7.
   - "What are our 10 biggest loans?" wants individual loans, so match VQ5. "Who are our biggest borrower groups?" wants aggregates by group, so match VQ6.
   - "Total exposure by sector" wants one row per sector, so match VQ1, not a loan-level listing.
   - "What is NPA exposure for the real estate sector?" asks for a figure no template filters to; a template that returns all sectors still covers it, so match VQ1.
   - A question no template covers (for example, average interest rate by sector, or restructured loans) must return null and route to generated.

### OUTPUT
Return ONLY a valid JSON dictionary with these exact keys:
{{
  "route": "verified" or "generated",
  "query_id": "VQ1" or "VQ2" ... "VQ10" or null,
  "match_reason": "one short sentence explaining the decision"
}}
Do not include any other text.
"""

    response = llm.invoke(classification_prompt).content.strip()
    parsed = extract_json(response)

    # Fail safe: anything unparseable or pointing at an unknown template goes to the generated route
    if not parsed:
        return {"route": "generated", "query_id": None, "match_reason": "Could not parse classification"}
    if parsed.get("route") == "verified" and parsed.get("query_id") in query_library:
        return {"route": "verified", "query_id": parsed["query_id"], "match_reason": parsed.get("match_reason", "")}
    return {"route": "generated", "query_id": None, "match_reason": parsed.get("match_reason", "")}


# ----------------------------------------------------------------------------
# Tool 2: Query generation (novel questions)
# ----------------------------------------------------------------------------
def generate_query(user_question: str, schema_context: str) -> str:
    """Generate one read-only, SQLite-compatible SQL query from the schema."""
    generation_prompt = f"""
### ROLE
You are a senior SQL developer specializing in credit risk analytics on a SQLite database.

### INPUT
User Question:
{user_question}

Database Schema:
{schema_context}

### INSTRUCTIONS
1. Write a single SQL query that answers the user question using only the provided schema.
2. The query must be read-only. Use SELECT (or WITH ... SELECT). Never use DROP, DELETE, UPDATE, INSERT, ALTER, or TRUNCATE.
3. Use ONLY the tables and columns listed in the schema. Never invent, rename, or add suffixes to column names (for example, use sanctioned_amount, never sanctioned_amount_usd).
4. Resolve named entities using sector_name, borrower_name, and group_name.
5. Ensure the query is SQLite compatible.
6. In SQLite, never subtract Date() or date columns directly (e.g. Date(a)-Date(b)); it silently returns 0. Always use julianday(a)-julianday(b) for date differences.
7. Alias every computed numeric column with a suffix that states its unit, so the result is self-describing. Use _mn for dollar amounts in millions (divide by 1000000.0), _usd for dollar amounts, _pct for percentages, _count for counts, and _days for day values. Apply suffixes ONLY to aliases you create with AS, never to existing schema columns. Avoid bare aliases like "value", "amount", or "total".
8. When the question mentions NPA, use asset_classification IN ('Substandard', 'Doubtful', 'Loss'). When it says latest quarter, use reporting_date = '2025-09-30' (provisioning) or rating_date = '2025-09-30' (borrower_rating).

### OUTPUT
Return ONLY the SQL query, with no markdown code blocks, no comments, and no explanation.
"""
    return strip_sql_fences(llm.invoke(generation_prompt).content.strip())


# ----------------------------------------------------------------------------
# Tool 3: Query validation (five checks)
# ----------------------------------------------------------------------------
# Words that can follow a table name in FROM/JOIN but are NOT table aliases
_NOT_ALIASES = {"on", "where", "group", "order", "left", "right", "inner", "outer", "join",
                "limit", "having", "union", "cross", "natural", "using", "as"}


def check_schema_conformance(sql: str, db_connection) -> List[str]:
    """Return a list of 'alias.column' references that do not exist in the real tables.

    Only qualified references (e.g. lm.sanctioned_amount_usd) are checked. This catches
    invented columns precisely, without false alarms on aliases or SQL functions.
    """
    cur = db_connection.cursor()
    tables = {r[0].lower() for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    table_cols = {t: {c[1].lower() for c in cur.execute(f"PRAGMA table_info({t})")} for t in tables}

    # Ignore text inside string literals, then lowercase
    cleaned = re.sub(r"'[^']*'", "''", sql).lower()

    # Map each alias (and the table name itself) to its real table
    alias_map = {t: t for t in tables}
    for m in re.finditer(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)(?:\s+(?:as\s+)?([a-z_][a-z0-9_]*))?", cleaned):
        table, alias = m.group(1), m.group(2)
        if table in tables and alias and alias not in _NOT_ALIASES:
            alias_map[alias] = table

    missing = []
    for m in re.finditer(r"\b([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\b", cleaned):
        prefix, col = m.group(1), m.group(2)
        if prefix in alias_map and col not in table_cols[alias_map[prefix]]:
            missing.append(f"{prefix}.{col}")
    return sorted(set(missing))


def validate_query(user_question, candidate_sql, db_connection, query_library, query_id=None) -> dict:
    """Run the five validation checks. Approved only if every applicable check passes."""
    result = {"passed": False, "failed_check": None, "details": "", "relevance_confidence": None}

    # Check 1: read-only shape ------------------------------------------------
    sql_upper = candidate_sql.upper().strip()
    forbidden_keywords = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE", "ATTACH"]
    if not (sql_upper.startswith("SELECT") or sql_upper.startswith("WITH")):
        result["failed_check"] = "read_only_shape"
        result["details"] = "Query must start with SELECT or WITH"
        return result
    for kw in forbidden_keywords:
        if re.search(r"\b" + kw + r"\b", sql_upper):
            result["failed_check"] = "read_only_shape"
            result["details"] = f"Forbidden keyword detected: {kw}"
            return result
    if re.search(r"\bREPLACE\s+INTO\b", sql_upper):  # REPLACE() the string function is allowed
        result["failed_check"] = "read_only_shape"
        result["details"] = "Forbidden statement detected: REPLACE INTO"
        return result
    if ";" in candidate_sql.rstrip(";").rstrip():
        result["failed_check"] = "read_only_shape"
        result["details"] = "Multiple statements are not allowed"
        return result

    # Check 2: schema conformance --------------------------------------------
    missing = check_schema_conformance(candidate_sql, db_connection)
    if missing:
        result["failed_check"] = "schema_conformance"
        result["details"] = f"Column(s) not found in the schema: {', '.join(missing)}"
        return result

    # Check 3: parse-and-plan dry run (EXPLAIN) -------------------------------
    cur = db_connection.cursor()
    try:
        cur.execute(f"EXPLAIN {candidate_sql}")
        cur.fetchall()
    except sqlite3.Error as e:
        result["failed_check"] = "parse_plan_dry_run"
        result["details"] = f"SQL failed to parse or plan: {e}"
        return result

    # Check 4: LLM relevance judge --------------------------------------------
    is_verified_track = query_id is not None and query_id in query_library
    track_context = (
        "This SQL is a pre-approved VERIFIED TEMPLATE. It is intentionally broad "
        "(e.g., it may return all sectors/categories/stages rather than filtering to "
        "just what the user asked). A separate response-generation step will filter and "
        "highlight the relevant rows afterward. Do NOT fail this query for lacking a "
        "WHERE clause that narrows to the user's specific sector/category/stage; judge "
        "only whether the underlying metric, tables, and aggregation logic match the "
        "question's intent."
        if is_verified_track else
        "This SQL was freshly generated for this specific question and should be "
        "appropriately scoped/filtered to answer it directly."
    )

    relevance_prompt = f"""
### ROLE
You are a senior data validator. Your job is to check whether a SQL query
correctly answers a business user's question.

### Context
{track_context}

### Input
User Question:
{user_question}

Candidate SQL:
{candidate_sql}

### INSTRUCTIONS
Assess whether the SQL genuinely answers what the user asked, considering:

1. Does it query the correct tables and columns?
2. Does it apply the right aggregations and groupings?
3. Does it handle the requested business definitions correctly (NPA = Substandard, Doubtful, Loss)?
4. Does it resolve named entities correctly?
5. Does it return the right shape of answer?
6. If this is a verified template, do not penalize it for returning
   a broader result set than the question's scope.

### OUTPUT
Return ONLY a JSON dictionary:
{{
  "verdict": "yes" or "no",
  "confidence": 0.0 to 1.0,
  "reason": "one short sentence"
}}
"""
    relevance_json = extract_json(evaluator_llm.invoke(relevance_prompt).content.strip())
    if relevance_json is None:
        # Fail closed: an unreadable verdict must never count as approval
        result["failed_check"] = "llm_relevance"
        result["details"] = "Relevance check failed: judge response could not be parsed"
        return result

    confidence = float(relevance_json.get("confidence", 0.0) or 0.0)
    result["relevance_confidence"] = confidence
    if relevance_json.get("verdict") == "no" or confidence < 0.6:
        result["failed_check"] = "llm_relevance"
        result["details"] = f"Relevance check failed: {relevance_json.get('reason', 'unknown')}"
        return result

    # Check 5: template integrity (verified track only) -----------------------
    if is_verified_track:
        expected_sql = query_library[query_id]["sql"].strip().rstrip(";")
        actual_sql = candidate_sql.strip().rstrip(";")
        try:
            # Wrapping in a subquery works even when the SQL already ends in LIMIT
            # (appending " LIMIT 0" would be a syntax error for VQ5 and VQ6)
            expected_cols = [d[0] for d in cur.execute(f"SELECT * FROM ({expected_sql}) LIMIT 0").description]
            actual_cols = [d[0] for d in cur.execute(f"SELECT * FROM ({actual_sql}) LIMIT 0").description]
            if expected_cols != actual_cols:
                result["failed_check"] = "template_integrity"
                result["details"] = f"Expected columns {expected_cols}, got {actual_cols}"
                return result
        except sqlite3.Error as e:
            result["failed_check"] = "template_integrity"
            result["details"] = f"Template integrity check failed: {e}"
            return result

    result["passed"] = True
    result["details"] = "All validation checks passed"
    return result


# ----------------------------------------------------------------------------
# Tool 4: Retry generation (one retry, generated route only)
# ----------------------------------------------------------------------------
def retry_generation(user_question, failed_sql, error_message, schema_context) -> str:
    """Regenerate SQL after a validation failure, feeding the error back to the LLM."""
    retry_prompt = f"""
### ROLE
You are a senior SQL developer fixing a query that failed validation.

User Question:
{user_question}

Failed SQL:
{failed_sql}

Validation Error:
{error_message}

Database Schema:
{schema_context}

### INSTRUCTIONS
1. Fix only the specific issue identified by the validation error.
2. Preserve the original intent of the query.
3. The revised SQL must be read-only SELECT (or WITH ... SELECT).
4. Use ONLY tables and columns from the schema. Never invent, rename, or add suffixes to column names.
5. Ensure the query is SQLite compatible.

### OUTPUT
Return ONLY the corrected SQL, with no markdown code blocks, no comments, and no explanation.
"""
    return strip_sql_fences(llm.invoke(retry_prompt).content.strip())


# ----------------------------------------------------------------------------
# Tool 5: Query execution (deterministic, read-only)
# ----------------------------------------------------------------------------
def execute_query(validated_sql, db_connection) -> dict:
    """Run a gate-passed query and apply simple reasonableness checks to the result."""
    result = {"dataframe": None, "reasonable": True, "warnings": []}

    df = pd.read_sql_query(validated_sql, db_connection)
    result["dataframe"] = df

    if df.empty:
        result["warnings"].append("Query returned an empty result")

    for col in df.select_dtypes(include="number").columns:
        if (df[col] < 0).any() and "deviation" not in col.lower() and "change" not in col.lower():
            result["warnings"].append(f"Column {col} contains negative values")
        null_count = int(df[col].isnull().sum())
        if null_count > len(df) * 0.5:
            result["warnings"].append(f"Column {col} has {null_count} null values")

    if len(result["warnings"]) > 2:
        result["reasonable"] = False
    return result


# ----------------------------------------------------------------------------
# Tool 6: Response generation
# ----------------------------------------------------------------------------
def generate_response(user_question, dataframe: pd.DataFrame, route, query_id=None) -> str:
    """Write a concise, factual narrative from the query result."""
    # Large results (e.g. every overdue loan) are truncated for the LLM; the full table is still shown in the app
    total_rows = len(dataframe)
    shown_df = dataframe.head(MAX_ROWS_FOR_NARRATIVE)
    truncation_note = (
        f"\n(Showing the first {MAX_ROWS_FOR_NARRATIVE} of {total_rows} rows. State the total row count if relevant.)"
        if total_rows > MAX_ROWS_FOR_NARRATIVE else ""
    )

    response_prompt = f"""
### ROLE
You are a credit risk analyst on Northbridge Bank's Credit Risk Analytics team, writing a concise, factual response to a commercial lending portfolio question for a business user who does not read SQL. You report only what the returned data shows, in plain business language, and you never make credit decisions or speculate beyond the data.

### INPUT
User Question:
{user_question}

Query Results:
{shown_df.to_string()}{truncation_note}

### INSTRUCTIONS
1. Answer the user's specific question directly. Do not dump the entire table.
2. If the user asked about a specific sector, borrower group, loan category, IFRS 9 stage, DPD bucket, or asset classification, highlight only those rows.
3. Provide context from other rows only when it adds value (for example, ranking, share of total, or comparison to the portfolio).
4. State exact numbers from the data. Do not round beyond what is shown, and do not calculate new figures (such as ratios or percentages) that are not in the returned data.
5. Flag anything notable that is visible in the data, such as high concentration in one sector or group, a high share of NPA exposure, a sector with notably low provision coverage, or a borrower with a large PD estimate or a downgrade. Describe what the data shows without speculating on causes.
6. Use clear, neutral, professional language suitable for an internal credit risk memo to the Credit Committee or Risk Management Committee.
7. Keep the response focused. Two to four sentences for simple questions, up to a short paragraph for complex ones.
8. State the unit for every number, inferred from its column name:
   - _mn (for example, total_outstanding_mn, total_ecl_mn, total_ead_mn) as "$X million".
   - loan_count or other counts as a plain count (for example, "42 loans").
   - days_past_due as "X days past due".
   - ratios and PD columns (provision_coverage_ratio, pd_estimate, pd_12_month) in the format they are stored. Do not convert a fraction to a percentage.
   Never state a bare number when the source column implies a unit.
9. For time-dependent answers (provisioning, ratings), state the as-of date (for example, "as of 2025-09-30"). For loan_master results, say "current portfolio" instead of inventing a date.
10. Where NPA is mentioned, it means Substandard, Doubtful, or Loss classification. Do not use "NPA" for loans that are merely overdue.
11. If the result is empty, or contains NULL or "Unmapped" categories, say so plainly instead of omitting or smoothing it over.
12. Do not make credit decisions, recommendations, or forecasts. If the question requires judgment (provisioning adequacy, borrower outlook, risk appetite), report what the data shows and recommend review by a credit risk analyst.

### OUTPUT
Return ONLY the natural language response text, with no markdown headers or bullet points unless truly needed.
"""
    return llm.invoke(response_prompt).content.strip()


# ----------------------------------------------------------------------------
# Audit trail
# ----------------------------------------------------------------------------
def write_audit_record(log: Dict[str, Any]) -> None:
    """Append one JSON line per pipeline run: question, route, every SQL attempt, outcome."""
    record = {"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(), **log}
    try:
        with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except OSError:
        pass  # Never let a logging problem break the user's answer


# ----------------------------------------------------------------------------
# Pipeline orchestration
# ----------------------------------------------------------------------------
def _run_pipeline_core(user_question, db_connection, query_library, schema_context) -> dict:
    """Chain all tools in order. Returns the full output (narrative, SQL, data, log)."""
    log = {
        "user_question": user_question,
        "route": None,
        "query_id": None,
        "match_reason": None,
        "candidate_sql": None,
        "gate_result": None,
        "attempts": [],          # every SQL attempt with its validation outcome (audit)
        "retry_used": False,
        "escalated": False,
        "executed_sql": None,
        "row_count": None,
        "confidence": None,
        "narrative": None,
    }

    def record_attempt(label, sql, gate):
        log["attempts"].append({
            "attempt": label,
            "sql": sql,
            "passed": gate["passed"],
            "failed_check": gate.get("failed_check"),
            "details": gate.get("details"),
            "relevance_confidence": gate.get("relevance_confidence"),
        })

    # Step 1: intent classification
    classification = classify_intent(user_question, query_library)
    log["route"] = classification["route"]
    log["query_id"] = classification.get("query_id")
    log["match_reason"] = classification.get("match_reason")

    # Step 2: query construction (template SQL is used unmodified)
    if log["route"] == "verified" and log["query_id"] in query_library:
        candidate_sql = query_library[log["query_id"]]["sql"]
    else:
        candidate_sql = generate_query(user_question, schema_context)
    log["candidate_sql"] = candidate_sql

    # Step 3: validation gate
    gate = validate_query(user_question, candidate_sql, db_connection, query_library, log["query_id"])
    log["gate_result"] = gate
    record_attempt("initial", candidate_sql, gate)

    # Step 4: retry once on the generated track
    if not gate["passed"] and log["route"] == "generated":
        candidate_sql = retry_generation(user_question, candidate_sql, gate["details"], schema_context)
        log["candidate_sql"] = candidate_sql
        log["retry_used"] = True
        gate = validate_query(user_question, candidate_sql, db_connection, query_library, None)
        log["gate_result"] = gate
        record_attempt("retry", candidate_sql, gate)

    # Step 5: escalate to a human analyst if still failing
    if not gate["passed"]:
        log["escalated"] = True
        log["narrative"] = (
            f"Query could not be reliably resolved. Escalated to human analyst. Failure: {gate['details']}"
        )
        log["confidence"] = "ESCALATED"
        return {"log": log, "dataframe": None, **log}

    # Step 6: execute on the read-only connection
    log["executed_sql"] = candidate_sql
    exec_result = execute_query(candidate_sql, db_connection)
    df = exec_result["dataframe"]
    log["row_count"] = len(df)
    log["execution_warnings"] = exec_result["warnings"]

    # Step 7: response generation. Confidence comes from the validation gate's relevance check (0-1)
    log["narrative"] = generate_response(user_question, df, log["route"], log["query_id"])
    log["confidence"] = gate.get("relevance_confidence")

    return {"log": log, "dataframe": df, **log}


def run_pipeline(user_question, db_connection, query_library, schema_context) -> dict:
    """Single entry point: runs the pipeline, escalates on any unexpected error, always audits."""
    try:
        output = _run_pipeline_core(user_question, db_connection, query_library, schema_context)
    except Exception as e:  # API failure, SQL execution error, etc.
        log = {
            "user_question": user_question, "route": None, "query_id": None, "match_reason": None,
            "candidate_sql": None, "gate_result": None, "attempts": [], "retry_used": False,
            "escalated": True, "executed_sql": None, "row_count": None, "confidence": "ESCALATED",
            "narrative": f"Query could not be completed and was escalated to a human analyst. Error: {e}",
        }
        output = {"log": log, "dataframe": None, **log}
    write_audit_record(output["log"])
    return output


# ----------------------------------------------------------------------------
# Streamlit user interface
# ----------------------------------------------------------------------------
st.title("🏦 Northbridge Credit Risk Query Engine")
st.caption(
    "Ask routine commercial lending portfolio questions in plain English. "
    "Every answer shows the SQL used, the raw data returned, and a confidence score. "
    "Read-only. Complex or ambiguous questions are escalated to a credit risk analyst."
)

# Stop early with a clear message if the environment is not set up
if llm is None:
    st.error("No OpenAI API key found. Add OPENAI_API_KEY (and OPENAI_API_BASE if needed) to Streamlit secrets, "
             "environment variables, or config.json.")
    st.stop()
if conn is None:
    st.error(f"Database file '{DB_PATH}' was not found next to app.py.")
    st.stop()

# Session state: current question text, last result, and run history
st.session_state.setdefault("question_input", "")
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("history", [])


def set_question(q: str) -> None:
    """Button callback: put a sample question into the input box."""
    st.session_state["question_input"] = q


# ---- Sidebar: sample questions, history, audit log -------------------------
with st.sidebar:
    st.header("Sample questions")
    if os.path.exists(TEST_CSV_PATH):
        samples = pd.read_csv(TEST_CSV_PATH)
        for i, row in samples.iterrows():
            label = f"{row['Test Case']}: {row['User Query']}"
            st.button(label, key=f"sample_{i}", on_click=set_question, args=(row["User Query"],))
    else:
        st.caption("Add test_queries.csv next to app.py to show the evaluation questions here.")

    st.header("Session history")
    if st.session_state["history"]:
        st.dataframe(pd.DataFrame(st.session_state["history"]))
    else:
        st.caption("No questions asked yet.")

    with st.expander("Audit log (last 20 runs)"):
        if os.path.exists(AUDIT_LOG_PATH):
            with open(AUDIT_LOG_PATH, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            audit_df = pd.DataFrame(rows)
            keep = [c for c in ["timestamp_utc", "user_question", "route", "query_id",
                                "confidence", "retry_used", "escalated"] if c in audit_df.columns]
            st.dataframe(audit_df[keep].tail(20))
            with open(AUDIT_LOG_PATH, "rb") as f:
                st.download_button("Download full audit log", f, file_name="audit_log.jsonl")
        else:
            st.caption("No runs logged yet.")

# ---- Main panel: question input -------------------------------------------
question = st.text_input(
    "Your question",
    key="question_input",
    placeholder="e.g., What is our total outstanding exposure by sector, and how much is NPA?",
)
run_clicked = st.button("Run query", type="primary")

if run_clicked:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Routing, validating, and running your query..."):
            st.session_state["last_result"] = run_pipeline(
                question.strip(), conn, verified_query_library, database_schema
            )
        res = st.session_state["last_result"]
        st.session_state["history"].append({
            "question": res["user_question"],
            "route": res["route"],
            "template": res["query_id"],
            "confidence": res["confidence"],
        })

# ---- Main panel: results ---------------------------------------------------
result = st.session_state["last_result"]
if result:
    st.subheader("Answer")
    if result["escalated"]:
        # Human-in-the-loop: nothing is executed when validation fails
        st.warning(result["narrative"])
        st.info("This question has been escalated to a credit risk analyst for review.")
    else:
        st.success(result["narrative"])

    # Headline metrics: route, template, confidence, row count
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Route", result["route"] or "n/a")
    c2.metric("Template", result["query_id"] or "None (generated)")
    conf = result["confidence"]
    c3.metric("Confidence", f"{conf:.2f}" if isinstance(conf, (int, float)) else str(conf))
    c4.metric("Rows returned", result["row_count"] if result["row_count"] is not None else "n/a")

    # Transparency: the SQL that produced (or failed to produce) the answer
    with st.expander("SQL used", expanded=not result["escalated"]):
        st.code(result["executed_sql"] or result["candidate_sql"] or "-- no SQL", language="sql")

    # Transparency: the raw data behind the narrative
    if result["dataframe"] is not None:
        with st.expander("Raw data returned", expanded=True):
            st.dataframe(result["dataframe"])
            st.download_button(
                "Download as CSV",
                result["dataframe"].to_csv(index=False).encode("utf-8"),
                file_name="query_result.csv",
                mime="text/csv",
            )
        for w in result.get("execution_warnings", []) or []:
            st.warning(w)

    # Transparency: routing reason and every validation attempt
    with st.expander("Pipeline trace"):
        st.write(f"**Routing reason:** {result['match_reason']}")
        st.write(f"**Retry used:** {result['retry_used']}")
        for att in result["attempts"]:
            status = "passed" if att["passed"] else f"failed ({att['failed_check']})"
            st.write(f"**Attempt: {att['attempt']}** - {status}")
            if not att["passed"]:
                st.write(att["details"])
            st.code(att["sql"], language="sql")
