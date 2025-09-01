import os
import psycopg2
from psycopg2.pool import SimpleConnectionPool

# AI_DB_URL format examples:
#   postgres://user:pass@host:5432/dbname
#   or JDBC converted to libpq (strip 'jdbc:' prefix if present)
DB_URL = os.getenv("AI_DB_URL")
if not DB_URL:
    raise RuntimeError("AI_DB_URL env var is required")

if DB_URL.startswith("jdbc:"):
    DB_URL = DB_URL.replace("jdbc:", "", 1)

POOL = SimpleConnectionPool(minconn=1, maxconn=5, dsn=DB_URL)

def get_conn():
    return POOL.getconn()

def put_conn(conn):
    POOL.putconn(conn)
