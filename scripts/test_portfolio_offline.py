"""Run the public unit/UI suite without network, real credentials, or dotenv."""
import os
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
for k in tuple(os.environ):
    if k.startswith(("OPENAI_", "NEO4J_", "LANGFUSE_", "LINEAGE_")):
        os.environ.pop(k,None)
os.environ["LANGFUSE_TRACING_ENABLED"]="false"
def guard(event,args):
    if event in ("socket.connect","socket.sendto","socket.getaddrinfo"):
        raise PermissionError("network disabled for portfolio tests")
    if event=="open" and isinstance(args[0],(str,bytes)) and Path(os.fsdecode(args[0])).name==".env":
        raise PermissionError("dotenv disabled for portfolio tests")
sys.addaudithook(guard)
result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.discover("tests"))
raise SystemExit(not result.wasSuccessful())
