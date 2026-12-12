import os
import tempfile

os.environ["DB_PATH"] = tempfile.mktemp(suffix=".db")
os.environ["CONFIRM_TIMEOUT_SEC"] = "5"
