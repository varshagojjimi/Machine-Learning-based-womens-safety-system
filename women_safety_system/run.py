"""Start the server:  python run.py [--host 0.0.0.0] [--port 8000] [--https]"""
import argparse
import os
import subprocess
import sys

import uvicorn

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="0.0.0.0")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--https", action="store_true", help="serve with a self-signed cert (needed for phone sensors/camera/mic)")
a = ap.parse_args()

kw = {}
if a.https:
    if not os.path.exists("certs/cert.pem"):
        os.makedirs("certs", exist_ok=True)
        subprocess.check_call(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "certs/key.pem",
                               "-out", "certs/cert.pem", "-days", "365", "-subj", "/CN=localhost"])
    kw = dict(ssl_keyfile="certs/key.pem", ssl_certfile="certs/cert.pem")
uvicorn.run("app.main:app", host=a.host, port=a.port, **kw)
