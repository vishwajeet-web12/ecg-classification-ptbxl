import os
import time
import boto3
from botocore import UNSIGNED
from botocore.config import Config
from concurrent.futures import ThreadPoolExecutor

s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED, max_pool_connections=16, retries={"max_attempts": 10, "mode": "standard"}))
bucket = "physionet-open"
prefix = "ptb-xl/1.0.3/"
keys = []

pg = s3.get_paginator("list_objects_v2")
for page in pg.paginate(Bucket=bucket, Prefix=prefix):
    for o in page.get("Contents", []):
        k = o["Key"]
        if "/records100/" in k or k.endswith("ptbxl_database.csv") or k.endswith("scp_statements.csv"):
            keys.append(k)

print("files found:", len(keys))


def get(k):
    path = os.path.join("data", "raw", k)
    if os.path.exists(path):
        return True
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        s3.download_file(bucket, k, path)
        return True
    except Exception:
        return False


todo = keys
for r in range(6):
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(get, todo))
    todo = [k for k, o in zip(todo, ok) if not o]
    print("round", r + 1, "remaining", len(todo))
    if len(todo) == 0:
        break
    time.sleep(10)

print("done" if len(todo) == 0 else "still missing " + str(len(todo)))