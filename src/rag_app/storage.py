import os
import shutil
from pathlib import Path

from rag_app.config import DATA_DIR


def save_upload(src: Path, filename: str) -> str:
    """
    Save an uploaded file. Returns a local path suitable for ingest_local_file().
    If S3_BUCKET is set, uploads to S3 AND keeps a local copy in data/ for indexing.
    If not set, saves locally only.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / filename
    shutil.copy2(src, dest)

    bucket = os.getenv("S3_BUCKET")
    if bucket:
        try:
            import boto3
            s3 = boto3.client(
                "s3",
                endpoint_url=os.getenv("S3_ENDPOINT_URL"),        # set for MinIO
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
                region_name=os.getenv("AWS_REGION", "us-east-1"),
            )
            s3.upload_file(str(dest), bucket, filename)
        except Exception as e:
            # S3 upload failure is non-fatal — file is already saved locally
            import logging
            logging.getLogger("rag_api").warning("S3 upload failed for %s: %s", filename, e)

    return str(dest)
