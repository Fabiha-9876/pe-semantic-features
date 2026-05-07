#!/usr/bin/env python3
"""
Re-download the exact 1,263 malware samples used in the semantic-features
paper by SHA256 hash, using the MalwareBazaar API.

Reads hashes from features_output.csv (the column 'filename' stores
'<sha256>.exe'). Skips samples already present. Rate-limited.

Outputs:
  ../extracted/<sha256>.exe  (raw PE files, AES-extracted from MalwareBazaar)
  redownload_log.csv         (per-sample status: ok/missing/error)
"""

import csv
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import pyzipper
except ImportError:
    print("Install with: pip install pyzipper python-dotenv", file=sys.stderr)
    sys.exit(1)


BASE_URL = "https://mb-api.abuse.ch/api/v1/"
ZIP_PASSWORD = b"infected"

API_KEY = os.environ.get("MALWAREBAZAAR_API_KEY", "")
if not API_KEY:
    print("ERROR: set MALWAREBAZAAR_API_KEY in env or .env file.", file=sys.stderr)
    sys.exit(1)


def hash_from_filename(name: str) -> str:
    base = name.split('/')[-1]
    if base.endswith('.exe') or base.endswith('.dll'):
        base = base.rsplit('.', 1)[0]
    return base.lower()


def download_one(session, sha256, zip_dir, extract_dir):
    target = list(extract_dir.glob(f"{sha256}.*"))
    if target:
        return 'skip'
    try:
        resp = session.post(
            BASE_URL,
            data={"query": "get_file", "sha256_hash": sha256},
            timeout=60,
        )
    except Exception as e:
        return f'net_error:{e!r}'

    if resp.content[:9] == b'{"query_s':
        # JSON response = sample missing or error
        return f'missing:{resp.text[:120]}'

    if resp.content[:2] != b'PK':
        return f'unknown_response:{resp.content[:32]!r}'

    zip_path = zip_dir / f"{sha256}.zip"
    with open(zip_path, 'wb') as fh:
        fh.write(resp.content)
    try:
        with pyzipper.AESZipFile(zip_path, 'r') as zf:
            zf.extractall(path=extract_dir, pwd=ZIP_PASSWORD)
    except Exception as e:
        return f'extract_error:{e!r}'
    try:
        zip_path.unlink()
    except Exception:
        pass
    return 'ok'


def main():
    here = Path(__file__).resolve().parent
    repo = here.parent
    csv_path = here / 'features_output.csv'
    extract_dir = repo / 'extracted'
    zip_dir = repo / 'extracted_zips'
    extract_dir.mkdir(parents=True, exist_ok=True)
    zip_dir.mkdir(parents=True, exist_ok=True)
    log_path = here / 'redownload_log.csv'

    df = pd.read_csv(csv_path)
    hashes = [hash_from_filename(n) for n in df['filename']]
    hashes = [h for h in hashes if len(h) == 64]
    print(f'Loaded {len(hashes)} sha256 hashes from {csv_path.name}')
    print(f'Output dir: {extract_dir}')

    # Read prior log if exists, to resume.
    done = set()
    if log_path.exists():
        with open(log_path) as fh:
            for row in csv.DictReader(fh):
                if row.get('status') in ('ok', 'skip'):
                    done.add(row['sha256'])
        print(f'Resuming: {len(done)} already done in log')

    todo = [h for h in hashes if h not in done]
    print(f'To download: {len(todo)} of {len(hashes)}')

    session = requests.Session()
    session.headers.update({"Auth-Key": API_KEY})

    counts = {'ok': 0, 'skip': 0, 'missing': 0, 'error': 0}
    write_header = not log_path.exists()
    with open(log_path, 'a', newline='') as logfh:
        w = csv.DictWriter(logfh, fieldnames=['sha256', 'status', 'detail'])
        if write_header:
            w.writeheader()

        for i, h in enumerate(todo, 1):
            status = download_one(session, h, zip_dir, extract_dir)
            if status == 'ok':
                counts['ok'] += 1; cat = 'ok'; detail = ''
            elif status == 'skip':
                counts['skip'] += 1; cat = 'skip'; detail = ''
            elif status.startswith('missing'):
                counts['missing'] += 1; cat = 'missing'; detail = status
            else:
                counts['error'] += 1; cat = 'error'; detail = status
            w.writerow({'sha256': h, 'status': cat, 'detail': detail})
            logfh.flush()

            if i % 25 == 0 or i == len(todo):
                print(
                    f'[{i}/{len(todo)}] ok={counts["ok"]} '
                    f'missing={counts["missing"]} error={counts["error"]} '
                    f'skip={counts["skip"]}',
                    flush=True,
                )

            # gentle rate limit so we don't get blocked
            time.sleep(0.4)

    # cleanup zip dir if empty
    try:
        zip_dir.rmdir()
    except OSError:
        pass

    print()
    print('=' * 50)
    print('DOWNLOAD COMPLETE')
    print(f"  Downloaded: {counts['ok']}")
    print(f"  Already present: {counts['skip']}")
    print(f"  Missing on MalwareBazaar: {counts['missing']}")
    print(f"  Other errors: {counts['error']}")
    print(f"  Log: {log_path}")
    print(f"  Files: {extract_dir}")


if __name__ == '__main__':
    main()
