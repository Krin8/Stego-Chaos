"""Read only declared CT image files to retrieve existing cloud contents in advance."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src2.utils import labels_closed


def fetch(record):
    path = Path(record['image'])
    if path.suffix != '.png' or path.parent.name != 'images':
        raise ValueError('Only declared image PNG files may be prefetched')
    with path.open('rb') as stream:
        return len(stream.read())


def main():
    with labels_closed():
        records = json.loads((ROOT/'audit/naming/image_records.json').read_text())
        total_bytes = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            pending = [pool.submit(fetch, record) for record in records]
            for done, result in enumerate(as_completed(pending), 1):
                total_bytes += result.result()
                if done % 100 == 0 or done == len(records):
                    print(json.dumps(dict(time_utc=datetime.now(timezone.utc).isoformat(),
                        retrieved=done, total=len(records), bytes_read=total_bytes,
                        labels_read=False)), flush=True)


if __name__ == '__main__':
    main()
