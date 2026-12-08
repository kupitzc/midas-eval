#!/usr/bin/env python3
"""Fetch DAIRA-20 Phase 3 / Cannon 3 datasets (Bucket A: Q7, Q8, Q9, U9; Bucket B: U8, U6).

Writes raw data strictly inside `.gitignore`d `data/raw/daira20/` and emits:
- `data/raw/daira20/cannon3_manifest.json` (gitignored local manifest)
- `docs/daira20_results/cannon3_snapshot_receipts.json` (committed SHA-256 & query provenance)
- `docs/daira20_results/u8_snapshot_receipt.json` (committed Bucket B U8 Socrata snapshot receipt)
- `docs/daira20_results/u6_snapshot_receipt.json` (committed Bucket B U6 Socrata snapshot receipt)

NEVER invoke this script until the pre-data `v0.2` contract commit is frozen and pushed.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = REPO_ROOT / "data" / "raw" / "daira20"
RESULTS_DIR = REPO_ROOT / "docs" / "daira20_results"

USER_AGENT = "midas-eval-daira20/0.2.0"

BUCKET_A_SPECS: list[dict[str, str]] = [
    {
        "domain": "Q7",
        "rel_path": "Q7_ai4i/ai4i2020.csv",
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv",
        "pin": "uci:00601:ai4i2020.csv",
    },
    {
        "domain": "Q8",
        "rel_path": "Q8_rain/weatherAUS.csv",
        "url": (
            "https://raw.githubusercontent.com/tjkyner/australian-rain-prediction/"
            "4da78b87fb67d441ecd6e847b68bc768e00c852c/weatherAUS.csv"
        ),
        "pin": "git:tjkyner/australian-rain-prediction@4da78b87fb67d441ecd6e847b68bc768e00c852c:weatherAUS.csv",
    },
    {
        "domain": "Q9",
        "rel_path": "Q9_credit/default_of_credit_card_clients.zip",
        "extract_member": "default of credit card clients.xls",
        "extracted_rel_path": "Q9_credit/default of credit card clients.xls",
        "url": "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
        "pin": "uci:350:default+of+credit+card+clients.zip::default of credit card clients.xls",
    },
    {
        "domain": "U9",
        "rel_path": "U9_compas/compas-scores-two-years.csv",
        "url": (
            "https://raw.githubusercontent.com/propublica/compas-analysis/"
            "c062fbb5fa84f6c99d82f432c46b405f3a0ca5ec/compas-scores-two-years.csv"
        ),
        "pin": "git:propublica/compas-analysis@c062fbb5fa84f6c99d82f432c46b405f3a0ca5ec:compas-scores-two-years.csv",
    },
]

U8_ENDPOINT = "https://data.cityofnewyork.us/resource/43nn-pn8j.csv"
U8_SELECT = "camis,boro,cuisine_description,inspection_date,inspection_type,grade,violation_code,score,grade_date,record_date"
U8_WHERE = "inspection_date >= '2024-01-01T00:00:00' AND inspection_date < '2026-01-01T00:00:00'"
U8_ORDER = "camis,inspection_date,inspection_type,violation_code,:id"

U6_ENDPOINT = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
U6_SELECT = "unique_key,created_date,closed_date,agency,complaint_type,borough,status"
U6_ORDER = "unique_key"
U6_MONTH_BOUNDS: tuple[tuple[str, str], ...] = (
    ("2025-01-01T00:00:00", "2025-02-01T00:00:00"),
    ("2025-02-01T00:00:00", "2025-03-01T00:00:00"),
    ("2025-03-01T00:00:00", "2025-04-01T00:00:00"),
    ("2025-04-01T00:00:00", "2025-05-01T00:00:00"),
    ("2025-05-01T00:00:00", "2025-06-01T00:00:00"),
    ("2025-06-01T00:00:00", "2025-07-01T00:00:00"),
    ("2025-07-01T00:00:00", "2025-08-01T00:00:00"),
    ("2025-08-01T00:00:00", "2025-09-01T00:00:00"),
    ("2025-09-01T00:00:00", "2025-10-01T00:00:00"),
    ("2025-10-01T00:00:00", "2025-11-01T00:00:00"),
    ("2025-11-01T00:00:00", "2025-12-01T00:00:00"),
    ("2025-12-01T00:00:00", "2026-01-01T00:00:00"),
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get_bytes(url: str, *, retries: int = 6, timeout: int = 60) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                return raw
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in {429, 500, 502, 503, 504}:
                raise
            wait_s = min(30.0, 2.0 * (2**attempt))
            print(f"  [retry {attempt + 1}/{retries}] {exc} -> sleeping {wait_s:.1f}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"HTTP fetch failed after {retries} retries for {url}: {last_err}")


def u6_sha256_keep(unique_key: str) -> bool:
    """Frozen deterministic cryptographic 1% subsample rule for U6 NYC 311."""
    digest_int = int(hashlib.sha256(str(unique_key).strip().encode("utf-8")).hexdigest()[:8], 16)
    return (digest_int % 100) == 0


def fetch_bucket_a(domains: set[str], *, force: bool = False) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for spec in BUCKET_A_SPECS:
        did = spec["domain"]
        if did not in domains:
            continue
        dest = RAW_ROOT / spec["rel_path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        t_start = _utc_now()
        if force or not dest.is_file():
            print(f"[{did}] Downloading {spec['url']} -> {dest.relative_to(REPO_ROOT)}", flush=True)
            data = _http_get_bytes(spec["url"], timeout=120)
            dest.write_bytes(data)
        else:
            print(f"[{did}] Reusing existing local file {dest.relative_to(REPO_ROOT)}", flush=True)
        t_end = _utc_now()

        rec: dict[str, Any] = {
            "domain": did,
            "rel_path": spec["rel_path"],
            "url": spec["url"],
            "pin": spec["pin"],
            "bytes": dest.stat().st_size,
            "sha256": _sha256_file(dest),
            "retrieved_started_utc": t_start,
            "retrieved_completed_utc": t_end,
        }
        if "extract_member" in spec:
            ext_dest = RAW_ROOT / spec["extracted_rel_path"]
            if force or not ext_dest.is_file():
                with zipfile.ZipFile(dest, "r") as zf:
                    member = spec["extract_member"]
                    if member not in zf.namelist():
                        matches = [m for m in zf.namelist() if m.lower().endswith(".xls")]
                        if not matches:
                            raise RuntimeError(f"No .xls file inside {dest}: {zf.namelist()}")
                        member = matches[0]
                    ext_dest.write_bytes(zf.read(member))
            rec["extracted_rel_path"] = spec["extracted_rel_path"]
            rec["extracted_bytes"] = ext_dest.stat().st_size
            rec["extracted_sha256"] = _sha256_file(ext_dest)
        records.append(rec)
    return records


def fetch_u8_snapshot(*, page_size: int = 50_000, force: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    dest = RAW_ROOT / "U8_restaurants" / "dohmh_43nn_pn8j_2024_2025.csv"
    rcpt_path = RESULTS_DIR / "u8_snapshot_receipt.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not force and dest.is_file() and rcpt_path.is_file():
        print(f"[U8] Reusing existing snapshot {dest.relative_to(REPO_ROOT)}", flush=True)
        rcpt = json.loads(rcpt_path.read_text(encoding="utf-8"))
        return rcpt, {
            "domain": "U8",
            "rel_path": "U8_restaurants/dohmh_43nn_pn8j_2024_2025.csv",
            "url": U8_ENDPOINT,
            "pin": f"socrata:nyc:43nn-pn8j:sha256={rcpt['sha256']}",
            "bytes": rcpt["bytes"],
            "sha256": rcpt["sha256"],
        }

    t_start = _utc_now()
    offset = 0
    total_rows = 0
    header: list[str] | None = None
    pages_fetched = 0
    unique_insp_keys: set[tuple[str, str, str]] = set()
    print("[U8] Streaming paginated Socrata snapshot 43nn-pn8j (2024-01-01..2025-12-31)...", flush=True)

    tmp_dest = dest.with_suffix(".csv.tmp")
    with tmp_dest.open("w", encoding="utf-8", newline="") as out_f:
        writer: Any = None
        while True:
            params = {
                "$select": U8_SELECT,
                "$where": U8_WHERE,
                "$order": U8_ORDER,
                "$limit": str(page_size),
                "$offset": str(offset),
            }
            url = f"{U8_ENDPOINT}?{urllib.parse.urlencode(params)}"
            raw_bytes = _http_get_bytes(url, timeout=90)
            text = raw_bytes.decode("utf-8-sig")
            reader = csv.reader(io.StringIO(text))
            page_header = next(reader, None)
            if page_header is None:
                break
            if header is None:
                header = page_header
                writer = csv.writer(out_f)
                writer.writerow(header)
            page_rows = 0
            idx_c = header.index("camis")
            idx_d = header.index("inspection_date")
            idx_t = header.index("inspection_type")
            for row in reader:
                if not row:
                    continue
                writer.writerow(row)
                unique_insp_keys.add((row[idx_c], row[idx_d][:10], row[idx_t]))
                page_rows += 1
            total_rows += page_rows
            pages_fetched += 1
            print(f"  [U8 page {pages_fetched}] offset={offset} rows={page_rows} total={total_rows}", flush=True)
            if page_rows < page_size:
                break
            offset += page_size
            time.sleep(0.35)

    tmp_dest.replace(dest)
    t_end = _utc_now()
    digest = _sha256_file(dest)
    rcpt = {
        "domain": "U8",
        "dataset_view_id": "43nn-pn8j",
        "endpoint": U8_ENDPOINT,
        "soql_select": U8_SELECT,
        "soql_where": U8_WHERE,
        "soql_order": U8_ORDER,
        "page_size": page_size,
        "pages_fetched": pages_fetched,
        "retrieved_started_utc": t_start,
        "retrieved_completed_utc": t_end,
        "schema_columns": header or [],
        "raw_violation_rows": total_rows,
        "unique_inspection_keys_raw": len(unique_insp_keys),
        "bytes": dest.stat().st_size,
        "sha256": digest,
        "local_rel_path": "data/raw/daira20/U8_restaurants/dohmh_43nn_pn8j_2024_2025.csv",
    }
    rcpt_path.write_text(json.dumps(rcpt, indent=2) + "\n", encoding="utf-8")
    manifest_rec = {
        "domain": "U8",
        "rel_path": "U8_restaurants/dohmh_43nn_pn8j_2024_2025.csv",
        "url": U8_ENDPOINT,
        "pin": f"socrata:nyc:43nn-pn8j:sha256={digest}",
        "bytes": rcpt["bytes"],
        "sha256": digest,
    }
    return rcpt, manifest_rec


def fetch_u6_snapshot(*, page_size: int = 50_000, force: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    dest = RAW_ROOT / "U6_311" / "nyc311_erm2_nwe9_2025_1pct.csv"
    rcpt_path = RESULTS_DIR / "u6_snapshot_receipt.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not force and dest.is_file() and rcpt_path.is_file():
        print(f"[U6] Reusing existing snapshot {dest.relative_to(REPO_ROOT)}", flush=True)
        rcpt = json.loads(rcpt_path.read_text(encoding="utf-8"))
        return rcpt, {
            "domain": "U6",
            "rel_path": "U6_311/nyc311_erm2_nwe9_2025_1pct.csv",
            "url": U6_ENDPOINT,
            "pin": f"socrata:nyc:erm2-nwe9:sha256={rcpt['sha256']}",
            "bytes": rcpt["bytes"],
            "sha256": rcpt["sha256"],
        }

    t_start = _utc_now()
    header: list[str] | None = None
    total_scanned = 0
    total_kept = 0
    pages_fetched = 0
    seen_keys: set[str] = set()
    dup_keys = 0
    month_stats: list[dict[str, Any]] = []
    print("[U6] Streaming 2025 NYC 311 (erm2-nwe9) month-by-month with deterministic 1% SHA-256 filter...", flush=True)

    tmp_dest = dest.with_suffix(".csv.tmp")
    with tmp_dest.open("w", encoding="utf-8", newline="") as out_f:
        writer: Any = None
        for m_start, m_end in U6_MONTH_BOUNDS:
            offset = 0
            m_scanned = 0
            m_kept = 0
            where_clause = f"created_date >= '{m_start}' AND created_date < '{m_end}'"
            while True:
                params = {
                    "$select": U6_SELECT,
                    "$where": where_clause,
                    "$order": U6_ORDER,
                    "$limit": str(page_size),
                    "$offset": str(offset),
                }
                url = f"{U6_ENDPOINT}?{urllib.parse.urlencode(params)}"
                raw_bytes = _http_get_bytes(url, timeout=120)
                text = raw_bytes.decode("utf-8-sig")
                reader = csv.reader(io.StringIO(text))
                page_header = next(reader, None)
                if page_header is None:
                    break
                if header is None:
                    header = page_header
                    writer = csv.writer(out_f)
                    writer.writerow(header)
                idx_uk = header.index("unique_key")
                page_rows = 0
                for row in reader:
                    if not row:
                        continue
                    page_rows += 1
                    uk = row[idx_uk].strip()
                    if u6_sha256_keep(uk):
                        if uk in seen_keys:
                            dup_keys += 1
                        else:
                            seen_keys.add(uk)
                        writer.writerow(row)
                        m_kept += 1
                m_scanned += page_rows
                pages_fetched += 1
                if page_rows < page_size:
                    break
                offset += page_size
                time.sleep(0.35)
            total_scanned += m_scanned
            total_kept += m_kept
            month_stats.append(
                {"month_start": m_start, "month_end": m_end, "scanned_rows": m_scanned, "kept_1pct_rows": m_kept}
            )
            print(
                f"  [U6 {m_start[:7]}] scanned={m_scanned:,} kept_1pct={m_kept:,} "
                f"(cum scanned={total_scanned:,}, kept={total_kept:,})",
                flush=True,
            )

    tmp_dest.replace(dest)
    t_end = _utc_now()
    digest = _sha256_file(dest)
    rcpt = {
        "domain": "U6",
        "dataset_view_id": "erm2-nwe9",
        "endpoint": U6_ENDPOINT,
        "soql_select": U6_SELECT,
        "soql_window": "created_date >= '2025-01-01T00:00:00' AND created_date < '2026-01-01T00:00:00'",
        "soql_order": U6_ORDER,
        "subsample_rule": "int(sha256(str(unique_key).encode()).hexdigest()[:8], 16) % 100 == 0",
        "page_size": page_size,
        "pages_fetched": pages_fetched,
        "retrieved_started_utc": t_start,
        "retrieved_completed_utc": t_end,
        "schema_columns": header or [],
        "total_2025_rows_scanned": total_scanned,
        "kept_1pct_rows": total_kept,
        "unique_keys_kept": len(seen_keys),
        "duplicate_kept_keys": dup_keys,
        "month_breakdown": month_stats,
        "bytes": dest.stat().st_size,
        "sha256": digest,
        "local_rel_path": "data/raw/daira20/U6_311/nyc311_erm2_nwe9_2025_1pct.csv",
    }
    rcpt_path.write_text(json.dumps(rcpt, indent=2) + "\n", encoding="utf-8")
    manifest_rec = {
        "domain": "U6",
        "rel_path": "U6_311/nyc311_erm2_nwe9_2025_1pct.csv",
        "url": U6_ENDPOINT,
        "pin": f"socrata:nyc:erm2-nwe9:sha256={digest}",
        "bytes": rcpt["bytes"],
        "sha256": digest,
    }
    return rcpt, manifest_rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch DAIRA-20 Phase 3 / Cannon 3 datasets.")
    parser.add_argument(
        "--domains",
        nargs="+",
        default=["Q7", "Q8", "Q9", "U9", "U8", "U6"],
        choices=["Q7", "Q8", "Q9", "U9", "U8", "U6"],
        help="Subset of domains to fetch.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing local files.")
    args = parser.parse_args()
    want = set(args.domains)

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_path = RAW_ROOT / "cannon3_manifest.json"
    receipts_path = RESULTS_DIR / "cannon3_snapshot_receipts.json"
    existing_manifest: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        for rec in json.loads(manifest_path.read_text(encoding="utf-8")):
            existing_manifest[str(rec["domain"])] = rec

    for rec in fetch_bucket_a(want, force=args.force):
        existing_manifest[rec["domain"]] = rec

    if "U8" in want:
        _, rec_u8 = fetch_u8_snapshot(force=args.force)
        existing_manifest["U8"] = rec_u8

    if "U6" in want:
        _, rec_u6 = fetch_u6_snapshot(force=args.force)
        existing_manifest["U6"] = rec_u6

    ordered = [existing_manifest[d] for d in ("Q7", "Q8", "Q9", "U9", "U8", "U6") if d in existing_manifest]
    manifest_path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    receipts_path.write_text(
        json.dumps(
            {
                "updated_utc": _utc_now(),
                "datasets": ordered,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {len(ordered)} Phase 3 dataset receipts -> {receipts_path}", flush=True)


if __name__ == "__main__":
    main()
