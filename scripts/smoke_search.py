"""Smoke test for PatchDiff search endpoint (Vercel serverless function or Flask dev_server).

Usage:
    python scripts/smoke_search.py [URL] [--previous-tag TAG]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


def resolve_search_url(target: str) -> str:
    target = target.rstrip("/")
    if target.endswith(("/search", "/api/search")):
        return target

    # Probe /search first, fallback to /api/search if 404
    probe_url = f"{target}/search"
    try:
        r = requests.get(f"{probe_url}?q=ping", timeout=5)
        if r.status_code != 404:
            return probe_url
    except Exception:  # noqa: BLE001, S110
        pass
    return f"{target}/api/search"


def run_cold_start_probe(search_url: str) -> dict:
    params = {"q": "recoil", "mode": "hybrid"}
    print(f"[*] Probing {search_url} (cold start check, timeout 30s)...")

    for attempt in range(1, 3):
        try:
            t0 = time.perf_counter()
            resp = requests.get(search_url, params=params, timeout=30)
            elapsed = time.perf_counter() - t0
            print(f"    Attempt {attempt}: HTTP {resp.status_code} in {elapsed:.2f}s")

            if resp.status_code == 200:
                data = resp.json()
                results = data.get("results", [])
                if len(results) > 0:
                    print(f"[+] Probe passed: {len(results)} results returned.")
                    return data
                raise ValueError(f"Received 200 but results list is empty: {data}")
            elif attempt == 1 and resp.status_code in (502, 503, 504):
                print(f"    Cold start retry following status {resp.status_code}...")
                time.sleep(2)
                continue
            else:
                resp.raise_for_status()
        except Exception as e:
            if attempt == 1:
                print(f"    Attempt 1 failed ({e}), retrying once...")
                time.sleep(2)
                continue
            raise


def run_burst_test(search_url: str, count: int = 25) -> list:
    print(f"[*] Sending {count} rapid requests to {search_url}...")
    statuses = []

    def _fetch(i):
        try:
            r = requests.get(search_url, params={"q": "recoil", "mode": "hybrid", "k": "3"}, timeout=15)
            return r.status_code
        except Exception as e:  # noqa: BLE001
            return f"ERR: {e}"

    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(_fetch, i) for i in range(count)]
        for f in as_completed(futures):
            statuses.append(f.result())

    print(f"    Statuses received: {statuses}")
    server_errors = [s for s in statuses if isinstance(s, int) and s >= 500]
    if server_errors:
        raise RuntimeError(f"Encountered {len(server_errors)} 5xx errors during burst: {server_errors}")

    rate_limited = sum(1 for s in statuses if s == 429)
    successes = sum(1 for s in statuses if s == 200)
    print(f"[+] Burst test passed: {successes} succeeded (200), {rate_limited} throttled (429), 0 server errors (5xx).")
    return statuses


def main():
    parser = argparse.ArgumentParser(description="PatchDiff Search Smoke Test")
    parser.add_argument("url", nargs="?", default=os.getenv("SEARCH_API_URL", "http://localhost:5000/api/search"),
                        help="Search API URL to probe")
    parser.add_argument("--previous-tag", default=os.getenv("PREVIOUS_IMAGE_TAG", ""),
                        help="Previous image tag for rollback guidance on failure")
    args = parser.parse_args()

    search_url = resolve_search_url(args.url)
    print(f"Starting smoke test against: {search_url}")

    try:
        run_cold_start_probe(search_url)
        run_burst_test(search_url, count=25)
        print("[+] ALL SMOKE TESTS PASSED.")
        sys.exit(0)
    except Exception as e:  # noqa: BLE001
        print(f"\n[!] SMOKE TEST FAILED: {e}", file=sys.stderr)
        prev_tag = args.previous_tag
        if prev_tag:
            print(f"[!] Previous deployed image tag: {prev_tag}", file=sys.stderr)
            print("[!] Manual rollback recommended: redeploy the previous image tag.", file=sys.stderr)
        else:
            print("[!] Note: PREVIOUS_IMAGE_TAG not set.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
