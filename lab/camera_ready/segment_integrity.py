"""Segment-level integrity verification with injected tampering (camera-ready, Reviewer C #7).

Model of the integrity layer as evaluated:
  * At ingest the platform transcodes once; every output rendition is cut into
    fixed-duration segments (HLS/DASH style).
  * For segment i of rendition r of video v:  h_i = SHA-256(v || r || i || bytes_i)
    Binding the id and index into the hash defeats re-ordering and cross-video replay.
  * Manifest M = (v, r, n, h_1..h_n); its digest is tagged with HMAC-SHA-256 under a
    platform key, and the digest is appended to a hash-chained log
    e_k = SHA-256(e_{k-1} || digest_k).
  * The player verifies each segment against M when it arrives, before decoding.

Threat scenarios are applied to the stored/served copy and the verifier must flag
the upload. Synthetic random bytes stand in for encoded video, since SHA-256 is
indifferent to the payload format.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RANDOM_SEED, RESULTS_DIR  # noqa: E402

KEY = os.urandom(32)


def seg_hash(vid, rend, i, data):
    return hashlib.sha256(f"{vid}|{rend}|{i}|".encode() + data).digest()


def manifest(vid, rend, segs):
    hs = [seg_hash(vid, rend, i, s) for i, s in enumerate(segs)]
    digest = hashlib.sha256(f"{vid}|{rend}|{len(hs)}|".encode() + b"".join(hs)).digest()
    return {"vid": vid, "rend": rend, "hashes": hs, "digest": digest,
            "tag": hmac.new(KEY, digest, hashlib.sha256).digest()}


def verify(m, segs):
    """Return True if the served copy is accepted."""
    digest = hashlib.sha256(f"{m['vid']}|{m['rend']}|{len(m['hashes'])}|".encode() + b"".join(m["hashes"])).digest()
    if digest != m["digest"] or not hmac.compare_digest(hmac.new(KEY, digest, hashlib.sha256).digest(), m["tag"]):
        return False
    if len(segs) != len(m["hashes"]):
        return False
    return all(seg_hash(m["vid"], m["rend"], i, s) == m["hashes"][i] for i, s in enumerate(segs))


def chain(entries):
    e, out = b"\x00" * 32, []
    for d in entries:
        e = hashlib.sha256(e + d).digest()
        out.append(e)
    return out


SCENARIOS = [
    "none (control)",
    "single bit flip in one segment",
    "segment replaced by segment of another video",
    "two segments swapped",
    "segment dropped",
    "segment inserted",
    "manifest hash edited to match tampered segment (no key)",
    "unregistered re-encode of whole rendition",
]


def tamper(kind, segs, other, m, rng):
    segs = list(segs)
    m = dict(m, hashes=list(m["hashes"]))
    i = int(rng.integers(len(segs)))
    if kind == 1:
        b = bytearray(segs[i]); pos = int(rng.integers(len(b))); b[pos] ^= 1 << int(rng.integers(8)); segs[i] = bytes(b)
    elif kind == 2:
        segs[i] = other[i % len(other)]
    elif kind == 3:
        j = (i + 1) % len(segs); segs[i], segs[j] = segs[j], segs[i]
    elif kind == 4:
        segs.pop(i)
    elif kind == 5:
        segs.insert(i, other[0])
    elif kind == 6:
        b = bytearray(segs[i]); b[0] ^= 0xFF; segs[i] = bytes(b)
        m["hashes"][i] = seg_hash(m["vid"], m["rend"], i, segs[i])  # attacker rewrites the hash
    elif kind == 7:
        segs = [hashlib.sha256(s).digest() + s[32:] for s in segs]  # every byte stream changes
    return segs, m


if __name__ == "__main__":
    rng = np.random.default_rng(RANDOM_SEED)
    n_uploads = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    seg_bytes = 16 * 1024          # small payload keeps the 10k-upload sweep fast
    counts = {s: [0, 0] for s in SCENARIOS}  # [rejected, total]
    digests = []
    prev_segs = None
    for u in range(n_uploads):
        n_seg = int(rng.integers(10, 40))
        segs = [rng.bytes(seg_bytes) for _ in range(n_seg)]
        m = manifest(f"v{u}", "720p", segs)
        digests.append(m["digest"])
        other = prev_segs or [rng.bytes(seg_bytes) for _ in range(4)]
        kind = u % len(SCENARIOS)
        served, m2 = tamper(kind, segs, other, m, rng) if kind else (segs, m)
        counts[SCENARIOS[kind]][0] += int(not verify(m2, served))
        counts[SCENARIOS[kind]][1] += 1
        prev_segs = segs

    # Log tampering: rewrite one historical entry and re-check the chain.
    log = chain(digests)
    log_trials, log_detected = 200, 0
    for _ in range(log_trials):
        k = int(rng.integers(len(digests) - 1))
        forged = list(digests); forged[k] = hashlib.sha256(b"forged" + forged[k]).digest()
        log_detected += int(chain(forged)[-1] != log[-1])

    # Per-segment verification cost for a realistic segment (2 s at ~6 Mb/s = 1.5 MB).
    big = os.urandom(1_500_000)
    h = seg_hash("v", "1080p", 0, big)
    t0 = time.perf_counter()
    reps = 200
    for _ in range(reps):
        assert seg_hash("v", "1080p", 0, big) == h
    ms = (time.perf_counter() - t0) / reps * 1000

    res = {
        "n_uploads": n_uploads,
        "scenarios": {k: {"rejected": v[0], "total": v[1],
                          "detection_pct": round(100 * v[0] / v[1], 2)} for k, v in counts.items()},
        "log_rewrite": {"trials": log_trials, "detected": log_detected},
        "verify_ms_per_1p5MB_segment": round(ms, 2),
        "cpu": "4-core laptop CPU, single thread, Python hashlib",
    }
    out = RESULTS_DIR / "camera_ready"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "segment_integrity.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
