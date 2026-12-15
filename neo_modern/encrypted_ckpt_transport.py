"""Cryptographically authenticated zero-leak checkpoint transport (`AES-256-CTR + HMAC-SHA256`).

Guarantees:
  1. Zero plaintext leakage on public scratch repos: the entire serialized `resume_state.pt`
     byte stream is encrypted via `OpenSSL AES-256-CTR` under a per-checkpoint random 256-bit key
     and 128-bit IV, then authenticated via `HMAC-SHA256` (Encrypt-then-MAC) under an independent
     256-bit MAC key.
  2. Unlinkable random public filenames: `blobs/<random_128bit_hex>.bin` (zero link to `run_id`,
     hyperparameters, rank, optimizer groups, or step).
  3. Keys, `run_id`, and byte-only `sha256` live EXCLUSIVELY in Private HF (`private=True` verified)
     or an injected test storage backend.
  4. Strict Authenticate-Before-Decrypt-Before-Deserialize: `torch.load` is NEVER invoked unless
     both the ciphertext SHA-256 and constant-time `hmac.compare_digest` pass first!
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import os
import secrets
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

MAGIC_HEADER = b"NEOCKPT1"  # 8-byte header + 16-byte IV + ciphertext + 32-byte HMAC-SHA256


def compute_bytes_sha256(path: str | Path) -> str:
    """Pure byte-content SHA-256 (independent of filename or directory)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encrypt_file_aes256_etm(
    plaintext_path: str | Path,
    ciphertext_out_path: str | Path,
    *,
    enc_key_hex: Optional[str] = None,
    mac_key_hex: Optional[str] = None,
    iv_hex: Optional[str] = None,
) -> Dict[str, Any]:
    """Encrypt `plaintext_path` with `OpenSSL AES-256-CTR` + `HMAC-SHA256` (Encrypt-then-MAC)."""
    pt_p = Path(plaintext_path)
    ct_p = Path(ciphertext_out_path)
    if not pt_p.is_file() or pt_p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty plaintext checkpoint: {pt_p}")

    ek = enc_key_hex or secrets.token_hex(32)
    mk = mac_key_hex or secrets.token_hex(32)
    iv = iv_hex or secrets.token_hex(16)
    if len(bytes.fromhex(ek)) != 32 or len(bytes.fromhex(mk)) != 32 or len(bytes.fromhex(iv)) != 16:
        raise ValueError("Invalid AES-256-CTR / HMAC-SHA256 key or IV length.")

    plaintext_sha256 = compute_bytes_sha256(pt_p)
    raw_ct_tmp = ct_p.with_suffix(".rawct.tmp")
    final_tmp = ct_p.with_suffix(".etm.tmp")
    try:
        subprocess.run(
            [
                "openssl",
                "enc",
                "-aes-256-ctr",
                "-K",
                ek,
                "-iv",
                iv,
                "-in",
                str(pt_p),
                "-out",
                str(raw_ct_tmp),
            ],
            check=True,
            capture_output=True,
        )
        mac = hmac.new(bytes.fromhex(mk), digestmod=hashlib.sha256)
        iv_bytes = bytes.fromhex(iv)
        with open(final_tmp, "wb") as out_f:
            out_f.write(MAGIC_HEADER)
            out_f.write(iv_bytes)
            mac.update(MAGIC_HEADER)
            mac.update(iv_bytes)
            with open(raw_ct_tmp, "rb") as in_f:
                for chunk in iter(lambda: in_f.read(1 << 20), b""):
                    out_f.write(chunk)
                    mac.update(chunk)
            tag = mac.digest()
            out_f.write(tag)
        os.replace(str(final_tmp), str(ct_p))
    finally:
        raw_ct_tmp.unlink(missing_ok=True)
        final_tmp.unlink(missing_ok=True)

    return {
        "enc_key_hex": ek,
        "mac_key_hex": mk,
        "iv_hex": iv,
        "ciphertext_sha256": compute_bytes_sha256(ct_p),
        "plaintext_sha256": plaintext_sha256,
        "ciphertext_bytes": ct_p.stat().st_size,
    }


def decrypt_and_verify_file_aes256_etm(
    ciphertext_path: str | Path,
    plaintext_out_path: str | Path,
    *,
    enc_key_hex: str,
    mac_key_hex: str,
    expected_ciphertext_sha256: str,
    expected_plaintext_sha256: str,
) -> Path:
    """Verify byte SHA-256 + constant-time HMAC-SHA256 BEFORE decrypting; verify plaintext SHA-256 atomically."""
    ct_p = Path(ciphertext_path)
    pt_p = Path(plaintext_out_path)
    if not expected_ciphertext_sha256 or not expected_plaintext_sha256:
        raise ValueError("Both expected_ciphertext_sha256 and expected_plaintext_sha256 are mandatory.")
    if not ct_p.is_file() or ct_p.stat().st_size <= len(MAGIC_HEADER) + 16 + 32:
        raise ValueError(f"Ciphertext file {ct_p} is missing or truncated.")

    got_ct_sha = compute_bytes_sha256(ct_p)
    if not hmac.compare_digest(got_ct_sha, expected_ciphertext_sha256):
        raise ValueError(f"Ciphertext SHA-256 mismatch: {got_ct_sha} != {expected_ciphertext_sha256}")

    total_len = ct_p.stat().st_size
    body_len = total_len - 32
    mac = hmac.new(bytes.fromhex(mac_key_hex), digestmod=hashlib.sha256)
    with open(ct_p, "rb") as fh:
        hdr = fh.read(len(MAGIC_HEADER))
        if hdr != MAGIC_HEADER:
            raise ValueError("Invalid encrypted checkpoint magic header.")
        iv_bytes = fh.read(16)
        mac.update(hdr)
        mac.update(iv_bytes)
        rem = body_len - len(MAGIC_HEADER) - 16
        while rem > 0:
            chunk = fh.read(min(1 << 20, rem))
            if not chunk:
                raise ValueError("Unexpected EOF while verifying ciphertext HMAC.")
            mac.update(chunk)
            rem -= len(chunk)
        stored_tag = fh.read(32)

    if not hmac.compare_digest(mac.digest(), stored_tag):
        raise ValueError("HMAC-SHA256 authentication failed; refusing to decrypt or deserialize untrusted blob!")

    raw_ct_tmp = pt_p.with_suffix(".rawct_dec.tmp")
    pt_tmp = pt_p.with_suffix(".pt_dec.tmp")
    try:
        with open(ct_p, "rb") as src_f, open(raw_ct_tmp, "wb") as dst_f:
            src_f.seek(len(MAGIC_HEADER) + 16)
            rem = body_len - len(MAGIC_HEADER) - 16
            while rem > 0:
                chunk = src_f.read(min(1 << 20, rem))
                dst_f.write(chunk)
                rem -= len(chunk)

        subprocess.run(
            [
                "openssl",
                "enc",
                "-d",
                "-aes-256-ctr",
                "-K",
                enc_key_hex,
                "-iv",
                iv_bytes.hex(),
                "-in",
                str(raw_ct_tmp),
                "-out",
                str(pt_tmp),
            ],
            check=True,
            capture_output=True,
        )
        got_pt_sha = compute_bytes_sha256(pt_tmp)
        if not hmac.compare_digest(got_pt_sha, expected_plaintext_sha256):
            raise ValueError(f"Decrypted plaintext SHA-256 mismatch: {got_pt_sha} != {expected_plaintext_sha256}")
        pt_p.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(pt_tmp), str(pt_p))
        return pt_p
    finally:
        raw_ct_tmp.unlink(missing_ok=True)
        pt_tmp.unlink(missing_ok=True)


class LocalDirPublicScratchTransport:
    """Injectable local filesystem transport for offline unit testing of 100-step encrypted checkpoint round-trips."""

    def __init__(self, public_root: Path, private_root: Path) -> None:
        self.public_root = Path(public_root)
        self.private_root = Path(private_root)
        self.public_root.mkdir(parents=True, exist_ok=True)
        self.private_root.mkdir(parents=True, exist_ok=True)

    def upload_public_blob(self, local_path: Path, blob_rel_path: str) -> bool:
        dst = self.public_root / blob_rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(local_path), str(dst))
        return True

    def download_public_blob(self, blob_rel_path: str, local_out: Path) -> bool:
        src = self.public_root / blob_rel_path
        if not src.is_file():
            return False
        local_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(local_out))
        return True

    def delete_public_blob(self, blob_rel_path: str) -> bool:
        (self.public_root / blob_rel_path).unlink(missing_ok=True)
        return True

    def private_index_exists(self, rel_path: str) -> bool:
        return (self.private_root / rel_path).exists()

    def write_private_index(self, rel_path: str, payload: Dict[str, Any]) -> bool:
        raw_new_step = payload.get("step") if isinstance(payload, dict) else None
        if type(raw_new_step) is not int or raw_new_step <= 0:
            raise ValueError(f"write_private_index requires positive int step, got {raw_new_step!r}")
        dst = self.private_root / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        lock_p = dst.parent / f".{dst.name}.cas.lock"
        with open(lock_p, "a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                if dst.exists():
                    cur_obj = json.loads(dst.read_text(encoding="utf-8"))
                    if not isinstance(cur_obj, dict) or cur_obj.get("scheme") != "AES-256-CTR+HMAC-SHA256":
                        raise RuntimeError(f"Existing private checkpoint index {dst} is malformed")
                    cur_step = cur_obj.get("step")
                    if type(cur_step) is not int or cur_step <= 0:
                        raise RuntimeError(f"Existing private checkpoint index {dst} has invalid step={cur_step!r}")
                    if cur_step >= raw_new_step:
                        return False
                tmp = dst.parent / f".{dst.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
                try:
                    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    os.replace(str(tmp), str(dst))
                finally:
                    tmp.unlink(missing_ok=True)
                return True
            finally:
                try:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass

    def read_private_index(self, rel_path: str) -> Optional[Dict[str, Any]]:
        src = self.private_root / rel_path
        if not src.is_file():
            return None
        return json.loads(src.read_text(encoding="utf-8"))

    def delete_private_index(self, rel_path: str) -> bool:
        (self.private_root / rel_path).unlink(missing_ok=True)
        return True
