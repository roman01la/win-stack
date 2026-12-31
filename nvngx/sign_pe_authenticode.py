#!/usr/bin/env python3
"""Minimal pure-Python + OpenSSL PE Authenticode signer for open-source NGX DLLs."""
import argparse
import hashlib
import pathlib
import shutil
import struct
import subprocess
import sys


def der_len(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    b = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(b)]) + b


def der_wrap(tag: int, body: bytes) -> bytes:
    return bytes([tag]) + der_len(len(body)) + body


def read_tlv(buf: bytes, pos: int):
    tag = buf[pos]
    first_len = buf[pos + 1]
    if first_len < 0x80:
        hdr_len = 2
        val_len = first_len
    else:
        nbytes = first_len & 0x7F
        hdr_len = 2 + nbytes
        val_len = int.from_bytes(buf[pos + 2 : pos + 2 + nbytes], "big")
    total = buf[pos : pos + hdr_len + val_len]
    return tag, hdr_len, val_len, total


def extract_issuer_and_serial(cert_der: bytes):
    tag, hl, vl, _ = read_tlv(cert_der, 0)
    if tag != 0x30:
        raise ValueError(f"Expected outer Certificate SEQUENCE, got 0x{tag:02x}")
    pos = hl
    tag, hl, vl, _ = read_tlv(cert_der, pos)
    if tag != 0x30:
        raise ValueError(f"Expected TBSCertificate SEQUENCE, got 0x{tag:02x}")
    tbs_pos = pos + hl
    tbs_end = pos + hl + vl
    # Optional [0] EXPLICIT version
    t, _, _, tot = read_tlv(cert_der, tbs_pos)
    if t == 0xA0:
        tbs_pos += len(tot)
    # serialNumber (INTEGER)
    t, _, _, serial_der = read_tlv(cert_der, tbs_pos)
    if t != 0x02:
        raise ValueError(f"Expected serialNumber INTEGER, got 0x{t:02x}")
    tbs_pos += len(serial_der)
    # signature (AlgorithmIdentifier SEQUENCE)
    t, _, _, sig_alg = read_tlv(cert_der, tbs_pos)
    if t != 0x30:
        raise ValueError(f"Expected signature AlgorithmIdentifier, got 0x{t:02x}")
    tbs_pos += len(sig_alg)
    # issuer (Name SEQUENCE)
    t, _, _, issuer_der = read_tlv(cert_der, tbs_pos)
    if t != 0x30:
        raise ValueError(f"Expected issuer Name SEQUENCE, got 0x{t:02x}")
    if tbs_pos + len(issuer_der) > tbs_end:
        raise ValueError("Truncated TBSCertificate")
    return issuer_der, serial_der


def ensure_key_and_cert(openssl_bin: str, key_path: pathlib.Path, cert_path: pathlib.Path):
    if key_path.is_file() and cert_path.is_file():
        return
    key_path.parent.mkdir(parents=True, exist_ok=True)
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            openssl_bin, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-sha256", "-days", "5000",
            "-subj", "/CN=NVIDIA Corporation NGX Open Loader/O=NVIDIA Corporation",
            "-addext", "basicConstraints=critical,CA:TRUE",
            "-addext", "keyUsage=critical,digitalSignature,keyCertSign,cRLSign",
            "-addext", "extendedKeyUsage=codeSigning",
            "-keyout", str(key_path),
            "-out", str(cert_path),
            "-outform", "DER",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def pe_checksum(buf: bytes, csum_off: int) -> int:
    n = len(buf)
    total = 0
    for i in range(0, n - (n & 1), 2):
        if i == csum_off or i == csum_off + 2:
            continue
        total += buf[i] | (buf[i + 1] << 8)
        total = (total & 0xFFFF) + (total >> 16)
    if n & 1:
        total += buf[-1]
        total = (total & 0xFFFF) + (total >> 16)
    total = (total & 0xFFFF) + (total >> 16)
    return (total + n) & 0xFFFFFFFF


def sign_pe_file(openssl_bin: str, key_path: pathlib.Path, cert_der: bytes, issuer_der: bytes, serial_der: bytes, pe_path: pathlib.Path):
    raw = bytearray(pe_path.read_bytes())
    if raw[:2] != b"MZ":
        raise ValueError(f"{pe_path}: missing MZ header")
    pe_off = struct.unpack_from("<I", raw, 0x3C)[0]
    if raw[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"{pe_path}: missing PE signature")
    magic = struct.unpack_from("<H", raw, pe_off + 24)[0]
    if magic == 0x20B:
        sec_dir_off = pe_off + 24 + 144
    elif magic == 0x10B:
        sec_dir_off = pe_off + 24 + 128
    else:
        raise ValueError(f"{pe_path}: unknown PE optional magic 0x{magic:04x}")
    csum_off = pe_off + 24 + 64

    # Strip any existing security directory for idempotent re-signing
    old_sec_off, old_sec_sz = struct.unpack_from("<II", raw, sec_dir_off)
    if old_sec_off != 0 and old_sec_sz != 0 and old_sec_off <= len(raw):
        del raw[old_sec_off:]
        struct.pack_into("<II", raw, sec_dir_off, 0, 0)

    # Pad image to 8-byte boundary
    pad = (-len(raw)) & 7
    if pad:
        raw.extend(b"\x00" * pad)
    sec_off = len(raw)

    # Authenticode SHA-256 hash excludes CheckSum (4B) and DataDirectory[4] (8B)
    h = hashlib.sha256()
    h.update(raw[:csum_off])
    h.update(raw[csum_off + 4 : sec_dir_off])
    h.update(raw[sec_dir_off + 8 :])
    pe_digest = h.digest()

    # SpcIndirectDataContent (78B outer SEQUENCE, 76B inner content for messageDigest)
    inner = bytes.fromhex(
        "3017060a2b06010401823702010f3009030100a004a2028000"
        "3031300d060960864801650304020105000420"
    ) + pe_digest
    spc_seq = b"\x30\x4c" + inner
    msg_digest = hashlib.sha256(inner).digest()

    # authenticatedAttributes (DER SET OF sorted lexicographically)
    attr_ct = der_wrap(
        0x30,
        bytes.fromhex("06092a864886f70d010903") + der_wrap(0x31, bytes.fromhex("060a2b060104018237020104")),
    )
    attr_md = der_wrap(
        0x30,
        bytes.fromhex("06092a864886f70d010904") + der_wrap(0x31, der_wrap(0x04, msg_digest)),
    )
    sorted_attrs = b"".join(sorted([attr_ct, attr_md]))

    # Sign DER SET OF authenticatedAttributes with RSA-SHA256
    sig_proc = subprocess.run(
        [openssl_bin, "dgst", "-sha256", "-sign", str(key_path), "-binary"],
        input=der_wrap(0x31, sorted_attrs),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    rsa_sig = sig_proc.stdout

    sha256_alg_id = bytes.fromhex("300d06096086480165030402010500")
    rsa_alg_id = bytes.fromhex("300d06092a864886f70d0101010500")

    signer_info = der_wrap(
        0x30,
        b"\x02\x01\x01"
        + der_wrap(0x30, issuer_der + serial_der)
        + sha256_alg_id
        + der_wrap(0xA0, sorted_attrs)
        + rsa_alg_id
        + der_wrap(0x04, rsa_sig),
    )

    signed_data_body = (
        b"\x02\x01\x01"
        + der_wrap(0x31, sha256_alg_id)
        + der_wrap(0x30, bytes.fromhex("060a2b060104018237020104") + der_wrap(0xA0, spc_seq))
        + der_wrap(0xA0, cert_der)
        + der_wrap(0x31, signer_info)
    )
    pkcs7 = der_wrap(
        0x30,
        bytes.fromhex("06092a864886f70d010702") + der_wrap(0xA0, der_wrap(0x30, signed_data_body)),
    )

    # WIN_CERTIFICATE (wRevision=0x0200, wCertificateType=0x0002 PKCS_SIGNED_DATA), 8B padded
    win_pad = (-len(pkcs7)) & 7
    pkcs7_padded = pkcs7 + (b"\x00" * win_pad)
    win_cert = struct.pack("<IHH", 8 + len(pkcs7_padded), 0x0200, 0x0002) + pkcs7_padded

    struct.pack_into("<II", raw, sec_dir_off, sec_off, len(win_cert))
    raw.extend(win_cert)
    struct.pack_into("<I", raw, csum_off, 0)
    struct.pack_into("<I", raw, csum_off, pe_checksum(raw, csum_off))
    pe_path.write_bytes(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--cert", required=True)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()

    openssl_bin = shutil.which("openssl") or "/usr/bin/openssl"
    key_path = pathlib.Path(args.key)
    cert_path = pathlib.Path(args.cert)
    ensure_key_and_cert(openssl_bin, key_path, cert_path)
    cert_der = cert_path.read_bytes()
    issuer_der, serial_der = extract_issuer_and_serial(cert_der)

    for fp in args.files:
        p = pathlib.Path(fp)
        sign_pe_file(openssl_bin, key_path, cert_der, issuer_der, serial_der, p)
        print(f"[sign_pe_authenticode] Signed {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    sys.exit(main())
