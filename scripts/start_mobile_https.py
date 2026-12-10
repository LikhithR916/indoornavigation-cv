"""Generate a local SAN TLS certificate and launch Streamlit over HTTPS for mobile browsers."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import ipaddress
from pathlib import Path
import socket
import subprocess
import sys

import cv2


def detect_lan_ipv4() -> str:
    """Detect primary outbound Wi-Fi/LAN IPv4 address without sending network traffic."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip:
                return str(ip)
    except OSError:
        pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


def ensure_lan_tls_cert(cert_dir: Path, lan_ip: str, force_regen: bool = False) -> tuple[Path, Path]:
    """Create or reuse a local X.509 certificate covering localhost and `lan_ip`."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "mobile_cert.pem"
    key_path = cert_dir / "mobile_key.pem"
    ip_marker = cert_dir / "lan_ip.txt"

    if (
        not force_regen
        and cert_path.exists()
        and key_path.exists()
        and ip_marker.exists()
        and ip_marker.read_text(encoding="utf-8").strip() == lan_ip
    ):
        return cert_path, key_path

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, lan_ip),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "IndoorNavigation Local Dev"),
        ]
    )
    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        ip_obj = ipaddress.ip_address(lan_ip)
        if lan_ip != "127.0.0.1":
            san_entries.append(x509.IPAddress(ip_obj))
    except ValueError:
        san_entries.append(x509.DNSName(lan_ip))

    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(private_key, hashes.SHA256())
    )

    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    ip_marker.write_text(lan_ip, encoding="utf-8")
    return cert_path, key_path


def print_ascii_qr(url: str) -> None:
    """Print a compact scannable QR code in the terminal for mobile quick-open."""
    try:
        enc = cv2.QRCodeEncoder.create()
        mat = enc.encode(url)
        rows, cols = mat.shape[:2]
        print()
        for r in range(rows):
            line = "".join("██" if int(mat[r, c]) == 0 else "  " for c in range(cols))
            print("  " + line)
        print()
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Start Indoor Navigation over LAN HTTPS for mobile testing.")
    parser.add_argument("--port", type=int, default=8501, help="HTTPS port (default: 8501)")
    parser.add_argument("--ip", type=str, default="", help="Override LAN IPv4 address")
    parser.add_argument("--regen", action="store_true", help="Regenerate local TLS certificate")
    parser.add_argument("--dry-run", action="store_true", help="Generate cert, print URL/QR, and exit")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    lan_ip = args.ip.strip() or detect_lan_ipv4()
    cert_path, key_path = ensure_lan_tls_cert(repo_root / "data" / "certs", lan_ip, force_regen=args.regen)
    url = f"https://{lan_ip}:{args.port}"

    print("=" * 64)
    print(f"Mobile HTTPS URL : {url}")
    print(f"Certificate      : {cert_path}")
    print("Note: On phone, accept the self-signed certificate prompt once,")
    print("then grant Camera + Motion/Compass permissions when asked.")
    print("=" * 64)
    print_ascii_qr(url)

    if args.dry_run:
        return 0

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(repo_root / "app.py"),
        "--server.address",
        "0.0.0.0",
        "--server.port",
        str(args.port),
        "--server.headless",
        "true",
        "--server.sslCertFile",
        str(cert_path),
        "--server.sslKeyFile",
        str(key_path),
    ]
    return int(subprocess.call(cmd, cwd=str(repo_root)))


if __name__ == "__main__":
    raise SystemExit(main())
