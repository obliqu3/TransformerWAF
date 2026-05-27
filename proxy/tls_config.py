"""
proxy/tls_config.py
--------------------
Utilities for TLS certificate management in the WAF proxy.

Handles:
  - Self-signed certificate generation (for development / shadow mode)
  - Certificate loading and validation
  - mitmproxy CA certificate setup for HTTPS interception

HTTPS Interception Architecture
---------------------------------
For the WAF to read HTTPS traffic it must perform TLS termination:

    Client ──TLS──► [WAF Proxy] ──TLS──► Target Server
                        │
                   [Decrypt & Inspect]
                        │
                   [WAF AI Engine]

The proxy presents its own certificate to the client (signed by a local CA).
The client must trust this CA (install the CA cert into the OS/browser store).
The proxy then establishes a fresh TLS session with the real target server.

In production you would use your organisation's existing PKI / intermediate CA.
For development and shadow-mode testing, we generate a self-signed CA.
"""

from __future__ import annotations

import datetime
import ipaddress
import os
import subprocess
from pathlib import Path
from typing import Optional

import structlog

log = structlog.get_logger(__name__)

CERT_DIR = Path("./proxy/certs")
CA_KEY   = CERT_DIR / "ca.key"
CA_CERT  = CERT_DIR / "ca.crt"
WAF_KEY  = CERT_DIR / "waf.key"
WAF_CERT = CERT_DIR / "waf.crt"


# ---------------------------------------------------------------------------
# Check for required tools
# ---------------------------------------------------------------------------

def _openssl_available() -> bool:
    try:
        subprocess.run(["openssl", "version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def _cryptography_available() -> bool:
    try:
        import cryptography  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Certificate generation (cryptography library — preferred)
# ---------------------------------------------------------------------------

def generate_ca_cert(
    common_name: str = "TransformerWAF CA",
    org: str = "TransformerWAF",
    country: str = "US",
    validity_days: int = 3650,
    output_dir: Optional[Path] = None,
) -> tuple[Path, Path]:
    """
    Generate a local Certificate Authority (CA) key + self-signed certificate.

    Returns (ca_key_path, ca_cert_path).
    Install the CA certificate into your browser / OS trust store to allow
    the proxy to intercept HTTPS traffic without certificate warnings.
    """
    out = Path(output_dir) if output_dir else CERT_DIR
    out.mkdir(parents=True, exist_ok=True)

    if _cryptography_available():
        return _generate_ca_with_cryptography(common_name, org, country, validity_days, out)
    elif _openssl_available():
        return _generate_ca_with_openssl(common_name, validity_days, out)
    else:
        raise RuntimeError(
            "Neither the 'cryptography' Python package nor the 'openssl' CLI is available.\n"
            "Install with: pip install cryptography\n"
            "Or: apt-get install openssl"
        )


def _generate_ca_with_cryptography(
    common_name: str,
    org: str,
    country: str,
    validity_days: int,
    out: Path,
) -> tuple[Path, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=4096)
    key_path = out / "ca.key"
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    key_path.chmod(0o600)

    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, country),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, org),
        x509.NameAttribute(NameOID.COMMON_NAME, common_name),
    ])

    now = datetime.datetime.utcnow()
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=validity_days))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, key_cert_sign=True, crl_sign=True,
                content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False,
                encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .sign(key, hashes.SHA256())
    )

    cert_path = out / "ca.crt"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))

    log.info("tls.ca_generated", key=str(key_path), cert=str(cert_path))
    return key_path, cert_path


def _generate_ca_with_openssl(common_name: str, validity_days: int, out: Path) -> tuple[Path, Path]:
    key_path  = out / "ca.key"
    cert_path = out / "ca.crt"

    subprocess.run([
        "openssl", "req", "-x509", "-newkey", "rsa:4096",
        "-keyout", str(key_path), "-out", str(cert_path),
        "-days", str(validity_days), "-nodes",
        "-subj", f"/C=US/O=TransformerWAF/CN={common_name}",
    ], check=True, capture_output=True)

    key_path.chmod(0o600)
    log.info("tls.ca_generated_openssl", key=str(key_path), cert=str(cert_path))
    return key_path, cert_path


def generate_server_cert(
    hostname: str = "localhost",
    ca_key_path: Optional[Path] = None,
    ca_cert_path: Optional[Path] = None,
    validity_days: int = 365,
    extra_sans: Optional[list] = None,
    output_dir: Optional[Path] = None,
) -> tuple[Path, Path]:
    """
    Generate a server certificate signed by the local CA.
    Used for the proxy's own TLS listener.
    """
    out = Path(output_dir) if output_dir else CERT_DIR
    out.mkdir(parents=True, exist_ok=True)

    ca_key_path  = ca_key_path  or CA_KEY
    ca_cert_path = ca_cert_path or CA_CERT

    if not ca_key_path.exists() or not ca_cert_path.exists():
        generate_ca_cert(output_dir=out)

    if _cryptography_available():
        return _generate_server_cert_cryptography(
            hostname, ca_key_path, ca_cert_path, validity_days, extra_sans or [], out
        )
    elif _openssl_available():
        return _generate_server_cert_openssl(hostname, ca_key_path, ca_cert_path, validity_days, out)
    else:
        raise RuntimeError("Need 'cryptography' package or 'openssl' CLI to generate certs.")


def _generate_server_cert_cryptography(
    hostname: str,
    ca_key_path: Path,
    ca_cert_path: Path,
    validity_days: int,
    extra_sans: list,
    out: Path,
) -> tuple[Path, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    # Load CA
    ca_key = serialization.load_pem_private_key(ca_key_path.read_bytes(), password=None)
    ca_cert = x509.load_pem_x509_certificate(ca_cert_path.read_bytes())

    # Generate server key
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_path = out / "waf.key"
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    key_path.chmod(0o600)

    # SANs
    sans = [x509.DNSName(hostname), x509.DNSName("localhost")]
    try:
        sans.append(x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")))
    except Exception:
        pass
    for san in extra_sans:
        try:
            sans.append(x509.IPAddress(ipaddress.ip_address(san)))
        except ValueError:
            sans.append(x509.DNSName(san))

    now = datetime.datetime.utcnow()
    cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, hostname)]))
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=validity_days))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    cert_path = out / "waf.crt"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    log.info("tls.server_cert_generated", hostname=hostname, cert=str(cert_path))
    return key_path, cert_path


def _generate_server_cert_openssl(
    hostname: str,
    ca_key_path: Path,
    ca_cert_path: Path,
    validity_days: int,
    out: Path,
) -> tuple[Path, Path]:
    key_path   = out / "waf.key"
    csr_path   = out / "waf.csr"
    cert_path  = out / "waf.crt"
    ext_path   = out / "waf.ext"

    ext_path.write_text(
        f"subjectAltName=DNS:{hostname},DNS:localhost,IP:127.0.0.1\n"
        "basicConstraints=CA:FALSE\n"
        "keyUsage=digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\n"
    )

    subprocess.run([
        "openssl", "req", "-newkey", "rsa:2048", "-nodes",
        "-keyout", str(key_path), "-out", str(csr_path),
        "-subj", f"/CN={hostname}",
    ], check=True, capture_output=True)

    subprocess.run([
        "openssl", "x509", "-req", "-in", str(csr_path),
        "-CA", str(ca_cert_path), "-CAkey", str(ca_key_path),
        "-CAcreateserial", "-out", str(cert_path),
        "-days", str(validity_days), "-extfile", str(ext_path),
    ], check=True, capture_output=True)

    key_path.chmod(0o600)
    csr_path.unlink(missing_ok=True)
    ext_path.unlink(missing_ok=True)

    log.info("tls.server_cert_generated_openssl", hostname=hostname)
    return key_path, cert_path


# ---------------------------------------------------------------------------
# Certificate validation helpers
# ---------------------------------------------------------------------------

def validate_cert_pair(cert_path: Path, key_path: Path) -> bool:
    """Return True if the certificate and key are a valid matching pair."""
    try:
        result = subprocess.run(
            ["openssl", "x509", "-noout", "-modulus", "-in", str(cert_path)],
            capture_output=True, text=True, check=True
        )
        cert_modulus = result.stdout.strip()

        result2 = subprocess.run(
            ["openssl", "rsa", "-noout", "-modulus", "-in", str(key_path)],
            capture_output=True, text=True, check=True
        )
        key_modulus = result2.stdout.strip()
        return cert_modulus == key_modulus
    except Exception:
        return False


def cert_info(cert_path: Path) -> dict:
    """Return human-readable certificate metadata."""
    if _cryptography_available():
        from cryptography import x509
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        return {
            "subject": cert.subject.rfc4514_string(),
            "issuer":  cert.issuer.rfc4514_string(),
            "not_before": cert.not_valid_before.isoformat(),
            "not_after":  cert.not_valid_after.isoformat(),
            "serial": str(cert.serial_number),
        }
    return {"path": str(cert_path)}


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate WAF TLS certificates")
    parser.add_argument("--hostname", default="localhost")
    parser.add_argument("--out", default="./proxy/certs")
    args = parser.parse_args()

    out = Path(args.out)
    ka, ca = generate_ca_cert(output_dir=out)
    print(f"CA certificate : {ca}")
    print(f"  → Install this into your browser/OS trust store to avoid TLS warnings.\n")

    sk, sc = generate_server_cert(hostname=args.hostname, output_dir=out)
    print(f"Server certificate : {sc}")
    print(f"Server key         : {sk}")
