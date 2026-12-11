"""Generate a realistic 12-page scanned-style image-based PDF (no embedded text layer).

Every page is rendered as a high-resolution raster image using Pillow and inserted
into a PDF via PyMuPDF so that OCR (Step 1) is genuinely required to extract text.
"""

from pathlib import Path
import random
import textwrap
from typing import List, Dict

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from src.config import PDF_PATH

PAGE_HEADER = "CLOUD & AI SECURITY HANDBOOK — ENGINEERING STANDARD v3.2"
PAGE_FOOTER = "Confidential · Internal Security Governance · Do Not Distribute"

HANDBOOK_PAGES: List[Dict[str, object]] = [
    {
        "title": "1. Governance Scope, Ownership & Compliance Baseline",
        "sections": [
            (
                "1.1 Purpose and Applicability",
                "This handbook establishes mandatory security controls for all cloud workloads, "
                "containerized microservices, and generative AI inference pipelines operated by "
                "NexusCloud Engineering. Every production deployment across AWS, GCP, and hybrid "
                "Kubernetes clusters must comply with Engineering Standard v3.2 prior to release.",
            ),
            (
                "1.2 Risk Tier Classification",
                "Systems are classified into three tiers based on data sensitivity and blast radius. "
                "Tier-0 covers identity providers, KMS root HSMs, and billing ledgers. Tier-1 covers "
                "customer-facing APIs, RAG vector stores, and LLM gateways. Tier-2 covers internal "
                "staging environments and non-sensitive telemetry dashboards.",
            ),
            (
                "1.3 Annual Audit and Exception Process",
                "Exceptions require written sign-off from the Chief Information Security Officer "
                "and automatically expire after 90 calendar days. No permanent waivers are permitted "
                "for cryptographic, authentication, or prompt-injection guardrails.",
            ),
        ],
    },
    {
        "title": "2. Identity, Access Management & Zero-Trust Controls",
        "sections": [
            (
                "2.1 Phishing-Resistant Authentication",
                "All engineers accessing production consoles, CI/CD pipelines, or model registries "
                "must authenticate using FIDO2/WebAuthn hardware security keys. Legacy SMS one-time "
                "passwords and static long-lived IAM user keys are strictly prohibited.",
            ),
            (
                "2.2 Ephemeral Workload Identity and Credential Revocation",
                "Microservices must obtain short-lived OIDC tokens capped at a maximum TTL of "
                "15 minutes via SPIFFE/SPIRE workload attestation. If a security alert flags "
                "compromised IAM credentials, the on-call responder must revoke the affected "
                "sessions and rotate tokens within an SLA of 15 minutes.",
            ),
            (
                "2.3 Just-in-Time Privileged Elevation",
                "Administrative break-glass access is granted only through ticket-linked approval "
                "for a maximum window of 2 hours, with full session command recording shipped to "
                "immutable WORM audit storage.",
            ),
        ],
    },
    {
        "title": "3. Cryptographic Standards & Key Lifecycle",
        "sections": [
            (
                "3.1 Data in Transit and Service-to-Service Encryption",
                "All external endpoints must enforce TLS 1.3 with forward-secret cipher suites. "
                "Internal service-to-service communication across the service mesh must enforce "
                "mutual TLS (mTLS 1.3) using X.509 certificates rotated automatically every 24 hours.",
            ),
            (
                "3.2 Data at Rest and Root Signing Keys",
                "Databases, object buckets, and ChromaDB/vector disk volumes must use AES-256-GCM "
                "envelope encryption backed by customer-managed KMS keys. Application data encryption "
                "keys (DEKs) rotate every 90 days, while root signing keys stored inside FIPS 140-3 "
                "Level 3 HSMs must be rotated every 365 days.",
            ),
            (
                "3.3 Prohibited Algorithms",
                "MD5, SHA-1, RC4, 3DES, and RSA key sizes below 3072 bits are banned across all "
                "repositories. Automated pre-commit hooks block merges containing weak primitives.",
            ),
        ],
    },
    {
        "title": "4. Network Segmentation & Perimeter Defense",
        "sections": [
            (
                "4.1 Zero-Trust Microsegmentation",
                "Production VPCs use default-deny egress policies enforced by Cilium eBPF network "
                "policies. Vector databases and model inference nodes reside in isolated private "
                "subnets with zero public IP addresses assigned.",
            ),
            (
                "4.2 API Gateway Rate Limiting and DDoS Mitigation",
                "Public API gateways enforce sliding-window rate limits of 120 requests per minute "
                "per unauthenticated IP and 1,500 requests per minute per verified tenant token. "
                "SYN-flood protection and WAF OWASP Core Rule Set 4.0 run at the edge POPs.",
            ),
            (
                "4.3 Administrative Bastion Controls",
                "Direct SSH port 22 exposure on cloud VMs is forbidden. Emergency host diagnostics "
                "require Zero-Trust tunnel proxies with hardware MFA verification.",
            ),
        ],
        "duplicate_banner": "NOTICE: Verify VPC flow logs are retained for 180 days before deploying.",
    },
    {
        "title": "5. Vulnerability Management & Patch SLAs",
        "sections": [
            (
                "5.1 Continuous Scanning and SBOM Generation",
                "Every container image must generate a CycloneDX Software Bill of Materials (SBOM) "
                "during build and undergo Trivy vulnerability scanning. Unsigned images without Cosign "
                "provenance attestations are rejected by the Kubernetes admission controller.",
            ),
            (
                "5.2 Mandatory Remediation Timelines",
                "Critical vulnerabilities with CVSS >= 9.0 in production environments must be patched "
                "and deployed within 24 hours of disclosure. High-severity findings (CVSS 7.0 to 8.9) "
                "must be remediated within 7 days, and Medium findings within 30 days.",
            ),
            (
                "5.3 Kernel Live-Patching",
                "Host nodes run automated kernel live-patching to mitigate zero-day privilege "
                "escalation flaws without triggering unplanned cluster downtime.",
            ),
        ],
    },
    {
        "title": "6. Generative AI & LLM Gateway Security",
        "sections": [
            (
                "6.1 Prompt Injection and Jailbreak Filtering",
                "All user prompts entering LLM endpoints pass through a dual-stage semantic guardrail "
                "before reaching the foundation model. When the AI gateway detects a prompt injection "
                "or policy violation, it immediately terminates the request and returns HTTP 403 "
                "with custom error code 403-SEC-DENY.",
            ),
            (
                "6.2 PII Redaction and Context Grounding",
                "Outbound prompts and retrieved RAG chunks are scanned by Presidio-based NER filters "
                "to mask SSNs, payment card PANs, and API secrets prior to external inference calls. "
                "RAG assistants must cite source page numbers and refuse unsupported queries.",
            ),
            (
                "6.3 Token Budget and Model Inventory",
                "Each tenant namespace has a strict cap of 4,096 input tokens and 1,024 output tokens "
                "per request to prevent denial-of-wallet resource exhaustion attacks.",
            ),
        ],
    },
    {
        "title": "7. RAG Data Pipeline & Vector Store Hardening",
        "sections": [
            (
                "7.1 OCR Ingestion and Document Sanitization",
                "Scanned PDFs ingested into enterprise knowledge bases undergo isolated sandbox OCR "
                "processing with strict memory caps of 2 GB per worker. Extracted text is normalized, "
                "deduplicated, and stripped of hidden control characters before chunking.",
            ),
            (
                "7.2 Tenant Isolation in ChromaDB and Vector Indexes",
                "Multi-tenant vector collections must attach a cryptographic tenant_id metadata "
                "filter enforced server-side on every dense and BM25 hybrid query. Cross-tenant "
                "embedding similarity queries without filter predicates fail closed.",
            ),
            (
                "7.3 Embedding Model Integrity",
                "Embedding models such as all-MiniLM-L6-v2 must be pinned by SHA-256 weight digest "
                "in the internal artifact mirror to prevent supply-chain model poisoning.",
            ),
        ],
    },
    {
        "title": "8. Container, Kubernetes & Supply-Chain Security",
        "sections": [
            (
                "8.1 Pod Security Standards",
                "All production Kubernetes namespaces enforce the Restricted Pod Security Standard. "
                "Containers must run as non-root UID >= 10000 with readOnlyRootFilesystem set to "
                "true and all Linux capabilities dropped.",
            ),
            (
                "8.2 CI/CD Pipeline Hardening",
                "Build runners are ephemeral single-use VMs destroyed immediately after job completion. "
                "Pull requests from forks cannot access deployment secrets or production registries.",
            ),
            (
                "8.3 Runtime Anomaly Detection",
                "Falco kernel sensors monitor syscalls for unexpected shell spawns, cryptomining "
                "binaries, or writes to /etc/shadow, triggering automated pod quarantine.",
            ),
        ],
    },
    {
        "title": "9. Secrets Management & Data Loss Prevention",
        "sections": [
            (
                "9.1 Centralized Vault Architecture",
                "Application secrets, database passwords, and third-party API keys must reside in "
                "HashiCorp Vault backed by auto-unseal KMS. Storing credentials in .env files inside "
                "Git repositories triggers immediate automated key revocation.",
            ),
            (
                "9.2 Dynamic Database Credentials",
                "Relational databases issue dynamic per-pod credentials via Vault with a 1-hour "
                "lease duration, eliminating shared static service accounts.",
            ),
            (
                "9.3 Egress Data Loss Prevention",
                "Egress proxies inspect outbound payloads for base64-encoded private keys and bulk "
                "CSV exports exceeding 50 MB, blocking unauthorized exfiltration attempts.",
            ),
        ],
        "duplicate_banner": "NOTICE: Verify VPC flow logs are retained for 180 days before deploying.",
    },
    {
        "title": "10. Security Logging, SIEM & Observability",
        "sections": [
            (
                "10.1 Mandatory Telemetry Fields",
                "Every authentication event, authorization denial, and LLM guardrail block must emit "
                "structured JSON logs containing UTC timestamp, correlation_id, actor_id, source_ip, "
                "and policy_decision.",
            ),
            (
                "10.2 Retention and Tamper Resistance",
                "Security audit logs are streamed to the central SIEM within 30 seconds and retained "
                "in hot searchable storage for 90 days, followed by 7 years in cold immutable archival "
                "storage for regulatory compliance.",
            ),
            (
                "10.3 Clock Synchronization",
                "All cloud nodes synchronize via Stratum-1 NTP servers with maximum drift capped at "
                "50 milliseconds to preserve forensic timeline accuracy.",
            ),
        ],
    },
    {
        "title": "11. Incident Response & Disaster Recovery",
        "sections": [
            (
                "11.1 Severity Classification and Escalation",
                "SEV-1 incidents indicate confirmed data exfiltration or active production compromise "
                "and require war-room assembly within 10 minutes. SEV-2 indicates contained single-host "
                "anomalies with a 30-minute triage target.",
            ),
            (
                "11.2 Recovery Objectives",
                "Tier-0 and Tier-1 services must meet a Recovery Time Objective (RTO) of 60 minutes "
                "and a Recovery Point Objective (RPO) of 5 minutes via cross-region encrypted snapshots.",
            ),
            (
                "11.3 Post-Incident Blameless Reviews",
                "A formal root-cause analysis (RCA) document with tracked remediation action items "
                "must be published within 5 business days of incident closure.",
            ),
        ],
    },
    {
        "title": "12. Secure SDLC, Training & Red-Team Testing",
        "sections": [
            (
                "12.1 Threat Modeling and Security Champions",
                "Every new microservice or AI feature touching Tier-0/Tier-1 data requires a STRIDE "
                "threat model reviewed by a certified Security Champion prior to architecture sign-off.",
            ),
            (
                "12.2 Penetration Testing and AI Red Teaming",
                "External penetration tests and adversarial LLM red-team exercises are conducted "
                "semi-annually (every 6 months). Any exploitable finding automatically halts feature "
                "releases until verified patched.",
            ),
            (
                "12.3 Developer Security Training",
                "All engineers complete annual hands-on secure coding and OWASP LLM Top 10 training "
                "with a minimum passing assessment score of 85 percent.",
            ),
        ],
    },
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _render_page_image(page_num: int, total_pages: int, page_data: Dict[str, object]) -> Image.Image:
    width, height = 1654, 2339  # A4 @ 200 DPI
    rng = random.Random(42 + page_num)

    # Slightly warm scanned-paper background
    img = Image.new("RGB", (width, height), color=(250, 249, 244))
    draw = ImageDraw.Draw(img)

    header_font = _load_font(24, bold=True)
    title_font = _load_font(40, bold=True)
    sub_font = _load_font(30, bold=True)
    body_font = _load_font(27, bold=False)
    footer_font = _load_font(22, bold=False)

    margin_x = 130
    max_text_width = width - 2 * margin_x

    # Header
    draw.text((margin_x, 85), PAGE_HEADER, fill=(55, 65, 81), font=header_font)
    draw.line([(margin_x, 128), (width - margin_x, 128)], fill=(160, 170, 185), width=2)

    y = 185

    # Chapter title
    for line in textwrap.wrap(str(page_data["title"]), width=52):
        draw.text((margin_x, y), line, fill=(17, 24, 39), font=title_font)
        y += 52
    y += 28

    # Optional duplicate banner (demonstrates Step 2 duplicate-text cleaning)
    if "duplicate_banner" in page_data:
        banner = str(page_data["duplicate_banner"])
        draw.rectangle(
            [(margin_x, y), (width - margin_x, y + 64)],
            outline=(180, 83, 9),
            width=2,
            fill=(254, 243, 199),
        )
        draw.text((margin_x + 20, y + 17), banner, fill=(146, 64, 14), font=footer_font)
        y += 96

    # Sections
    for subheading, body in page_data["sections"]:
        draw.text((margin_x, y), subheading, fill=(30, 58, 138), font=sub_font)
        y += 48

        # Wrap text cleanly based on pixel width
        words = body.split()
        lines: List[str] = []
        current = ""
        for word in words:
            trial = f"{current} {word}".strip()
            bbox = draw.textbbox((0, 0), trial, font=body_font)
            if bbox[2] - bbox[0] <= max_text_width:
                current = trial
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)

        for line in lines:
            draw.text((margin_x, y), line, fill=(31, 41, 55), font=body_font)
            y += 42
        y += 40

    # Footer & Page Number
    draw.line([(margin_x, height - 150), (width - margin_x, height - 150)], fill=(160, 170, 185), width=2)
    draw.text((margin_x, height - 125), PAGE_FOOTER, fill=(75, 85, 99), font=footer_font)
    page_label = f"Page {page_num} of {total_pages}"
    bbox = draw.textbbox((0, 0), page_label, font=footer_font)
    label_w = bbox[2] - bbox[0]
    draw.text((width - margin_x - label_w, height - 125), page_label, fill=(75, 85, 99), font=footer_font)

    # Subtle scan speckles in margins (without obscuring text)
    for _ in range(180):
        sx = rng.randint(10, width - 10)
        sy = rng.randint(10, height - 10)
        if sx < margin_x - 20 or sx > width - margin_x + 20:
            shade = rng.randint(180, 225)
            draw.point((sx, sy), fill=(shade, shade, shade))

    return img


def generate_scanned_pdf(output_path: Path = PDF_PATH, force: bool = False) -> Path:
    """Create the 12-page image-only scanned PDF if missing or force=True."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        return output_path

    doc = pymupdf.open()
    total_pages = len(HANDBOOK_PAGES)
    tmp_dir = output_path.parent / "_tmp_pages"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        for idx, page_data in enumerate(HANDBOOK_PAGES, start=1):
            img = _render_page_image(idx, total_pages, page_data)
            img_path = tmp_dir / f"page_{idx:02d}.png"
            img.save(img_path, format="PNG", dpi=(200, 200))

            # A4 points: 595 x 842
            pdf_page = doc.new_page(width=595, height=842)
            pdf_page.insert_image(pdf_page.rect, filename=str(img_path))

        doc.save(output_path, deflate=True)
    finally:
        doc.close()
        for f in tmp_dir.glob("*.png"):
            f.unlink(missing_ok=True)
        tmp_dir.rmdir()

    return output_path


if __name__ == "__main__":
    path = generate_scanned_pdf(force=True)
    print(f"Generated {len(HANDBOOK_PAGES)}-page image-only PDF at: {path}")
