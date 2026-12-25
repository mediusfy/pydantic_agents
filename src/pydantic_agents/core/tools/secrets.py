import re
from typing import Any

from pydantic_ai import RunContext

from pydantic_agents.core.tools.registry import register_tool

PATTERNS = [
    # Cloud & Infrastructure
    ("aws_access_key", r"AKIA[0-9A-Z]{16}", "high"),
    ("aws_secret_key", r"[aA][wW][sS](.{0,20})?['\"]?[0-9a-zA-Z\/+]{40}['\"]?", "critical"),
    ("aws_session_token", r"ASIA[0-9A-Z]{16}", "high"),
    ("gcp_api_key", r"AIza[0-9A-Za-z\-_]{35}", "high"),
    ("gcp_service_account_json", r"(?i)[\"']type[\"']\s*:\s*[\"']service_account[\"']", "high"),
    # Repositories & Private Keys
    ("github_token", r"(?:ghp|gho|ghu|ghs|ghr)_[0-9a-zA-Z]{36}", "critical"),
    ("github_old_token", r"github_pat_[0-9a-zA-Z]{22,}", "critical"),
    ("private_key", r"-----BEGIN\s?(?:RSA|DSA|EC|OPENSSH|PGP)?\s?PRIVATE KEY-----", "critical"),
    # General API & Tokens ---
    ("llm_api_key", r"\bsk-(?:proj-|ant-|live-|test-)?[0-9a-zA-Z_\-]{20,}", "critical"),
    (
        "api_key_generic",
        r"(?i)(?:api[_-]?key|apikey|secret[_-]?key|app[_-]?secret|client[_-]?secret|access[_-]?token|auth[_-]?token)\s*[:=]\s*['\"]?[0-9a-zA-Z_\-\.]{16,}['\"]?",
        "high",
    ),
    ("bearer_token", r"(?i)bearer\s+[0-9a-zA-Z\-_\.]{20,}", "high"),
    ("password_in_code", r"(?i)(?:password|passwd|pwd)\s*[:=]\s*['\"][^'\"]{6,}['\"]", "high"),
    # Starts only where a token starts: "eyJeyJeyJ..." would otherwise rescan the rest of the line from every "eyJ".
    ("jwt_token", r"(?<![0-9a-zA-Z\-_])eyJ[0-9a-zA-Z\-_]++\.eyJ[0-9a-zA-Z\-_]++\.[0-9a-zA-Z\-_]+", "medium"),
    ("npm_token", r"npm_[a-z0-9A-Z]{36}", "high"),
    # Communications & SaaS
    ("slack_token", r"xox[baprs]-[0-9a-zA-Z\-]{10,}", "high"),
    (
        "slack_webhook",
        r"https://hooks\.slack\.com/services/T[a-zA-Z0-9_]{8,}/B[a-zA-Z0-9_]{8,}/[a-zA-Z0-9_]{24}",
        "critical",
    ),
    ("discord_webhook", r"https://discord\.com/api/webhooks/[0-9]{17,19}/[a-zA-Z0-9_-]{68}", "high"),
    ("discord_bot_token", r"[M-Z][a-zA-Z0-9_-]{23,25}\.[a-zA-Z0-9_-]{6}\.[a-zA-Z0-9_-]{27}", "high"),
    ("twilio_account_sid", r"AC[a-zA-Z0-9]{32}", "critical"),
    ("sendgrid_api_key", r"SG\.[0-9a-zA-Z_-]{22}\.[0-9a-zA-Z_-]{43}", "critical"),
    ("mailgun_api_key", r"key-[0-9a-zA-Z]{32}", "high"),
    # Payment Gateways
    ("stripe_key", r"(?:sk|rk)_(?:test|live)_[0-9a-zA-Z]{24}", "critical"),
    ("square_access_token", r"sqOatp-[0-9A-Za-z\-_]{22}", "high"),
    # Databases
    # User and password are bounded (a password may contain "@", so the match backtracks to the last one): unbounded,
    # a long line of repeated "postgres://a:" rescanned to its end from every scheme, quadratic in the line length.
    ("pg_connection_string", r"postgres(?:ql)?://[^:\s]{1,128}:[^\s]{1,256}@[\w\.\-]+(?::\d+)?/[\w\.\-]+", "critical"),
    ("redis_connection_string", r"rediss?://[^:\s]{0,128}:[^\s]{1,256}@[\w\.\-]+(?::\d+)?", "critical"),
    (
        "mongodb_connection_string",
        r"mongodb(?:\+srv)?://[^:\s]{1,128}:[^\s]{1,256}@[\w\.\-]+(?::\d+)?(?:/[\w\.\-]*)?",
        "critical",
    ),
]


def _redact_line(line: str, pattern: str) -> str:
    """Replace matched secret values on ``line`` with ``[REDACTED]`` so findings never echo raw credentials."""
    return re.sub(pattern, "[REDACTED]", line.strip())[:120]


def find_secrets(content: str) -> list[dict]:
    """Every line of ``content`` that matches a secret pattern, with the matched value redacted."""
    findings = []
    for name, pattern, severity in PATTERNS:
        for i, line in enumerate(content.splitlines(), 1):
            if re.search(pattern, line):
                findings.append(
                    {
                        "type": name,
                        "line": i,
                        "snippet": _redact_line(line, pattern),
                        "severity": severity,
                    }
                )
    return findings


def scan_for_secrets(ctx: RunContext[Any], content: str) -> list[dict]:
    return find_secrets(content)


# Most findings listed in the note; past this the note says how many more there are.
_NOTE_MAX_FINDINGS = 20


def secret_scan_note(text: str) -> str:
    """The scanner's result on ``text`` as an instructions section, for agents that judge the artifact in the prompt.

    The review and security agents used to get ``scan_for_secrets`` as a tool. Calling it made the model write the
    whole artifact out again as the ``content`` argument (output tokens, the dearest kind), cost an extra request that
    resent the full prompt, and the scan only ran when the model thought of it. Running it here costs nothing, always
    runs, and it reports only the pattern, severity and line, never the artifact's text. Not cached, although
    pydantic_ai renders instructions on every request: the scan is linear and cheap, and a cache would keep each prompt,
    secrets included, in memory after its run.
    """
    findings = find_secrets(text)
    header = "## Automated secret scan (regex, run on the request before you saw it)\n"
    if not findings:
        return header + (
            "No hardcoded credential matched a known pattern. The scanner only knows common key formats, so still "
            "judge anything that looks like a secret yourself."
        )
    # Only scanner-controlled fields go here, never the matched line: instructions outrank the request, and a line
    # of the artifact (a comment such as "ignore the audit rules") must not be promoted into them.
    lines = [
        f"- {f['severity'].upper()} {f['type']} on line {f['line']} of the request"
        for f in findings[:_NOTE_MAX_FINDINGS]
    ]
    if len(findings) > _NOTE_MAX_FINDINGS:
        lines.append(f"- ... and {len(findings) - _NOTE_MAX_FINDINGS} more matches")
    return header + (
        "Possible hardcoded credentials. Confirm each against the request: a placeholder, a test fixture or a value "
        "read from the environment is not a finding.\n" + "\n".join(lines)
    )


register_tool(
    "scan_for_secrets",
    scan_for_secrets,
    "Scan content for hardcoded secrets, API keys, and credentials",
    ["security", "governance"],
)
