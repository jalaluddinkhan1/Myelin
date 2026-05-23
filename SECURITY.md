# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | ✅ Yes    |

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Email: security@yourorg.com

Please include:
- Description of the vulnerability
- Steps to reproduce
- Affected versions
- Potential impact

We will acknowledge within 48 hours and aim to release a fix within 14 days for critical issues.

## Security Design Notes

- **Identity Core**: Agent identities are ECDSA P-256 signed. Any tampering with the identity file is detected on load and raises `ValueError`.
- **Input sanitization**: All text inputs are validated for length limits and stripped of control characters before storage.
- **No credentials in memory**: API keys and database passwords are read from environment variables only, never stored in any memory type.
- **Memory tiers**: `MemoryTier.PRIVATE` memories are never shared via the sync layer regardless of configuration.
- **GDPR erasure**: `fabric.delete_agent_data(agent_id)` removes all memories for an agent across all stores.
