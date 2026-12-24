# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub's Private Vulnerability Reporting:
1. Open the repository's **Security** tab on GitHub (`https://github.com/wrong-nebula/schnapps/security/advisories/new`).
2. Describe the affected component (`schnapps` CLI, `schnapps-mcp`, `schnapps-server`, `schnapps-cad`, `schnapps-print`, or the `schnapps-3d` npm/WASM package), reproduction steps, and potential impact.

We will acknowledge reports and coordinate a fix before public disclosure.

## Hardening Defaults for Agents & Servers

- **MCP file-access confinement:** Start `schnapps-mcp` (native or `npx -y -p schnapps-3d schnapps-mcp`), `schnapps-cad --mcp`, and `schnapps-print --mcp` with `--root <project-dir>` (repeatable) or `SCHNAPPS_MCP_ROOT=<dir>` whenever an agent may process untrusted inputs.
- **CLI filesystem sandboxing:** Pass `--no-fs` (or `--fs-root <dir>`) when evaluating untrusted scripts via `schnapps eval`.
- **Release verification:** Static release archives ship with `.sha256` checksums, and npm releases are published with `--provenance` attestations from GitHub Actions.
