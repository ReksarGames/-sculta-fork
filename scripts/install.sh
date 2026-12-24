#!/bin/sh
# Install the native `schnapps` CLI and `schnapps-mcp` server from the latest GitHub Release.
# Linux (x86_64, aarch64; static musl) and macOS (Apple Silicon, Intel).
#
#   curl -fsSL https://raw.githubusercontent.com/wrong-nebula/schnapps/main/scripts/install.sh | sh
#
# Env: SCHNAPPS_VERSION=v0.5.0 (default: latest), SCHNAPPS_INSTALL_DIR (default: ~/.local/bin).
# Windows: use scripts/install.ps1. Anywhere with Node 18+: `npx -y schnapps-3d`.
set -eu

REPO="wrong-nebula/schnapps"
VERSION="${SCHNAPPS_VERSION:-latest}"
DIR="${SCHNAPPS_INSTALL_DIR:-$HOME/.local/bin}"

os=$(uname -s)
arch=$(uname -m)
case "$arch" in
  x86_64|amd64) arch=x86_64 ;;
  arm64|aarch64) arch=aarch64 ;;
  *) echo "schnapps: unsupported CPU '$arch'; use 'npx -y schnapps-3d' instead" >&2; exit 1 ;;
esac
case "$os" in
  Linux) asset="schnapps-linux-$arch-musl.tar.gz" ;;
  Darwin) asset="schnapps-macos-$arch.tar.gz" ;;
  *) echo "schnapps: unsupported OS '$os'; on Windows run scripts/install.ps1, or use 'npx -y schnapps-3d'" >&2; exit 1 ;;
esac

if [ "$VERSION" = latest ]; then
  url="https://github.com/$REPO/releases/latest/download/$asset"
else
  url="https://github.com/$REPO/releases/download/$VERSION/$asset"
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
echo "schnapps: downloading $url"
download() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$1" -o "$2"
  else
    wget -qO "$2" "$1"
  fi
}
download "$url" "$tmp/$asset"
download "${url%.tar.gz}.sha256" "$tmp/checksums"
expected=$(awk -v name="$asset" '$2 == name { print $1 }' "$tmp/checksums")
if command -v sha256sum >/dev/null 2>&1; then
  digest=$(sha256sum "$tmp/$asset")
else
  digest=$(shasum -a 256 "$tmp/$asset")
fi
if [ -z "$expected" ] || [ "$expected" != "${digest%% *}" ]; then
  echo "schnapps: SHA-256 verification failed for $asset" >&2
  exit 1
fi
tar -xzf "$tmp/$asset" -C "$tmp" schnapps schnapps-mcp
mkdir -p "$DIR"
for bin in schnapps schnapps-mcp; do
  install -m 0755 "$tmp/$bin" "$DIR/$bin"
  echo "schnapps: installed $DIR/$bin"
done

"$DIR/schnapps" --version
case ":$PATH:" in
  *":$DIR:"*) ;;
  *) echo "schnapps: add $DIR to your PATH, e.g.  export PATH=\"$DIR:\$PATH\"" ;;
esac
