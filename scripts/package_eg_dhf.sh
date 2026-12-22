#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Gate CC-1 + CC-2 Packager for embeddinggemma-biomed-mi50-p150a (Edition A Zero-PII ONLY)
# Export :3081 session -> 16/16 Zero-PII sanitize -> replay.md + manifest + uid=0/gid=0 ZIP
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
SID="${1:?session_id required}"
REL_TAG="${2:-v1.0.0-day0-p150a-l1-sram-iso-ca17}"
EXTRA_REDACT_FILE="${3:-}"
DHF_DIR="$ROOT/iso-audit-pack/dhf"
WORK="/dev/shm/eg_dhf_pack"
trap 'rm -rf "$WORK"' EXIT

rm -rf "$WORK"
mkdir -p "$WORK" "$DHF_DIR"

if [[ -f "$ROOT/.local_env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.local_env"
fi
WATCH_SH="${DSH_WATCH_SCRIPT:-$ROOT/scripts/watch_3081.sh}"

# 1. Export raw :3081 session JSONL into RAM
"$WATCH_SH" export-jsonl "$SID" "$WORK/raw_session.jsonl"

# 2. Run native C++17 16/16 Zero-PII session sanitizer
if [[ -n "$EXTRA_REDACT_FILE" && -f "$EXTRA_REDACT_FILE" ]]; then
  "$ROOT/bin/ernie55_sanitize_session" "$WORK/raw_session.jsonl" "$WORK/session.jsonl" \
    --extra-redact-file "$EXTRA_REDACT_FILE"
else
  "$ROOT/bin/ernie55_sanitize_session" "$WORK/raw_session.jsonl" "$WORK/session.jsonl"
fi
rm -f "$WORK/raw_session.jsonl"

# 2b. Fail-closed verification: 0 raw :3081 ?token=... or unredacted dsh cookies
if grep -En '\?token=[A-Za-z0-9._-]{16,}' "$WORK/session.jsonl" | grep -vq 'REDACTED_DSH_TOKEN'; then
  echo "[DHF-PACK] FAIL: Unredacted :3081 ?token= leaked in sanitized session.jsonl" >&2
  exit 1
fi
if grep -Ein '(set-)?cookie[[:space:]]*:[[:space:]]*[^[:space:]]*dsh' "$WORK/session.jsonl" | grep -vq 'REDACTED_DSH_COOKIE'; then
  echo "[DHF-PACK] FAIL: Unredacted dsh cookie header leaked in sanitized session.jsonl" >&2
  exit 1
fi

# 3. Render zero-exclamation collapsible Markdown replay + manifest JSON
REPLAY_NAME="dsh-session-embeddinggemma-biomed-replay.md"
MANIFEST_NAME="dsh-session-embeddinggemma-biomed-manifest.json"
ZIP_NAME="dsh-session-embeddinggemma-biomed-sanitized.zip"

"$ROOT/bin/eg_session_to_md" "$WORK/session.jsonl" "$WORK/$REPLAY_NAME" \
  --manifest "$WORK/$MANIFEST_NAME" --release-tag "$REL_TAG"

# 4. Append exact SHA-512 digests to manifest
JSONL_SHA512="$(sha512sum "$WORK/session.jsonl" | awk '{print $1}')"
REPLAY_SHA512="$(sha512sum "$WORK/$REPLAY_NAME" | awk '{print $1}')"
jq --arg j "$JSONL_SHA512" --arg r "$REPLAY_SHA512" \
  '. + {session_jsonl_sha512: $j, replay_md_sha512: $r}' \
  "$WORK/$MANIFEST_NAME" > "$WORK/${MANIFEST_NAME}.tmp"
mv "$WORK/${MANIFEST_NAME}.tmp" "$WORK/$MANIFEST_NAME"

# 4b. Fail-closed Zero-PII check across BOTH sanitized session.jsonl AND rendered replay.md
PII_CI_PAT="H12""D-8D|qwe""n38|glm""53|deepse""ekv4flash|private_""eva_clinical_vault"
PII_PATH_PAT="/ho""me/|/da""ta/|/bu""lk/"
for f in "$WORK/session.jsonl" "$WORK/$REPLAY_NAME"; do
  if grep -Eiq "$PII_CI_PAT" "$f"; then
    echo "[DHF-PACK] FAIL: Raw host/sibling/vault identifier leaked in $f" >&2
    exit 1
  fi
  if grep -Eq "$PII_PATH_PAT" "$f"; then
    echo "[DHF-PACK] FAIL: Raw POSIX mount path leaked in $f" >&2
    exit 1
  fi
  if [[ -n "${USER:-}" ]] && grep -Fqi "$USER" <(sed 's/kapitoshkina-ai/__HF_ORG__/g' "$f"); then
    echo "[DHF-PACK] FAIL: Local OS username leaked in $f" >&2
    exit 1
  fi
done

(
  cd "$WORK"
  touch -d "2026-01-01 00:00:00 UTC" session.jsonl "$REPLAY_NAME" "$MANIFEST_NAME"
  rm -f "$ZIP_NAME"
  zip -q -X -9 "$ZIP_NAME" session.jsonl "$REPLAY_NAME" "$MANIFEST_NAME"
)

cp -a "$WORK/$REPLAY_NAME" "$DHF_DIR/$REPLAY_NAME"
cp -a "$WORK/$MANIFEST_NAME" "$DHF_DIR/$MANIFEST_NAME"
cp -a "$WORK/$ZIP_NAME" "$DHF_DIR/$ZIP_NAME"

echo "[DHF-PACK] PASS: $DHF_DIR/$ZIP_NAME + $REPLAY_NAME + $MANIFEST_NAME"
