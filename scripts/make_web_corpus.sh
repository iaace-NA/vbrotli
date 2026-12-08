#!/usr/bin/env bash
# Builds a "web corpus" of HTML, JavaScript and CSS files for benchmarking the Brotli
# compressor. Nothing is downloaded: the corpus is assembled from files already installed
# on this machine (/usr/share, /usr/lib), filtered (8 KiB..8 MiB, skipping node_modules,
# minified duplicates and all but the single largest license dump, sha256-deduplicated)
# and capped by per-type budgets (html 20 MiB, js 20 MiB, css 4 MiB) with at most 3 files
# per source directory so one app cannot dominate.
#
# NOTE: the corpus is machine-local and therefore NOT byte-reproducible across machines:
# which HTML/JS/CSS files exist, and hence the exact contents and sizes of the corpus,
# depend on what happens to be installed wherever the script is run. MANIFEST.tsv in the
# destination records exactly what was used (type, bytes, sha256, name, source path), so
# every corpus run is fully documented and comparable to itself.
#
# Usage: scripts/make_web_corpus.sh [dest-dir] [--force]
#   dest-dir  destination directory (default: tests/vectors/web); fails if it exists and
#             is non-empty
#   --force   wipe dest-dir first if it exists and is non-empty
set -euo pipefail

FORCE=0
DEST=""
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    *)
      if [[ -z "$DEST" ]]; then DEST="$arg"; else
        echo "usage: $0 [dest-dir] [--force]" >&2; exit 2
      fi ;;
  esac
done
DEST="${DEST:-tests/vectors/web}"

if [[ -d "$DEST" && -n "$(ls -A "$DEST" 2>/dev/null)" ]]; then
  if (( FORCE )); then
    rm -rf -- "$DEST"
  else
    echo "error: $DEST exists and is non-empty; re-run with --force to wipe it" >&2
    exit 1
  fi
fi

# Per-type budgets in bytes.
budget_for() {
  case "$1" in
    html) echo $((20 * 1024 * 1024)) ;;
    js)   echo $((20 * 1024 * 1024)) ;;
    css)  echo $((4 * 1024 * 1024)) ;;
    *)    return 1 ;;
  esac
}

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# License basename match, per spec (case-insensitive): LICENSE* / LICENCE* / *license*.
is_license() {
  local b="${1##*/}"
  b="${b,,}"
  [[ "$b" == license* || "$b" == licence* || "$b" == *license* ]]
}

# --- 1. Scan ----------------------------------------------------------------------
# NUL-delimited; do not follow symlinks; ignore permission errors; 8 KiB..8 MiB.
find -P /usr/share /usr/lib -type f -size +8191c -size -8388609c -print0 2>/dev/null > "$TMP/scan0" || true

# --- 2-3. Filter, license rule, sha256 dedup ---------------------------------------
# Extensions (case-insensitive), skip minified/node_modules duplicates.
{ LC_ALL=C tr '\0' '\n' < "$TMP/scan0" \
  | LC_ALL=C grep -iE '\.(html|htm|js|mjs|css)$' \
  | LC_ALL=C grep -vE '(/node_modules/|\.min\.|-min\.)' ; } > "$TMP/ext0" || true

# Keep at most ONE license dump overall (the largest); drop the rest.
: > "$TMP/cand0"
lic_best="" lic_best_sz=-1
while IFS= read -r p; do
  if is_license "$p"; then
    sz="$(stat -c %s -- "$p" 2>/dev/null)" || continue
    if (( sz > lic_best_sz )); then lic_best_sz="$sz"; lic_best="$p"; fi
    continue
  fi
  printf '%s\n' "$p" >> "$TMP/cand0"
done < "$TMP/ext0"
if [[ -n "$lic_best" ]]; then printf '%s\n' "$lic_best" >> "$TMP/cand0"; fi

# Hash in path-sorted order; dedup keeps the first occurrence of each sha256.
# Output rows: <size>\t<type>\t<sha256>\t<srcdir>\t<basename>\t<source_path>
LC_ALL=C sort "$TMP/cand0" | while IFS= read -r p; do
  sz="$(stat -c %s -- "$p" 2>/dev/null)" || continue
  (( sz < 8192 || sz > 8388608 )) && continue
  ext="${p##*.}"
  case "${ext,,}" in
    html|htm) ty=html ;;
    js|mjs)   ty=js ;;
    css)      ty=css ;;
    *) continue ;;
  esac
  sum="$(sha256sum -- "$p" 2>/dev/null | awk '{print $1}')" || continue
  [[ -n "$sum" ]] || continue
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$sz" "$ty" "$sum" "$(dirname -- "$p")" "${p##*/}" "$p"
done > "$TMP/candidates"

# Dedup by sha256: candidates are in path-sorted order, so the first occurrence of
# each hash is the first in sorted path order.
awk -F'\t' '!seen[$3]++' "$TMP/candidates" > "$TMP/candidates.dedup"
mv "$TMP/candidates.dedup" "$TMP/candidates"

# --- 4. Selection ------------------------------------------------------------------
# Largest first within each type (path order breaks ties), per-type budget, at most 3
# files per source directory. Output rows:
#   <type>\t<bytes>\t<sha256>\t<name>\t<source_path>
: > "$TMP/selected"
for TYPE in html js css; do
  BUDGET="$(budget_for "$TYPE")"
  USED=0
  declare -A DIRCOUNT=()
  while IFS=$'\t' read -r SZ TY SUM SRCDIR BASE SRC; do
    [[ "$TY" == "$TYPE" ]] || continue
    if (( USED + SZ > BUDGET )); then continue; fi
    CNT="${DIRCOUNT["$SRCDIR"]:-0}"
    if [ "$CNT" -ge 3 ]; then continue; fi
    DIRCOUNT["$SRCDIR"]=$((CNT + 1))
    USED=$((USED + SZ))
    # Flattened unique name: <parentdir>__<basename>, everything outside
    # [A-Za-z0-9._-] replaced by _.
    NAME="$(printf '%s__%s' "$SRCDIR" "$BASE" | sed 's/[^A-Za-z0-9._-]/_/g')"
    printf '%s\t%s\t%s\t%s\t%s\n' "$TYPE" "$SZ" "$SUM" "$NAME" "$SRC" >> "$TMP/selected"
  done < <(LC_ALL=C sort -t$'\t' -k2,2 -k1,1nr -k6,6 "$TMP/candidates")
  unset DIRCOUNT
done

# Sanitized names can collide; keep the first (largest) and drop later duplicates.
LC_ALL=C sort -t$'\t' -k1,1 -k2,2nr -k5,5 "$TMP/selected" | awk -F'\t' '
  !seen[$4]++ { print }
' > "$TMP/selected.final"

# --- 5-6. Copy, MANIFEST.tsv, summary ----------------------------------------------
mkdir -p "$DEST"
: > "$TMP/manifest"
while IFS=$'\t' read -r TYPE SZ SUM NAME SRC; do
  mkdir -p "$DEST/$TYPE"
  cp -- "$SRC" "$DEST/$TYPE/$NAME"
  printf '%s\t%s\t%s\t%s\t%s\n' "$TYPE" "$SZ" "$SUM" "$NAME" "$SRC" >> "$TMP/manifest"
done < "$TMP/selected.final"

LC_ALL=C sort -t$'\t' -k1,1 -k4,4 "$TMP/manifest" > "$DEST/MANIFEST.tsv"

tot_files=0 tot_bytes=0
for TYPE in html js css; do
  FILES="$(awk -F'\t' -v t="$TYPE" '$1 == t' "$DEST/MANIFEST.tsv" | wc -l)"
  BYTES="$(awk -F'\t' -v t="$TYPE" '$1 == t { s += $2 } END { printf "%d", s + 0 }' "$DEST/MANIFEST.tsv")"
  printf '%s: %d files, %.2f MiB\n' "$TYPE" "$FILES" "$(awk -v b="$BYTES" 'BEGIN { print b / 1048576 }')"
  tot_files=$((tot_files + FILES)); tot_bytes=$((tot_bytes + BYTES))
done
printf 'total: %d files, %.2f MiB -> %s\n' "$tot_files" \
  "$(awk -v b="$tot_bytes" 'BEGIN { print b / 1048576 }')" "$DEST"
