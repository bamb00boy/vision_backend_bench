#!/usr/bin/env bash
# The UML diagrams of docs/diagrams/ are made here: each .puml file is turned into an .svg image of
# the same name by PlantUML. Nothing is installed or downloaded: Java and PlantUML are taken from
# wherever they're found on this computer, and the script ends with a message if they aren't.
#
#   ./scripts/render_diagrams.sh                  all of the diagrams
#   ./scripts/render_diagrams.sh structure ...    only those named
#
# Java is looked for in $VBB_JAVA, then $JAVA_HOME, then the PATH, then conda's package cache.
# PlantUML's jar is looked for in $VBB_PLANTUML, then in the PlantUML extension of VS Code
# (jebbs.plantuml), in which it's included. Graphviz isn't needed: the layout is made by PlantUML's
# own engine (see docs/diagrams/style.iuml). The images kept in the repository were made with
# PlantUML 1.2024.3 and Java 25; with another version, the layout may differ a little.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIAGRAMS="$ROOT/docs/diagrams"

fail() {
  echo "render_diagrams: $*" >&2
  exit 1
}

# The last of the files that match a pattern (the newest version, by name), if there are any.
last_of() {
  local found="" f
  for f in "$@"; do
    if [ -e "$f" ]; then found="$f"; fi
  done
  echo "$found"
}

# macOS has a "java" of its own that only says that Java isn't installed, so each is tried.
JAVA=""
for candidate in "${VBB_JAVA:-}" "${JAVA_HOME:+$JAVA_HOME/bin/java}" "$(command -v java || true)" \
  "$(last_of "${CONDA_PREFIX:-/nowhere}"/pkgs/openjdk-*/lib/jvm/bin/java)" \
  "$(last_of /opt/anaconda3/pkgs/openjdk-*/lib/jvm/bin/java)" \
  "$(last_of "$HOME"/{anaconda3,miniconda3,miniforge3}/pkgs/openjdk-*/lib/jvm/bin/java)"; do
  if [ -n "$candidate" ] && "$candidate" -version >/dev/null 2>&1; then
    JAVA="$candidate"
    break
  fi
done
[ -n "$JAVA" ] || fail "no Java was found (its path can be given as VBB_JAVA=...)"

PLANTUML="${VBB_PLANTUML:-$(last_of "$HOME"/.vscode/extensions/jebbs.plantuml-*/plantuml.jar)}"
[ -n "$PLANTUML" ] && [ -f "$PLANTUML" ] ||
  fail "no PlantUML was found (the path of plantuml.jar can be given as VBB_PLANTUML=...)"

files=()
if [ $# -gt 0 ]; then
  for name in "$@"; do
    file="$DIAGRAMS/$(basename "$name" .puml).puml"
    [ -f "$file" ] || fail "there's no such diagram: $file"
    files+=("$file")
  done
else
  files=("$DIAGRAMS"/*.puml)
fi

echo "==> $("$JAVA" -Djava.awt.headless=true -jar "$PLANTUML" -version | head -n 1), $JAVA"
# A diagram with an error makes PlantUML's exit code one other than 0. The source isn't put into the
# images (-nometadata), so that they're changed only when the diagrams are.
"$JAVA" -Djava.awt.headless=true -jar "$PLANTUML" -tsvg -charset UTF-8 -nometadata "${files[@]}" ||
  fail "a diagram couldn't be made (its image holds the error)"
for file in "${files[@]}"; do
  image="${file%.puml}.svg"
  # The text is laid out in Helvetica; where that isn't found, a font of the same widths is asked for.
  perl -pi -e 's/font-family="Helvetica"/font-family="Helvetica, Arial, sans-serif"/g' "$image"
  echo "    docs/diagrams/$(basename "$image")"
done
