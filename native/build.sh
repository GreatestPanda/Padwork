#!/bin/sh
# Builds the sound engine. Padwork comes with a ready pw.dll, so this is only needed after changing pw.c.
#   Windows file (from Linux, WSL or MSYS2):  needs x86_64-w64-mingw32-gcc
#   Linux file, for running the tests there:   needs gcc
set -e
cd "$(dirname "$0")"
out=../padwork
if command -v x86_64-w64-mingw32-gcc >/dev/null; then
    x86_64-w64-mingw32-gcc -O2 -w -shared -static -s -Wl,--no-insert-timestamp -o $out/pw.dll pw.c -lwinmm -lole32
    echo "built pw.dll"
fi
if [ "$(uname -s)" = Linux ] && command -v gcc >/dev/null; then
    gcc -O2 -w -shared -fPIC -s -o $out/libpw.so pw.c -lm -lpthread -ldl
    echo "built libpw.so"
fi
