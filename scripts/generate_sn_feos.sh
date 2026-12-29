#!/usr/bin/env bash
# Build Frankfurt FEOS 16.7 in isolation. No network access or writes to FEOS.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
feos=${FEOS_ROOT:-"$HOME/flash-work/issue154/FEOS"}
archive=${FEOS_ARCHIVE:-"$HOME/flash-work/issue134/FEOS.tar.gz"}
stage=$(mktemp -d /tmp/test_heliosk_feos_gen.XXXXXXXX)
export TMPDIR="$stage"
trap 'rm -r -- "$stage"' EXIT
cp -R "$feos/Code" "$stage/Code"
cp "$root/data/feos/sn.dat" "$stage/FEOS_Material-DB.dat"
cd "$stage"
tf=FEOS_TF-Table_1197.dat
if [[ -f "$feos/EOS-Data/$tf" ]]; then
    cp "$feos/EOS-Data/$tf" .
else
    tar -xOf "$archive" "FEOS/EOS-Data/$tf" > "$tf"
fi
echo "3d0c638c2af54ff5af88d83938807d9f8e9b151ca6460d9dc7ad768ad65279df  $tf" | sha256sum -c -
make -C Code -B -j4 libfeos.a CFLAGS="-O3"
"${CXX:-g++}" -std=c++23 -O2 -ICode -I"$root/src" "$root/tools/generate_sn_feos.cpp" Code/libfeos.a -o tin
./tin
# Legacy FEOS errors may call exit(0), so require a complete new table.
test -s sn_pte.bin
mv sn_pte.bin "$root/data/feos/"
