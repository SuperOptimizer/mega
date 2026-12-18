#!/bin/sh
# tools/vcshim.sh [MCC]: tools/libvcshim.so (volcomp for tools/vccodec.py) and tools/zvc, from nwc's third_party/volcomp/volcomp.h.
# libc.so.6 named directly: mcc's -shared otherwise records "libc.so" (a linker script), which dlopen refuses.
D=$(cd "$(dirname "$0")" && pwd)
M=${1:-${MCC:-mcc}}
V=$D/../third_party/nwc/third_party/volcomp
E=$(dirname "$(readlink -f "$(command -v "$M")")")/linux-x64/ext
$M -O2 -shared -fPIC -I"$V" "$D/vcshim.c" -o "$D/libvcshim.so" -nostdlib /lib/x86_64-linux-gnu/libc.so.6 -lm &&
$M -O2 -I"$V" -I"$E/include" "$D/zvc.c" -o "$D/zvc" -L"$E/lib" -lzstd -lpthread -lm
