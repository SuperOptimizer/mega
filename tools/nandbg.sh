#!/bin/sh
# nandbg.sh (a training instance, coord -k train, as tools/m3.sh): job 415's NaN bisected. megadv train with MEGADV_CROPS=2 at
# G8 went non-finite from step 2 on a 5060 Ti (NWC_VRAM=15000M) while CPU runs of the same flow stayed finite. Each arm runs a
# few steps from a fresh checkpoint dir and prints its step lines; the arms differ by one flag each from the base (415's config).
# Env: ARMS (default: base syn g1 dil fp8 s128c s128n; also nan v14 v155 pchk sslb, and x:NAME:VAR=V,VAR=V for any env at G1), STEPS_TO (3).
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "nandbg $(date '+%H:%M:%S'): $*"; }
INIT=/root/init/teacher_step_640000.pt INITSZ=642926527
INITURL=https://huggingface.co/scrollprize/dinovol_8um_ps192_102126/resolve/main/teacher_step_640000.pt
NDR=/root/nd/$(date +%s)   # (this job's own: a reused instance keeps the last job's arms, whose checkpoints megadv would resume)
mkdir -p /root/init "$NDR/feed" /root/feedcache
want=$(git rev-parse HEAD:third_party/nwc)   # (the nwc checkout checked against the pin and logged)
[ "$(git -C third_party/nwc rev-parse HEAD 2>/dev/null)" = "$want" ] || { log "nwc checkout was $(git -C third_party/nwc rev-parse HEAD 2>/dev/null), the pin $want"
    git submodule update --init third_party/nwc > /dev/null 2>&1 || { git -C third_party/nwc fetch -q origin "$want" && git -C third_party/nwc checkout -q "$want"; }; }
[ "$(git -C third_party/nwc rev-parse HEAD 2>/dev/null)" = "$want" ] || { log "nwc is not the pin"; exit 1; }
M=$(readlink -f "${NWC_MCC:-/root/mcc}")
make -s -j"$(nproc)" MCC="$M" > $NDR/build.log 2>&1 && make -s -C third_party/nwc -j"$(nproc)" MCC="$M" build/examples/megadv >> $NDR/build.log 2>&1 ||
    { log "build failed"; tail -20 $NDR/build.log; exit 1; }
for i in 1 2 3 4 5; do
    [ "$(wc -c < "$INIT" 2>/dev/null || echo 0)" = $INITSZ ] && break
    curl -sfL -C - --retry 3 -o "$INIT" "$INITURL" || true
done
[ "$(wc -c < "$INIT")" = $INITSZ ] || { log "init incomplete"; exit 1; }
log "mega $(git rev-parse --short HEAD), nwc $(git -C third_party/nwc rev-parse --short HEAD), built, init ok"
TH=$(($(nproc) - 4)); [ "$TH" -ge 4 ] || TH=4
( while :; do
    build/mega feed data/sslsources.tsv $NDR/feed --b 1 --k 1 --queue 32 --pool 48 --threads "$TH" --fetch 8 \
        --deg data/degmodel-v1.json --cache /root/feedcache --log $NDR/boxes.log --seed 1 >> $NDR/feed.log 2>&1
    sleep 5
  done ) &
FP=$!
trap 'kill $FP 2>/dev/null' EXIT
trap 'exit 143' INT TERM
MD=third_party/nwc/build/examples/megadv
XA="--lr 7.0711e-6 --min-lr 7.0711e-7 --mom0 0.996995 --mom1 0.996995 --warmup 30"
U=${STEPS_TO:-3}
export NWC_VRAM=${NWC_VRAM:-15000M} MEGADV_VERBOSE=1 MCUDA_DRIVER=${MCUDA_DRIVER:-libcuda}
# arm NAME ENV... -- ARGS...: a fresh run to step U
arm() {
    n=$1; shift
    e=""; while [ $# -gt 0 ] && [ "$1" != -- ]; do e="$e $1"; shift; done; [ $# -gt 0 ] && shift
    d=$NDR/$n; mkdir -p "$d"
    if [ -n "${PRE:-}" ]; then cp "$PRE" "$d/ssl-00000000.nwc"; fi
    t0=$(date +%s)
    # shellcheck disable=SC2086
    log "arm $n: start"
    : > "$d/log"; ( tail -n 0 -F "$d/log" 2>/dev/null | grep --line-buffered -E '^step |nancheck|rror|nwc plan' | cut -c1-200 |
        while IFS= read -r l; do echo "  $n live $(date +%H:%M:%S): $l"; done ) & TP=$!
    FL=""; if [ -n "${FEEDLOG:-}" ]; then   # (each feed batch megadv takes - it deletes them - with the time, for rec per sample)
        ( prev=""; while :; do cur=$(ls "$NDR/feed" 2>/dev/null | grep '\.bin\.zst$' | sort)
            for f in $prev; do echo "$cur" | grep -qx "$f" || echo "$f"; done; prev=$cur; sleep 0.5; done > "$d/took" ) & FL=$!; fi
    env -u TRAIN_RESUME_URL NWC_CKPT_DIR=$d $e $MD train "$INIT" --global 8 --steps 300 $XA --until "$U" --ckpt-min 100000 "$@" >> "$d/log" 2>&1
    rc=$?; sleep 1; kill $TP $FL 2>/dev/null
    [ -n "${MEMREP:-}" ] && { awk '/^nwc mem \((un)?planned\)/{p=1} p && /^nwc mem/' "$d/log" | grep -E '^nwc mem \(|bf16|e4m3|rec|stashed by format' | sort -u | head -n 80 | cut -c1-220 | sed "s/^/  $n mem: /"; }
    if [ -n "${FEEDLOG:-}" ] && grep -q '^mb ' "$d/log"; then   # each micro-batch's rec and its sample (megadv MEGADV_VERBOSE=2), named from boxes.log
        cp "$NDR/boxes.log" "$d/boxes.log" 2>/dev/null
        awk -v bf="$d/boxes.log" -v n="$n" 'BEGIN { while ((getline l < bf) > 0) { split(l, a, " "); if (a[1] == "sample") { s = a[2]; sub(/^sample [0-9]+ [0-9]+: /, "", l); src[s] = l } } }
            /^mb / { f = $NF; sub(/^s0*/, "", f); sub(/\..*/, "", f); if (f == "") f = "0"; for (i = 1; i < NF; i++) if ($i == "rec") r = $(i + 1); else if ($i == "up") u = $(i + 1)
                     printf "  %s mb %s rec %s up %s: s%s %s\n", n, $2, r, u, f, ((f in src) ? src[f] : "?") }' "$d/log"
    elif [ -n "${FEEDLOG:-}" ]; then   # each step's rec and the samples it read (G8: 8 files a step, taken in name order), named from boxes.log
        cp "$NDR/boxes.log" "$d/boxes.log" 2>/dev/null
        grep -E '^step ' "$d/log" | awk '{for (i = 1; i < NF; i++) if ($i == "rec") print $2, $(i + 1)}' > "$d/rec"
        sed 's/^s0*\([0-9][0-9]*\)\..*/\1/' "$d/took" | awk -v rf="$d/rec" -v bf="$d/boxes.log" -v n="$n" '
            BEGIN { while ((getline l < bf) > 0) { split(l, a, " "); if (a[1] == "sample") { sub(/^sample [0-9]+ [0-9]+: /, "", l); src[a[2]] = l } }
                    while ((getline l < rf) > 0) { split(l, a, " "); rec[a[1]] = a[2] } }
            { st = int((NR - 1) / 8) + 1; ids[st] = ids[st] " s" $1 "(" (($1 in src) ? src[$1] : "?") ")" }
            END { for (st = 1; st in ids; st++) printf "  %s step %d rec %s:%s\n", n, st, rec[st], ids[st] }' | cut -c1-900
    fi
    log "arm $n [$e ] $*: rc $rc, $(($(date +%s) - t0)) s"
    grep -E '^step |nancheck|rror|resumed' "$d/log" | head -n "${HEADN:-16}" | cut -c1-200 | sed "s/^/  $n: /"
    [ $rc = 0 ] || tail -n 4 "$d/log" | cut -c1-200 | sed "s/^/  $n: /"
}
FEED="--feed $NDR/feed"
for a in ${ARMS:-base syn g1 dil fp8 s128c s128n}; do
    case $a in
    base) arm base MEGADV_CROPS=2 -- $FEED ;;                                      # job 415: CROPS, G8, the feed, the init
    rec) FEEDLOG=1 MEMREP=1 arm rec MEGADV_CROPS=2 NWC_MEM_REPORT=2 MEGADV_VERBOSE=2 -- $FEED ;;   # base with the batches taken and the plan's formats (501's rec jump)
    syn) arm syn MEGADV_CROPS=2 -- ;;                                              # synthetic views
    g1) arm g1 MEGADV_CROPS=2 -- $FEED --global 1 ;;                               # one micro-batch a step
    dil) env -u TRAIN_RESUME_URL NWC_CKPT_DIR=$NDR/g0 MEGADV_CROPS=2 $MD train "$INIT" --global 8 --steps 300 $XA --until 0 --save-start 1 > $NDR/g0.log 2>&1 &&
             build/mega diloco init $NDR/g0/ssl-00000000.nwc $NDR/global.nwc &&
             PRE=$NDR/global.nwc arm dil MEGADV_CROPS=2 -- $FEED ;;             # from round-0 global weights (DiLoCo)
    fp8) arm fp8 MEGADV_CROPS=2 NWC_CONV_FP8=1 -- $FEED ;;
    once0) arm once0 MEGADV_CROPS=2 MEGADV_TEACHER_ONCE=0 -- $FEED ;;              # the teacher in both programs
    s128c) arm s128c MEGADV_CROPS=2 -- --gside 128 --lside 64 ;;                   # smaller views, CROPS ...
    s128n) arm s128n MEGADV_CROPS=0 -- --gside 128 --lside 64 ;;                   # ... and the plain step at the same size
    nan) U=2 arm nan MEGADV_CROPS=2 NWC_NANCHECK=1 NWC_GRAPH=0 -- --global 1 ;;   # the first kernel writing a non-finite f32
    nanf) U=2 arm nanf MEGADV_CROPS=2 NWC_NANCHECK=1 NWC_GRAPH=0 -- $FEED --global 1 ;;   # the same on the feed (job 432's g1, which fit)
    v14) arm v14 MEGADV_CROPS=2 NWC_VRAM=14000M -- --global 1 ;;                  # another memory plan
    v155) arm v155 MEGADV_CROPS=2 NWC_VRAM=15500M -- --global 1 ;;
    pchk) U=2 arm pchk MEGADV_CROPS=2 NWC_PLAN_CHECK=1 -- --global 1 ;;           # the plan's versions checked
    sslb) d=$NDR/sslb; mkdir -p $d; MEGADV_CROPS=2 $MD ssl "$INIT" --batch 1 > $d/log 2>&1   # ssl()'s bench, the same views
          log "arm sslb: rc $?"; grep -E '^step |^megadv ssl|rror' $d/log | head -n 10 | cut -c1-200 | sed "s/^/  sslb: /" ;;
    x:*) n=${a#x:}; n=${n%%:*}; ev=$(echo "${a#x:*:}" | tr , ' ')                # x:NAME:VAR=V,VAR=V : G1 at 192 with those set
         # shellcheck disable=SC2086
         arm "$n" MEGADV_CROPS=2 $ev -- --global 1 ;;
        esac
done
log done
