#!/bin/sh
# m3merge.sh NAME N [WAIT] (forlindesk2, CPU, niced): the outer loop of mega's multi-instance M3 (tools/m3.sh with M3_H; src/diloco.c).
# Watches verditelabs/mega-ckpt/NAME: once round g has N worker deltas (delta-NNNNNN-WID.dz), or a quorum (below) and WAIT seconds
# (default 900) have passed since the first came, it merges them (mega diloco merge: outer Nesterov, M3_OUTER_LR 0.7, M3_OUTER_MU 0.9,
# the momentum kept as mom-NNNNNN.nwc) into global-(g+1), uploads it, then deletes round g's deltas, the global before it and the old
# momentum. Late deltas of a finished round are deleted unread. Restartable: the state is the repo's listing. Logs to stdout.
# The token: HF_HDR (an "Authorization: Bearer" header file, mode 600), made from ~/huggingface here when unset.
set -u
NAME=${1:?NAME} N=${2:?N workers} WAIT=${3:-900} R=verditelabs/mega-ckpt
# quorum: a round merges at N deltas, or at Q (M3_QUORUM, default half of N rounded up, at least 2, at most N) once WAIT has passed;
# below Q it keeps waiting, and only after M3_QUORUM_WAIT (default 4 WAIT) merges what it has, logged "BELOW QUORUM"
Q=${M3_QUORUM:-$(((N + 1) / 2))}; [ "$Q" -ge 2 ] || Q=2; [ "$Q" -le "$N" ] || Q=$N
QW=${M3_QUORUM_WAIT:-$((4 * WAIT))}
cd "$(dirname "$0")/.." || exit 1
M=build/mega W=/data/mega/m3merge/$NAME
mkdir -p "$W"
if [ -z "${HF_HDR:-}" ]; then
    HF_HDR=$W/.hf_hdr
    (umask 077; printf 'Authorization: Bearer %s\n' "$(tr -d '\n' < "$HOME/huggingface")" > "$HF_HDR")
    trap 'rm -f "$W/.hf_hdr"' EXIT
    trap 'exit 143' INT TERM
fi
export HF_HDR
log() { echo "m3merge $(date '+%m-%d %H:%M:%S'): $*"; }
get() { curl -sfL --retry 3 -H @"$HF_HDR" -o "$2.part" "https://huggingface.co/$R/resolve/main/$1" && mv "$2.part" "$2"; }
first="" fg="" wq=""
while :; do
    L=$(sh tools/hfput.sh ls "$R" "$NAME" 2>/dev/null) || { sleep 60; continue; }
    g=$(echo "$L" | sed -n 's|.*/global-\([0-9]*\)\.nwc$|\1|p' | sort | tail -1)
    [ -n "$g" ] || { sleep 60; continue; }
    gi=$(expr "$g" + 0)
    ds=$(echo "$L" | grep "/delta-$g-.*\.dz$")
    for old in $(echo "$L" | grep '/delta-[0-9]*-.*\.dz$' | grep -v "/delta-$g-"); do
        log "late delta $old: deleted"; sh tools/hfput.sh rm "$R" "$old"
    done
    n=$(echo "$ds" | grep -c .)
    [ "$n" -gt 0 ] || { first="" fg=""; sleep 60; continue; }
    [ "$fg" = "$g" ] || { first=$(date +%s) fg=$g; log "round $gi: first delta"; }
    el=$(($(date +%s) - first)) bq=""
    if [ "$n" -lt "$N" ]; then
        [ "$el" -ge "$WAIT" ] || { sleep 30; continue; }
        if [ "$n" -lt "$Q" ]; then
            [ "$el" -ge "$QW" ] || { [ "$wq" = "$g" ] || { log "round $gi: $n of $N deltas, below the quorum $Q: waiting (up to ${QW} s)"; wq=$g; }; sleep 30; continue; }
            bq=" BELOW QUORUM"
        fi
    fi
    log "round $gi: merging $n of $N deltas (quorum $Q)$bq: $(echo "$ds" | sed 's|.*/delta-[0-9]*-||; s|\.dz$||' | tr '\n' ' ')"
    get "$NAME/global-$g.nwc" "$W/global.nwc" || { sleep 60; continue; }
    mo=$(echo "$L" | sed -n 's|.*/\(mom-[0-9]*\.nwc\)$|\1|p' | sort | tail -1)
    MP=-
    [ -n "$mo" ] && get "$NAME/$mo" "$W/mom.nwc" && MP=$W/mom.nwc
    set --
    k=0
    for d in $ds; do k=$((k + 1)); get "$d" "$W/d$k.dz" && set -- "$@" "$W/d$k.dz"; done
    [ $# -gt 0 ] || { sleep 60; continue; }
    nx=$(printf %06d $((gi + 1)))
    nice -n 19 $M diloco merge "$W/global.nwc" "$MP" "$W/next.nwc" "$W/nextmom.nwc" --lr "${M3_OUTER_LR:-0.7}" --mu "${M3_OUTER_MU:-0.9}" "$@" || { log "merge failed"; exit 1; }
    # (the global weights first: a restart after a failed momentum upload reuses the older momentum, never a newer one)
    sh tools/hfput.sh "$R" "$NAME/global-$nx.nwc" "$W/next.nwc" || { log "upload failed"; sleep 60; continue; }
    sh tools/hfput.sh "$R" "$NAME/mom-$nx.nwc" "$W/nextmom.nwc" || log "momentum upload failed: the next round starts it afresh"
    log "round $((gi + 1)): global weights up"
    for d in $ds; do sh tools/hfput.sh rm "$R" "$d"; done
    [ -n "$mo" ] && sh tools/hfput.sh rm "$R" "$NAME/$mo"
    [ "$gi" -gt 0 ] && sh tools/hfput.sh rm "$R" "$NAME/global-$(printf %06d $((gi - 1))).nwc"
    for k2 in $(seq 1 $k); do rm -f "$W/d$k2.dz"; done
done
