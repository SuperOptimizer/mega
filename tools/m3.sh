#!/bin/sh
# m3.sh: mega M3, the SSL pretraining run, on a training instance: the CMD of nwc's scripts/vast/train.sh (which clones mega at
# TRAIN_REF with its nwc submodule, gives NWC_MCC and NWC_CKPT_DIR=/root/ckpt, re-runs this after a preemption and, with
# TRAIN_RESUME_URL, puts the token file at HF_TOKEN_FILE). From forlindesk2's /data/nwc-vast:
#   TRAIN_RESUME_URL=verditelabs/mega-ckpt TRAIN_JOB=... setsid nohup sh train.sh m3 'sh tools/m3.sh' > m3.log 2>&1 &
# Steps (each safe to repeat):
#   1. build/mega and third_party/nwc's megadv with NWC_MCC;
#   2. the init, scrollprize/dinovol_8um_ps192_102126 teacher_step_640000.pt (public), its size checked (a truncated download
#      loads only part of it);
#   3. resume: megadv resumes from the newest $NWC_CKPT_DIR/ssl-*.nwc; on a fresh instance with TRAIN_RESUME_URL, the newest
#      checkpoint there (M3_NAME/ssl-*.nwc) comes down first;
#   4. `mega feed` in the background (restarted if it ends) into /root/feed: live samples from the open-data bucket, M1 v1
#      degradation, every box read logged to $NWC_CKPT_DIR/boxes.log (pulled with the checkpoints: check it with build/reserved -l);
#   5. megadv train on every GPU (NWC_DEVICES), the global batch M3_G, M3_STEPS global steps (the lr and EMA schedules span them), M3_ARGS added (lr, EMA, ...);
#      checkpoints every 30 min; with TRAIN_RESUME_URL the newest goes up to the repo every 2 h (the one before it then deleted
#      there: one checkpoint kept, plus the final one).
# Env: M3_G (16), M3_SAMPLES (1.2M: the plan's lower target, docs/plan.md M3), M3_STEPS (M3_SAMPLES / M3_G), M3_ARGS (""), M3_NAME (m3), M3_FEED_THREADS (cores - 4), NWC_DEVICES (every GPU).
set -u
cd "$(dirname "$0")/.." || exit 1
G=${M3_G:-16} STEPS=${M3_STEPS:-$((${M3_SAMPLES:-1200000} / ${M3_G:-16}))} NAME=${M3_NAME:-m3} CK=${NWC_CKPT_DIR:-/root/ckpt} R=${TRAIN_RESUME_URL:-}
INIT=/root/init/teacher_step_640000.pt INITSZ=642926527
INITURL=https://huggingface.co/scrollprize/dinovol_8um_ps192_102126/resolve/main/teacher_step_640000.pt
log() { echo "m3 $(date '+%m-%d %H:%M:%S'): $*"; }
mkdir -p "$CK" /root/init /root/feed /root/feedcache
# (a reused instance keeps /root from its last job: an old feed's layout.json and batches, and checkpoints of another run - a worker
#  of m3dc3 resumed 459's and read a layout.json that did not match. The feed is remade; another run's checkpoints are put aside)
for f in /root/feed/layout.json /root/feed/layout.json.tmp /root/feed/s*.bin.zst; do [ -f "$f" ] && rm -f "$f"; done
if [ -f "$CK/.m3name" ] && [ "$(cat "$CK/.m3name")" != "$NAME" ]; then
    mkdir -p "/root/ckpt-old/$(cat "$CK/.m3name")" && for f in "$CK"/ssl-*.nwc; do [ -f "$f" ] && mv "$f" "/root/ckpt-old/$(cat "$CK/.m3name")/"; done
fi
echo "$NAME" > "$CK/.m3name"
export MCUDA_SASS_FALLBACKS=${MCUDA_SASS_FALLBACKS:-$CK/sass-fallbacks.log}   # (a950's audit; comes back with the checkpoints)
# 1. build (the nwc checkout made to match the pin first: a reused instance's clone kept an older nwc - megadv built from it
#    lacked the pin's feed crop and exited 2, "layout.json does not match this run", jobs 467-477)
want=$(git rev-parse HEAD:third_party/nwc) have=$(git -C third_party/nwc rev-parse HEAD 2>/dev/null || echo none)
if [ "$want" != "$have" ]; then
    log "nwc checkout was $have, the pin is $want: updating"
    git submodule update --init third_party/nwc > /dev/null 2>&1 ||
        { git -C third_party/nwc fetch -q origin "$want" && git -C third_party/nwc checkout -q "$want"; }
fi
have=$(git -C third_party/nwc rev-parse HEAD 2>/dev/null || echo none)
[ "$want" = "$have" ] || { log "nwc checkout $have is not the pin $want"; exit 1; }
log "mega $(git rev-parse --short HEAD), nwc $(git -C third_party/nwc rev-parse --short HEAD) (the pin)"
M=$(readlink -f "${NWC_MCC:-/root/mcc}")
make -s -j"$(nproc)" MCC="$M" > /root/m3-build.log 2>&1 && make -s -C third_party/nwc -j"$(nproc)" MCC="$M" build/examples/megadv >> /root/m3-build.log 2>&1 ||
    { log "build failed (/root/m3-build.log)"; tail -20 /root/m3-build.log; exit 1; }
# 2. the init, resumed until whole
for i in 1 2 3 4 5; do
    [ "$(wc -c < "$INIT" 2>/dev/null || echo 0)" = $INITSZ ] && break
    curl -sfL -C - --retry 3 -o "$INIT" "$INITURL" || true
done
[ "$(wc -c < "$INIT")" = $INITSZ ] || { log "init: $(wc -c < "$INIT") of $INITSZ bytes"; exit 1; }
# 3. the token header (from the token file; never in the environment or on a command line) and a fresh instance's resume
HH=/root/.hf_hdr
if [ -n "$R" ] && [ -s "${HF_TOKEN_FILE:-/root/.hf_token}" ]; then
    (umask 077; read -r t < "${HF_TOKEN_FILE:-/root/.hf_token}"; set -- $t; eval "tok=\${$#}"; printf 'Authorization: Bearer %s\n' "$tok" > $HH)
    export HF_HDR=$HH
    if ! ls "$CK"/ssl-*.nwc > /dev/null 2>&1; then
        last=$(sh tools/hfput.sh ls "$R" "$NAME" | grep '/ssl-[0-9]*\.nwc$' | sort | tail -1)
        if [ -n "$last" ]; then
            log "resuming from $R/$last"
            curl -sfL --retry 3 -H @$HH -o "$CK/${last##*/}.part" "https://huggingface.co/$R/resolve/main/$last" &&
                mv "$CK/${last##*/}.part" "$CK/${last##*/}" || { log "cannot fetch $last"; exit 1; }
        else log "nothing in $R/$NAME: from the init"; fi
    fi
fi
trap 'kill $FP $UP 2>/dev/null; rm -f $HH' EXIT
trap 'exit 143' INT TERM   # (the EXIT trap cleans up; a TERM trap alone would run and let the script go on)
# 4. the feed (B = one sample a replica: a file is a micro-batch of NWC_DEVICES samples)
ND=${NWC_DEVICES:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}; [ "$ND" -ge 1 ] || ND=1; export NWC_DEVICES=$ND
TH=${M3_FEED_THREADS:-$(($(nproc) - 4))}; [ "$TH" -ge 4 ] || TH=4
# (M3_FEED_SEED: a fixed feed seed for comparisons; a DiLoCo worker adds its id's hash, so the workers see different samples)
FSEED=${M3_FEED_SEED:-$(date +%s)}
[ -n "${M3_H:-}" ] && [ -n "${M3_FEED_SEED:-}" ] && FSEED=$((FSEED + $(echo "${M3_WID:-$(hostname)}" | cksum | cut -d' ' -f1) % 100000))
( while :; do
    build/mega feed data/sslsources.tsv /root/feed --b "$ND" --k 1 --queue 32 --pool 48 --threads "$TH" --fetch 8 \
        --deg data/degmodel-v1.json --cache /root/feedcache --log "$CK/boxes.log" --seed "$FSEED" >> /root/feed.log 2>&1
    echo "m3: feed ended ($?), restarting" >> /root/feed.log; sleep 5
  done ) &
FP=$!
# 5d. multi-instance (M3_H set: DiLoCo-style rounds; tools/m3merge.sh on forlindesk2 makes each round's global weights): this
#     instance is one worker (M3_WID, default the hostname). A round: the newest global weights R/NAME/global-NNNNNN.nwc (round g)
#     patched into this worker's own checkpoint (its optimiser moments kept; a fresh worker starts from them bare), megadv to step
#     (g + 1) H (--until; the schedules span M3_STEPS, each worker's share of the run), its delta (mega diloco delta: bf16, zstd) up
#     as R/NAME/delta-NNNNNN-WID.dz, then the next global awaited. A worker that joins late or misses a round takes the newest.
#     Round 0's weights: the first worker with none to fetch makes them (megadv --until 0 --save-start 1) and uploads global-000000.
if [ -n "${M3_H:-}" ]; then
    [ -n "$R" ] && [ -r "$HH" ] || { log "M3_H needs TRAIN_RESUME_URL and the token"; exit 1; }
    H=$M3_H WID=${M3_WID:-$(hostname)} MD=third_party/nwc/build/examples/megadv
    hls() { sh tools/hfput.sh ls "$R" "$NAME" 2>/dev/null; }
    newest() { hls | sed -n 's|.*/global-0*\([0-9][0-9]*\)\.nwc$|\1|p; s|.*/global-000000\.nwc$|0|p' | sort -n | tail -1; }
    get() { curl -sfL --retry 3 -H @$HH -o "$2.part" "https://huggingface.co/$R/resolve/main/$1" && mv "$2.part" "$2"; }
    rmck() { for f in "$CK"/ssl-*.nwc; do [ -f "$f" ] && [ "$f" != "$1" ] && rm -f "$f"; done; }
    g=$(newest)
    if [ -z "$g" ]; then
        log "round 0: no global weights yet: making them"
        env -u TRAIN_RESUME_URL NWC_CKPT_DIR=/root/g0 MEGA_RUN=$NAME $MD train "$INIT" --global "$G" --steps "$STEPS" --until 0 --save-start 1 ${M3_ARGS:-} > /root/g0.log 2>&1 &&
            build/mega diloco init /root/g0/ssl-00000000.nwc /root/global.nwc && [ -z "$(newest)" ] &&
            sh tools/hfput.sh "$R" "$NAME/global-000000.nwc" /root/global.nwc >> /root/m3-up.log 2>&1 || { log "round 0 failed (/root/g0.log)"; exit 1; }
    fi
    while :; do
        g=$(newest); [ -n "$g" ] || { sleep 30; continue; }
        [ $((g * H)) -lt "$STEPS" ] || { log "round $g: the run's $STEPS steps are done"; break; }
        get "$NAME/global-$(printf %06d "$g").nwc" /root/global.nwc || { log "round $g: cannot fetch the global weights"; sleep 30; continue; }
        tgt=$CK/ssl-$(printf %08d $((g * H))).nwc loc=$(ls "$CK"/ssl-*.nwc 2>/dev/null | sort | tail -1)
        if [ -n "$loc" ]; then build/mega diloco patch "$loc" /root/global.nwc "$tgt.new" > /dev/null && mv "$tgt.new" "$tgt" || exit 1
        else cp /root/global.nwc "$tgt"; fi
        rmck "$tgt"
        end=$(((g + 1) * H)); [ "$end" -le "$STEPS" ] || end=$STEPS
        log "round $g: steps $((g * H)) -> $end"
        # (the train log's probes and errors to the job log while the round runs: a stuck worker shows why)
        ( tail -n 0 -F /root/m3-train.log 2>/dev/null | grep --line-buffered -E '"probe"|rror|waiting|nan |out of memory' | sed -u "s/^/m3 round $g live: /" | cut -c1-200 ) &
        TP=$!
        # shellcheck disable=SC2086
        env -u TRAIN_RESUME_URL MEGA_RUN=$NAME $MD train "$INIT" --feed /root/feed --global "$G" --steps "$STEPS" --until "$end" --ckpt-min 100000 ${M3_ARGS:-} \
            >> /root/m3-train.log 2>&1 || { log "round $g: megadv exit $?"; kill $TP 2>/dev/null; tail -n 6 /root/m3-train.log | cut -c1-200 | sed "s/^/m3 round $g: /"
            { echo "NWC_DEVICES=${NWC_DEVICES:-} ND=$ND"; ls -la /root/feed | head -5; tr -d '\n' < /root/feed/layout.json | cut -c1-900; echo; } | sed "s/^/m3 round $g dbg: /"; exit 1; }
        kill $TP 2>/dev/null
        grep '^step ' /root/m3-train.log | tail -n $((end - g * H)) | sed "s/^/m3 round $g: /" | cut -c1-160   # (MEGADV_VERBOSE=1: the round's losses)
        f=$CK/ssl-$(printf %08d "$end").nwc
        [ -f "$f" ] || { log "round $g: no $f"; exit 1; }
        build/mega diloco delta /root/global.nwc "$f" /root/delta.dz | sed "s/^/m3 round $g: /"
        [ "$(newest)" = "$g" ] && sh tools/hfput.sh "$R" "$NAME/delta-$(printf %06d "$g")-$WID.dz" /root/delta.dz >> /root/m3-up.log 2>&1 ||
            log "round $g: delta not sent (the round moved on, or the upload failed)"
        while [ "$(newest)" = "$g" ]; do sleep 30; done
    done
    exit 0
fi
# 5. checkpoint uploads: the newest every 2 h, once it has stopped growing; the previous upload then deleted
UP=
if [ -n "$R" ] && [ -r "$HH" ]; then
    ( prev=""; while sleep 7200; do
        f=$(ls "$CK"/ssl-*.nwc 2>/dev/null | sort | tail -1); [ -n "$f" ] || continue
        [ "$NAME/${f##*/}" = "$prev" ] && continue
        s1=$(wc -c < "$f"); sleep 60; [ -f "$f" ] && [ "$(wc -c < "$f")" = "$s1" ] || continue
        if sh tools/hfput.sh "$R" "$NAME/${f##*/}" "$f" >> /root/m3-up.log 2>&1; then
            [ -n "$prev" ] && sh tools/hfput.sh rm "$R" "$prev" >> /root/m3-up.log 2>&1
            prev=$NAME/${f##*/}
        fi
      done ) &
    UP=$!
fi
log "train: $ND GPUs, global batch $G, $STEPS steps, args: ${M3_ARGS:-none}"
# shellcheck disable=SC2086
# (TRAIN_RESUME_URL unset for megadv: it would read it as one checkpoint's URL; the resume is done above, into $CK)
env -u TRAIN_RESUME_URL MEGA_RUN=$NAME third_party/nwc/build/examples/megadv train "$INIT" --feed /root/feed --global "$G" --steps "$STEPS" --ckpt-min 30 ${M3_ARGS:-}
rc=$?
log "train ended, exit $rc"
f=$(ls "$CK"/ssl-*.nwc 2>/dev/null | sort | tail -1)
[ -n "$R" ] && [ -n "$f" ] && [ -r "$HH" ] && sh tools/hfput.sh "$R" "$NAME/${f##*/}" "$f"
exit $rc
