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
export MCUDA_SASS_FALLBACKS=${MCUDA_SASS_FALLBACKS:-$CK/sass-fallbacks.log}   # (a950's audit; comes back with the checkpoints)
# 1. build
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
trap 'kill $FP $UP 2>/dev/null; rm -f $HH' EXIT INT TERM
# 4. the feed (B = one sample a replica: a file is a micro-batch of NWC_DEVICES samples)
ND=${NWC_DEVICES:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}; [ "$ND" -ge 1 ] || ND=1; export NWC_DEVICES=$ND
TH=${M3_FEED_THREADS:-$(($(nproc) - 4))}; [ "$TH" -ge 4 ] || TH=4
( while :; do
    build/mega feed data/sslsources.tsv /root/feed --b "$ND" --k 1 --queue 32 --pool 48 --threads "$TH" --fetch 8 \
        --deg data/degmodel-v1.json --cache /root/feedcache --log "$CK/boxes.log" --seed "$(date +%s)" >> /root/feed.log 2>&1
    echo "m3: feed ended ($?), restarting" >> /root/feed.log; sleep 5
  done ) &
FP=$!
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
