/* status lines for the desk status page (agreed with ad5a, 2026-12-11): one append-only JSONL file a run,
   $MEGA_STATUS_DIR/RUN.jsonl (default $MEGA_DATA/status, or ./status without that), one object a line, flushed at once.
   Always: t, run, kind, event (start | step | ckpt | probe | end | error); plus host, and nwcq (the scheduler's NWCQ_JOB) when set;
   the caller adds the rest (step, of, loss, sps, mvox_s, lr, gpu_s, vram_gb, ckpt, scores, cfg, msg) as a JSON fragment.
   RUN = KIND-YYYYMMDD-HHMMSS-host, characters kept to [A-Za-z0-9._-]. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "mega.h"

#ifndef MEGA_SHA
#define MEGA_SHA ""
#endif
#ifndef NWC_SHA
#define NWC_SHA ""
#endif
static FILE *sf;
static int sargc;
static char **sargv;

/* the start line also carries argv, the build's shas (mega, nwc), parent (MEGA_PARENT) and data (MEGA_DATA: a JSON object of
   manifest name -> sha256), for the coordinator's run tracker */
void status_argv(int argc, char **argv) { sargc = argc, sargv = argv; }
static char srun[160], skind[32], shost[96];

static void clean(char *s)
{
    for (; *s; s++)
        if (!((*s >= 'A' && *s <= 'Z') || (*s >= 'a' && *s <= 'z') || (*s >= '0' && *s <= '9') || *s == '.' || *s == '_' || *s == '-')) *s = '-';
}

void status_open(const char *kind, const char *name)
{
    char h[64] = "host", ts[32];
    gethostname(h, sizeof h - 1);
    const char *g = getenv("CUDA_VISIBLE_DEVICES");
    snprintf(shost, sizeof shost, "%s%s%s", h, g && *g ? ":gpu" : "", g && *g ? g : "");
    const time_t now_ = time(nullptr);
    strftime(ts, sizeof ts, "%Y%m%d-%H%M%S", localtime(&now_));
    if (name && *name) snprintf(srun, sizeof srun, "%s", name);
    else snprintf(srun, sizeof srun, "%s-%s-%s", kind, ts, h);
    clean(srun);
    snprintf(skind, sizeof skind, "%s", kind);
    const char *d = getenv("MEGA_STATUS_DIR");
    char dd[1024];
    if (!d && (d = getenv("MEGA_DATA")) && *d) snprintf(dd, sizeof dd, "%s/status", d), d = dd;
    if (!d || !*d) d = "status";
    mkdir(d, 0775);
    char p[512];
    snprintf(p, sizeof p, "%s/%s.jsonl", d, srun);
    sf = fopen(p, "a");
}

/* one line: EVENT, then FMT (printf) giving the extra fields as `"k": v, ...` (or nullptr) */
void status_line(const char *event, const char *fmt, ...)
{
    if (!sf) return;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    fprintf(sf, "{\"t\": %.1f, \"run\": \"%s\", \"kind\": \"%s\", \"event\": \"%s\", \"host\": \"%s\"", (double)ts.tv_sec + ts.tv_nsec * 1e-9, srun, skind,
            event, shost);
    const char *q = getenv("NWCQ_JOB");
    if (q && *q) fprintf(sf, ", \"nwcq\": \"%s\"", q);
    if (!strcmp(event, "start")) {
        fputs(", \"argv\": [", sf);
        for (int i = 0; i < sargc; i++) {
            fputc('"', sf);
            for (const char *c = sargv[i]; *c; c++) {
                if (*c == '"' || *c == '\\') fputc('\\', sf);
                if ((unsigned char)*c >= 0x20) fputc(*c, sf);
            }
            fprintf(sf, "\"%s", i + 1 < sargc ? ", " : "");
        }
        fprintf(sf, "], \"shas\": {\"mega\": \"%s\", \"nwc\": \"%s\"}", MEGA_SHA, NWC_SHA);
        const char *pa = getenv("MEGA_PARENT"), *da = getenv("MEGA_DATA");
        fprintf(sf, ", \"parent\": \"%s\"", pa ? pa : "");
        if (da && *da == '{') fprintf(sf, ", \"data\": %s", da);
    }
    if (fmt) {
        va_list ap;
        va_start(ap, fmt);
        fputs(", ", sf);
        vfprintf(sf, fmt, ap);
        va_end(ap);
    }
    fputs("}\n", sf);
    fflush(sf);
}
