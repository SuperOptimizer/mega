# mega for microbuild (github.com/SuperOptimizer/microbuild): the Makefile's commands, so the same bytes. The Makefile
# shims to it when microbuild is installed: it builds nwc's library first (nwc's own make, as before), then runs
#   microbuild :default          build/reserved, build/mega, build/uw (out/... .exe on Windows)
#   microbuild test :reserved_test
# MEGA_SHA / NWC_SHA: the shas the binary reports, from git (the Makefile passes them; by hand: env).
# on Windows (the install has an mcc.exe) everything goes to out/ instead: a Windows directory cannot hold both BUILD and build
MCC = env("MCC", env("HOME") + "/.local/mcc/" + ("mcc.exe" if exists(env("HOME") + "/.local/mcc/mcc.exe") else "mcc"))
WIN = exists(dir(MCC) + "mcc.exe")
OUT = "out" if WIN else "build"
workspace(out = OUT)
HOST = "windows-x64" if WIN else "linux-x64"
NWC = env("NWC", "third_party/nwc")
AUG = "third_party/augmentations"
CUDA = env("CUDA", dir(MCC) + "cuda")
EXT = env("EXT", dir(MCC) + HOST + "/ext" if exists(dir(MCC) + HOST + "/ext/lib/libblosc.a") else env("HOME") + "/.local/mcc/" + HOST + "/ext")
CFLAGS = ["-static", "-std=c23", "-Wall", "-Wextra", "-Wconversion", "-Werror", "-O2", "-march=native", "-ffast-math", "-g", "-pthread",
          "-D_GNU_SOURCE", "-MMD", "-Isrc", "-I" + NWC + "/include", "-I" + NWC + "/third_party/volcomp", "-I" + AUG + "/include", "-isystem", CUDA + "/include", "-isystem", EXT + "/include"]
NWCLIB = NWC + "/" + OUT + "/libnwc.a"
LIBS = ["-L" + CUDA + "/lib64", "-L" + EXT + "/lib", "-lcudart", "-lblosc", "-lzstd", "-llz4", "-lz", "-lm", "-lpthread"]

c_binary(name = "reserved", cc = MCC, onestep = True, srcs = ["tools/reserved.c"],
         copts = ["-std=c23", "-Wall", "-Wextra", "-Wconversion", "-Werror", "-O2", "-g", "-D_GNU_SOURCE"],
         link = ["$cc", "$copts", "$srcs", "-o", "$out"])
c_binary(name = "mega", cc = MCC, onestep = True, srcs = ["src/mega.c", "src/resenc.c", "src/afv.c", "src/pair.c", "src/status.c", "src/feed.c", "src/infer.c", "src/stream.c", "src/sheets.c", "src/sheetink.c", "src/scanstat.c", "src/diloco.c", "src/allow.c", "src/aug2.c", "src/unet2.c", "src/distill.c", "src/ft2.c", "src/infer2.c", "src/infer2h.c",
                                         AUG + "/src/crush.c", AUG + "/src/deform.c", AUG + "/src/volume.c"],
         inputs = glob(["src/*.h", AUG + "/include/aug/*.h"]) + [NWCLIB],
         copts = CFLAGS + ["-DMEGA_SHA=\"" + env("MEGA_SHA", "") + "\"", "-DNWC_SHA=\"" + env("NWC_SHA", "") + "\""],
         linkopts = [NWCLIB] + LIBS)
UWSRC = ["tools/uw/uw.c", "tools/uw/uwsync.c", "tools/uw/uwgraph.c", "tools/uw/uwwraps.c", "tools/uw/uwdist.c", "tools/uw/uwflat.c", "tools/uw/uwjudge.c", "tools/uw/uwtrace.c", "tools/uw/uwtdown.c"]
c_binary(name = "uw", cc = MCC, onestep = True, srcs = UWSRC,
         inputs = glob(["tools/uw/*.h", "tools/uw/*.inc"]) + [NWCLIB],
         copts = ["-static", "-std=c23", "-Wall", "-Wextra", "-Werror", "-O2", "-march=native", "-g", "-pthread", "-D_GNU_SOURCE", "-MMD",
                  "-I" + NWC + "/include", "-isystem", CUDA + "/include", "-isystem", EXT + "/include"],   # CFLAGS less -Wconversion, -ffast-math, -Isrc
         linkopts = [NWCLIB] + LIBS)
c_binary(name = "synscroll", cc = MCC, onestep = True, srcs = ["synscroll/synscroll.c"],   # (the Makefile's own rule makes it in `make`)
         copts = ["-static", "-std=c23", "-Wall", "-Wextra", "-Wconversion", "-Werror", "-O2", "-g", "-pthread", "-D_GNU_SOURCE", "-march=x86-64-v3", "-ffp-contract=off"],
         linkopts = ["-lm", "-lpthread"])
filegroup(name = "default", srcs = [":reserved", ":mega", ":uw", ":synscroll"])

test(name = "reserved_test", cmd = ["sh", "tests/reserved.sh", OUT + "/reserved" + (".exe" if WIN else "")], data = [":reserved", "tests/reserved.sh"])
