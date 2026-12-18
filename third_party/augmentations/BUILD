# augmentations for microbuild (github.com/SuperOptimizer/microbuild): the Makefile's commands, so the same bytes. The Makefile
# shims to it when microbuild is installed:
#   microbuild :default          build/libaug.a
#   microbuild test :test        the CPU reference tests
MCC = env("MCC", env("HOME") + "/.local/mcc/mcc")
CFLAGS = ["-std=c23", "-Wall", "-Wextra", "-Wconversion", "-Werror", "-O2", "-g", "-pthread", "-D_GNU_SOURCE", "-MMD", "-Iinclude"]
c_library(name = "aug", out = "libaug.a", cc = MCC, srcs = ["src/crush.c", "src/deform.c", "src/volume.c"],
          inputs = glob(["include/aug/*.h"]), copts = CFLAGS)
c_binary(name = "augtest", cc = MCC, srcs = ["tests/test.c"], deps = [":aug"], inputs = glob(["include/aug/*.h"]),
         copts = ["-static"] + CFLAGS, linkopts = ["-lm", "-lpthread"])
c_binary(name = "augbench", cc = MCC, srcs = ["tools/bench.c"], deps = [":aug"], inputs = glob(["include/aug/*.h"]),
         copts = ["-static"] + CFLAGS, linkopts = ["-lm", "-lpthread"])
filegroup(name = "default", srcs = [":aug"])
test(name = "test", cmd = [":augtest"])
