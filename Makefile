# mega: built by microc's mcc only (MCC=~/.local/mcc-<rev>/mcc), against nwc (third_party/nwc, a pinned submodule) built with the
# same mcc. `make` builds nwc's library first.
# On Windows (mcc.exe make: make is part of mcc there) as nwc's Makefile: the output directory is out (a Windows directory cannot hold both
# the file BUILD and a directory build), and programs end in .exe.
MCC ?= $(HOME)/.local/mcc/mcc
WIN := $(filter %.exe,$(MCC) $(wildcard $(MCC).exe))
ifneq ($(WIN),)
override MCC := $(subst \,/,$(firstword $(WIN)))
endif
HOST := $(if $(WIN),windows-x64,linux-x64)
X   := $(if $(WIN),.exe)
BDEF := $(if $(WIN),out,build)
NWC ?= third_party/nwc
B   ?= $(BDEF)
CUDA ?= $(dir $(MCC))cuda
EXT  ?= $(firstword $(wildcard $(dir $(MCC))$(HOST)/ext/lib/libblosc.a $(HOME)/.local/mcc/$(HOST)/ext/lib/libblosc.a))
EXT  := $(patsubst %/lib/libblosc.a,%,$(EXT))
CFLAGS = -static -std=c23 -Wall -Wextra -Wconversion -Werror -O2 -march=native -ffast-math -g -pthread -D_GNU_SOURCE -MMD \
         -Isrc -I$(NWC)/include -I$(NWC)/third_party/volcomp -I$(AUG)/include -isystem $(CUDA)/include -isystem $(EXT)/include
LIBS = -L$(CUDA)/lib64 -L$(EXT)/lib -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread
NWCLIB = $(NWC)/$(BDEF)/libnwc.a
AUG = third_party/augmentations
SRC = src/resenc.c src/afv.c src/pair.c src/status.c src/feed.c src/infer.c src/stream.c src/diloco.c src/allow.c src/aug2.c src/unet2.c src/distill.c src/ft2.c src/infer2.c src/infer2h.c src/scanstat.c src/sheets.c src/sheetink.c $(AUG)/src/crush.c $(AUG)/src/deform.c $(AUG)/src/volume.c

all: $(B)/reserved$(X) $(B)/mega$(X) $(B)/uw$(X) $(B)/synscroll$(X)

# With microbuild beside mcc.exe, on PATH or in ~/.local/bin (github.com/SuperOptimizer/microbuild; or MB=path) and B not given, the
# programs come from BUILD (the same commands and bytes, cached by content); MB= or not installed: the rules below.
# nwc's library is made by nwc's own make first either way (FORCE).
MB ?= $(firstword $(if $(WIN),$(wildcard $(dir $(MCC))microbuild$(X))) $(shell command -v microbuild 2>/dev/null) $(wildcard $(HOME)/.local/bin/microbuild$(X)))
ifneq ($(and $(strip $(MB)),$(filter $(BDEF),$(B))),)
$(B)/reserved$(X) $(B)/mega$(X) $(B)/uw$(X): mb ;
mb: $(NWCLIB)
	@MCC='$(MCC)' NWC='$(NWC)' CUDA='$(CUDA)' EXT='$(EXT)' MEGA_SHA='$(shell git rev-parse --short=12 HEAD 2>/dev/null)$(shell git diff --quiet HEAD 2>/dev/null || echo +)' \
	  NWC_SHA='$(shell git -C $(NWC) rev-parse --short=12 HEAD 2>/dev/null)' $(MB) $(if $(findstring s,$(firstword -$(MAKEFLAGS))),-s) $(patsubst -j,,$(filter -j%,$(MAKEFLAGS))) :default
.PHONY: mb
else
$(B)/reserved$(X): tools/reserved.c
	@mkdir -p $(B)
	$(MCC) -std=c23 -Wall -Wextra -Wconversion -Werror -O2 -g -D_GNU_SOURCE $< -o $@

$(B)/mega$(X): src/mega.c $(SRC) src/*.h $(AUG)/include/aug/*.h $(NWCLIB) Makefile
	@mkdir -p $(B)
	$(MCC) $(CFLAGS) -DMEGA_SHA='"$(shell git rev-parse --short=12 HEAD 2>/dev/null)$(shell git diff --quiet HEAD 2>/dev/null || echo +)"' \
	  -DNWC_SHA='"$(shell git -C $(NWC) rev-parse --short=12 HEAD 2>/dev/null)"' -o $@ src/mega.c $(SRC) $(NWCLIB) $(LIBS)

# uw: the unwrap after `mega wsm` (stage 2 sync, wraps, render, scores); tools/uw/uw.c says how
UWSRC = tools/uw/uw.c tools/uw/uwsync.c tools/uw/uwgraph.c tools/uw/uwwraps.c tools/uw/uwdist.c tools/uw/uwflat.c tools/uw/uwjudge.c tools/uw/uwtrace.c tools/uw/uwtdown.c
$(B)/uw$(X): $(UWSRC) tools/uw/*.h tools/uw/*.inc $(NWCLIB) Makefile
	@mkdir -p $(B)
	$(MCC) $(filter-out -Wconversion -ffast-math -Isrc,$(CFLAGS)) -o $@ $(UWSRC) $(NWCLIB) $(LIBS)

-include $(B)/*.d
endif

# synthetic scrolls with exact labels (synscroll/README.md): one file, no library; no -march=native or -ffast-math, so the same bytes everywhere
$(B)/synscroll$(X): synscroll/synscroll.c
	@mkdir -p $(B)
	$(MCC) -static -std=c23 -Wall -Wextra -Wconversion -Werror -O2 -g -pthread -D_GNU_SOURCE -march=x86-64-v3 -ffp-contract=off $< -lm -lpthread -o $@

# nwc's library: its own Makefile (the same mcc) decides what is stale, every build
$(NWCLIB): FORCE
	$(MAKE) -C $(NWC) MCC=$(MCC) B=$(BDEF) $(BDEF)/libnwc.a
FORCE:

test: $(B)/reserved$(X)
	sh tests/reserved.sh $(B)/reserved$(X)
# mega infer --stream (CPU, 5 min); mega-streamtest: mega with the bad timings and the switches that turn the safeguards off (src/stream.c)
teststream: $(B)/mega$(X) $(B)/mega-streamtest$(X)
	sh tests/stream.sh $(B)/mega$(X) $(B)/mega-streamtest$(X)
# mega sheetink (CPU, 14 min on 8 busy cores)
testsheetink: $(B)/mega$(X)
	sh tests/sheetink.sh $(B)/mega$(X)
# mega wsm --list's checks (CPU, seconds)
testwsmlist: $(B)/mega$(X)
	sh tests/wsmlist.sh $(B)/mega$(X)
# synthetic scrolls: order, no pattern on a fixed grid, the turn line does not show (CPU, 10 min; python3 with numpy, scipy)
testsynscroll: $(B)/synscroll$(X)
	sh tests/synscroll.sh $(B)/synscroll$(X)
$(B)/mega-streamtest$(X): $(B)/mega$(X)
	$(MCC) $(CFLAGS) -DSTREAM_TEST -DMEGA_SHA='"test"' -DNWC_SHA='"test"' -o $@ src/mega.c $(SRC) $(NWCLIB) $(LIBS)

.PHONY: all test teststream testsheetink testwsmlist testsynscroll FORCE
