# mega: built by microc's mcc only (MCC=~/.local/mcc-<rev>/mcc), against nwc (third_party/nwc, a pinned submodule) built with the
# same mcc. `make` builds nwc's library first.
MCC ?= $(HOME)/.local/mcc/mcc
NWC ?= third_party/nwc
B   ?= build
CUDA ?= $(dir $(MCC))cuda
EXT  ?= $(firstword $(wildcard $(dir $(MCC))linux-x64/ext/lib/libblosc.a $(HOME)/.local/mcc/linux-x64/ext/lib/libblosc.a))
EXT  := $(patsubst %/lib/libblosc.a,%,$(EXT))
CFLAGS = -static -std=c23 -Wall -Wextra -Wconversion -Werror -O2 -march=native -ffast-math -g -pthread -D_GNU_SOURCE -MMD \
         -Isrc -I$(NWC)/include -I$(NWC)/third_party/volcomp -I$(AUG)/include -isystem $(CUDA)/include -isystem $(EXT)/include
LIBS = -L$(CUDA)/lib64 -L$(EXT)/lib -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread
NWCLIB = $(NWC)/build/libnwc.a
AUG = third_party/augmentations
SRC = src/resenc.c src/afv.c src/pair.c src/status.c src/feed.c src/infer.c src/stream.c src/diloco.c src/allow.c src/aug2.c src/unet2.c src/distill.c src/ft2.c src/infer2.c src/infer2h.c src/scanstat.c src/sheets.c src/sheetink.c $(AUG)/src/crush.c $(AUG)/src/deform.c $(AUG)/src/volume.c

all: $(B)/reserved $(B)/mega $(B)/uw $(B)/synscroll

# With microbuild on PATH or in ~/.local/bin (github.com/SuperOptimizer/microbuild; or MB=path) and B=build, the two
# programs come from BUILD (the same commands and bytes, cached by content); MB= or not installed: the rules below.
# nwc's library is made by nwc's own make first either way (FORCE).
MB ?= $(firstword $(shell command -v microbuild 2>/dev/null) $(wildcard $(HOME)/.local/bin/microbuild))
ifneq ($(and $(strip $(MB)),$(filter build,$(B))),)
$(B)/reserved $(B)/mega $(B)/uw: mb ;
mb: $(NWCLIB)
	@MCC='$(MCC)' NWC='$(NWC)' CUDA='$(CUDA)' EXT='$(EXT)' MEGA_SHA='$(shell git rev-parse --short=12 HEAD 2>/dev/null)$(shell git diff --quiet HEAD 2>/dev/null || echo +)' \
	  NWC_SHA='$(shell git -C $(NWC) rev-parse --short=12 HEAD 2>/dev/null)' $(MB) $(if $(findstring s,$(firstword -$(MAKEFLAGS))),-s) $(patsubst -j,,$(filter -j%,$(MAKEFLAGS))) :default
.PHONY: mb
else
$(B)/reserved: tools/reserved.c
	@mkdir -p $(B)
	$(MCC) -std=c23 -Wall -Wextra -Wconversion -Werror -O2 -g -D_GNU_SOURCE $< -o $@

$(B)/mega: src/mega.c $(SRC) src/*.h $(AUG)/include/aug/*.h $(NWCLIB) Makefile
	@mkdir -p $(B)
	$(MCC) $(CFLAGS) -DMEGA_SHA='"$(shell git rev-parse --short=12 HEAD 2>/dev/null)$(shell git diff --quiet HEAD 2>/dev/null || echo +)"' \
	  -DNWC_SHA='"$(shell git -C $(NWC) rev-parse --short=12 HEAD 2>/dev/null)"' -o $@ src/mega.c $(SRC) $(NWCLIB) $(LIBS)

# uw: the unwrap after `mega wsm` (stage 2 sync, wraps, render, scores); tools/uw/uw.c says how
UWSRC = tools/uw/uw.c tools/uw/uwsync.c tools/uw/uwgraph.c tools/uw/uwwraps.c tools/uw/uwdist.c tools/uw/uwflat.c tools/uw/uwjudge.c tools/uw/uwtrace.c tools/uw/uwtdown.c
$(B)/uw: $(UWSRC) tools/uw/*.h tools/uw/*.inc $(NWCLIB) Makefile
	@mkdir -p $(B)
	$(MCC) $(filter-out -Wconversion -ffast-math -Isrc,$(CFLAGS)) -o $@ $(UWSRC) $(NWCLIB) $(LIBS)

endif

# synthetic scrolls with exact labels (synscroll/README.md): one file, no library; no -march=native or -ffast-math, so the same bytes everywhere
$(B)/synscroll: synscroll/synscroll.c
	@mkdir -p $(B)
	$(MCC) -static -std=c23 -Wall -Wextra -Wconversion -Werror -O2 -g -pthread -D_GNU_SOURCE -march=x86-64-v3 -ffp-contract=off $< -lm -lpthread -o $@

# nwc's library: its own Makefile (the same mcc) decides what is stale, every build
$(NWCLIB): FORCE
	$(MAKE) -C $(NWC) MCC=$(MCC) B=build build/libnwc.a
FORCE:

test: $(B)/reserved
	sh tests/reserved.sh
# mega infer --stream (CPU, 5 min); mega-streamtest: mega with the bad timings and the switches that turn the safeguards off (src/stream.c)
teststream: $(B)/mega $(B)/mega-streamtest
	sh tests/stream.sh $(B)/mega $(B)/mega-streamtest
# mega sheetink (CPU, 14 min on 8 busy cores)
testsheetink: $(B)/mega
	sh tests/sheetink.sh $(B)/mega
# mega wsm --list's checks (CPU, seconds)
testwsmlist: $(B)/mega
	sh tests/wsmlist.sh $(B)/mega
# synthetic scrolls: order, no pattern on a fixed grid, the turn line does not show (CPU, 10 min; python3 with numpy, scipy)
testsynscroll: $(B)/synscroll
	sh tests/synscroll.sh $(B)/synscroll
$(B)/mega-streamtest: $(B)/mega
	$(MCC) $(CFLAGS) -DSTREAM_TEST -DMEGA_SHA='"test"' -DNWC_SHA='"test"' -o $@ src/mega.c $(SRC) $(NWCLIB) $(LIBS)

-include $(B)/*.d
.PHONY: all test teststream testsheetink testwsmlist testsynscroll FORCE
