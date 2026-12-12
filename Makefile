# mega: built by microc's mcc only (MCC=~/.local/mcc-<rev>/mcc), against nwc (third_party/nwc, a pinned submodule) built with the
# same mcc. `make` builds nwc's library first.
MCC ?= $(HOME)/.local/mcc/mcc
NWC ?= third_party/nwc
B   ?= build
CUDA ?= $(dir $(MCC))cuda
EXT  ?= $(firstword $(wildcard $(dir $(MCC))linux-x64/ext/lib/libblosc.a $(HOME)/.local/mcc/linux-x64/ext/lib/libblosc.a))
EXT  := $(patsubst %/lib/libblosc.a,%,$(EXT))
CFLAGS = -static -std=c23 -Wall -Wextra -Wconversion -Werror -O2 -march=native -ffast-math -g -pthread -D_GNU_SOURCE -MMD \
         -Isrc -I$(NWC)/include -isystem $(CUDA)/include -isystem $(EXT)/include
LIBS = -L$(CUDA)/lib64 -L$(EXT)/lib -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread
NWCLIB = $(NWC)/build/libnwc.a
SRC = src/resenc.c src/pair.c src/status.c

all: $(B)/reserved $(B)/mega

$(B)/reserved: tools/reserved.c
	@mkdir -p $(B)
	$(MCC) -std=c23 -Wall -Wextra -Wconversion -Werror -O2 -g -D_GNU_SOURCE $< -o $@

$(B)/mega: src/mega.c $(SRC) src/*.h $(NWCLIB) Makefile
	@mkdir -p $(B)
	$(MCC) $(CFLAGS) -DMEGA_SHA='"$(shell git rev-parse --short=12 HEAD 2>/dev/null)$(shell git diff --quiet HEAD 2>/dev/null || echo +)"' \
	  -DNWC_SHA='"$(shell git -C $(NWC) rev-parse --short=12 HEAD 2>/dev/null)"' -o $@ src/mega.c $(SRC) $(NWCLIB) $(LIBS)

# nwc's library: its own Makefile (the same mcc) decides what is stale, every build
$(NWCLIB): FORCE
	$(MAKE) -C $(NWC) MCC=$(MCC) build/libnwc.a
FORCE:

test: $(B)/reserved
	sh tests/reserved.sh

-include $(B)/*.d
.PHONY: all test FORCE
