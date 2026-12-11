# mega: built by microc's mcc only (MCC=~/.local/mcc-<rev>/mcc), against nwc (third_party/nwc, pinned submodule)
MCC ?= $(HOME)/.local/mcc-14b9e9a/mcc
NWC ?= third_party/nwc
CFLAGS = -std=c23 -Wall -Wextra -Wconversion -Werror -O2 -g -D_GNU_SOURCE
NWCLIB = $(NWC)/build/libnwc.a

all: build/reserved

build/reserved: tools/reserved.c
	@mkdir -p build
	$(MCC) $(CFLAGS) $< -o $@

# the nwc library (its own Makefile; the same mcc)
$(NWCLIB):
	$(MAKE) -C $(NWC) MCC=$(MCC) build/libnwc.a

nwc: $(NWCLIB)

test: build/reserved
	sh tests/reserved.sh

.PHONY: all nwc test
