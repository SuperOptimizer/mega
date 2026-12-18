# augmentations: built by microc's mcc only (MCC=~/.local/mcc-<rev>/mcc). `make` builds build/libaug.a, `make test` runs the
# CPU reference tests. With microbuild on PATH or in ~/.local/bin (or MB=path) and B=build, both come from BUILD (the same
# commands); MB= or not installed: the rules below.
MCC ?= $(HOME)/.local/mcc/mcc
B   ?= build
CFLAGS = -std=c23 -Wall -Wextra -Wconversion -Werror -O2 -g -pthread -D_GNU_SOURCE -MMD -Iinclude
SRC = src/crush.c src/deform.c src/volume.c
OBJ = $(SRC:src/%.c=$(B)/%.o)

MB ?= $(firstword $(shell command -v microbuild 2>/dev/null) $(wildcard $(HOME)/.local/bin/microbuild))
ifneq ($(and $(strip $(MB)),$(filter build,$(B))),)
all: ; @MCC='$(MCC)' $(MB) :default
test: ; @MCC='$(MCC)' $(MB) test :test
else
all: $(B)/libaug.a
$(B)/%.o: src/%.c | $(B)
	$(MCC) $(CFLAGS) -c $< -o $@
$(B)/libaug.a: $(OBJ)
	rm -f $@ && $(MCC) ar $@ $(OBJ)
$(B)/augtest: tests/test.c $(B)/libaug.a
	$(MCC) -static $(CFLAGS) $< $(B)/libaug.a -lm -lpthread -o $@
test: $(B)/augtest
	$(B)/augtest
$(B)/augbench: tools/bench.c $(B)/libaug.a
	$(MCC) -static $(CFLAGS) $< $(B)/libaug.a -lm -lpthread -o $@
bench: $(B)/augbench
$(B): ; mkdir -p $@
-include $(OBJ:.o=.d)
endif
clean: ; rm -rf $(B)
.PHONY: all test bench clean
