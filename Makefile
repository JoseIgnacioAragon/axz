# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 José Ignacio Aragón

CC       ?= cc
AR       ?= ar
PREFIX   ?= /usr/local
BINDIR   ?= $(PREFIX)/bin
LIBDIR   ?= $(PREFIX)/lib
INCLUDEDIR ?= $(PREFIX)/include
PKGCONFIGDIR ?= $(LIBDIR)/pkgconfig

CFLAGS   ?= -O3
WARNFLAGS = -Wall -Wextra -Wpedantic -Wshadow
STDFLAGS  = -std=c11
INCFLAGS  = -Ic/include -Ic/src
LDFLAGS  ?=
LDLIBS   ?= -pthread

BUILDDIR  = build

LIB_SRCS  = c/src/axz_simd.c c/src/axz_transforms.c c/src/axz_codec.c c/src/axz_archive.c
LIB_OBJS  = $(patsubst c/src/%.c,$(BUILDDIR)/%.o,$(LIB_SRCS))
LIB_A     = $(BUILDDIR)/libaxz.a
CLI_BIN   = $(BUILDDIR)/axz
TEST_BIN  = $(BUILDDIR)/test_axz
BENCH_BIN = $(BUILDDIR)/bench_axz

.PHONY: all lib cli test test-san test-odin test-interop bench examples install uninstall clean

all: lib cli

lib: $(LIB_A)

cli: $(CLI_BIN)

$(BUILDDIR):
	@mkdir -p $(BUILDDIR)

$(BUILDDIR)/%.o: c/src/%.c c/include/axz.h c/src/axz_internal.h | $(BUILDDIR)
	$(CC) $(STDFLAGS) $(CFLAGS) $(WARNFLAGS) $(INCFLAGS) -c $< -o $@

$(LIB_A): $(LIB_OBJS)
	$(AR) rcs $@ $^

$(CLI_BIN): c/cli/main.c $(LIB_A) | $(BUILDDIR)
	$(CC) $(STDFLAGS) $(CFLAGS) $(WARNFLAGS) -Ic/include c/cli/main.c $(LIB_A) $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_BIN): tests/test_axz.c $(LIB_A) | $(BUILDDIR)
	$(CC) $(STDFLAGS) $(CFLAGS) $(WARNFLAGS) -Ic/include tests/test_axz.c $(LIB_A) $(LDFLAGS) $(LDLIBS) -o $@

$(BENCH_BIN): bench/bench_axz.c $(LIB_A) | $(BUILDDIR)
	$(CC) $(STDFLAGS) $(CFLAGS) $(WARNFLAGS) -Ic/include bench/bench_axz.c $(LIB_A) $(LDFLAGS) $(LDLIBS) -lm -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

test-san: | $(BUILDDIR)
	$(CC) $(STDFLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(WARNFLAGS) $(INCFLAGS) \
		$(LIB_SRCS) tests/test_axz.c $(LDLIBS) -o $(BUILDDIR)/test_axz_san
	./$(BUILDDIR)/test_axz_san

test-odin: | $(BUILDDIR)
	odin test odin/axz -o:speed -out:$(BUILDDIR)/test_axz_odin

test-interop: $(TEST_BIN)
	bash tests/test_interop.sh

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

examples: $(LIB_A) | $(BUILDDIR)
	$(CC) $(STDFLAGS) $(CFLAGS) $(WARNFLAGS) -Ic/include examples/basic.c $(LIB_A) $(LDFLAGS) $(LDLIBS) -o $(BUILDDIR)/example_basic_c
	./$(BUILDDIR)/example_basic_c

install: all
	install -d $(DESTDIR)$(BINDIR) $(DESTDIR)$(LIBDIR) $(DESTDIR)$(INCLUDEDIR) $(DESTDIR)$(PKGCONFIGDIR)
	install -m 755 $(CLI_BIN) $(DESTDIR)$(BINDIR)/axz
	install -m 644 $(LIB_A) $(DESTDIR)$(LIBDIR)/libaxz.a
	install -m 644 c/include/axz.h $(DESTDIR)$(INCLUDEDIR)/axz.h
	sed -e 's|@CMAKE_INSTALL_PREFIX@|$(PREFIX)|g' \
	    -e 's|@CMAKE_INSTALL_LIBDIR@|lib|g' \
	    -e 's|@CMAKE_INSTALL_INCLUDEDIR@|include|g' \
	    -e 's|@PROJECT_VERSION@|1.0.0|g' \
	    axz.pc.in > $(DESTDIR)$(PKGCONFIGDIR)/axz.pc

uninstall:
	rm -f $(DESTDIR)$(BINDIR)/axz $(DESTDIR)$(LIBDIR)/libaxz.a \
	      $(DESTDIR)$(INCLUDEDIR)/axz.h $(DESTDIR)$(PKGCONFIGDIR)/axz.pc

clean:
	rm -rf $(BUILDDIR)
