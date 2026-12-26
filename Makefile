CC ?= cc
HTSLIB_DIR ?= $(CONDA_PREFIX)
CFLAGS ?= -O2 -std=c99 -Wall -Wextra
ifneq ($(HTSLIB_DIR),)
CPPFLAGS += -I$(HTSLIB_DIR)/include
LDFLAGS += -L$(HTSLIB_DIR)/lib -Wl,-rpath,$(HTSLIB_DIR)/lib
endif

.PHONY: all
all: build/alicia_tensor

build/alicia_tensor: src/pileup.c
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LDFLAGS) -lhts -lz -lpthread -lm -o $@

.PHONY: test
test: all
	python -m unittest discover -s tests -v
