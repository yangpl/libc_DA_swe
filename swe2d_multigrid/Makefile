CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -pedantic
LDLIBS ?= -lm

all: swe_gmg tests

swe_gmg: main.o mg.o swe.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests: tests.o mg.o swe.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

main.o: main.c swe.h mg.h
tests.o: tests.c swe.h mg.h
mg.o: mg.c mg.h
swe.o: swe.c swe.h mg.h

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

test: tests
	./tests

plots: swe_gmg
	python3 scripts/plot_results.py

asan:
	$(MAKE) clean
	$(MAKE) CFLAGS="-O1 -g -std=c11 -Wall -Wextra -pedantic -fsanitize=address,undefined -fno-omit-frame-pointer" LDLIBS="-lm -fsanitize=address,undefined" all
	ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ./tests

clean:
	rm -f *.o swe_gmg tests

.PHONY: all test asan plots clean
