CFLAGS ?= -O3 -Wall -Wextra -Werror

rass-sim: csrc/sim.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f rass-sim
.PHONY: clean
