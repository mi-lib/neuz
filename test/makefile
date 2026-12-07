NEUZ_CFLAGS=`neuz-config --cflags`
LINK=`neuz-config -l`

CC=gcc
CFLAGS=-ansi -Wall -O3 -funroll-loops ${NEUZ_CFLAGS}

%: %.c
	@$(CC) $(CFLAGS) -o $@ $< $(LINK)
clean :
	-@rm -f *.o *~ core *test
