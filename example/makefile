CC = gcc
CFLAGS = -Wall -ansi -O3 $(LIB) $(INCLUDE) `neuz-config --cflags`
LINK = `neuz-config -l`

CXX = g++
CXXFLAGS = -Wall -std=c++17 -O3 $(LIB) $(INCLUDE) `neuz-config --cflags`
LINKCXX = `neuz-config -lcpp`

TARGET=$(shell ls *.c | xargs -I{} basename {} .c | tr -s "\n" " ") $(shell ls *.cpp | xargs -I{} basename {} .cpp | tr -s "\n" " ")

all: $(TARGET)
%: %.c
	$(CC) $(CFLAGS) -o $@ $< $(LINK)
%: %.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LINKCXX)
clean :
	rm -f *.o *~ core *test *.zbd xor_learned.ztk ae_s ae_c [0-9] [0-9]?
