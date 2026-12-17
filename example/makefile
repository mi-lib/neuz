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
# every file written by an example is named out_<example>_* so as to be removed by clean.
clean :
	rm -f *.o *~ core *test out_*
