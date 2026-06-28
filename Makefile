CXX      = g++
CXXFLAGS = -O2 -std=c++17 -Wall -Wextra -Isrc

TARGET = microprice
SRCS   = src/main.cpp src/microprice.cpp

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRCS) src/linalg.hpp src/lob.hpp src/microprice.hpp
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
