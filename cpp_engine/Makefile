CXX      ?= c++
CXXFLAGS := -std=c++17 -O3 -march=native -Wall -Wextra -pthread
BUILD    := build
TARGET   := $(BUILD)/pair_screen_bench

.PHONY: all clean

all: $(TARGET)

$(TARGET): pair_screen.cpp benchmark.cpp pair_screen.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) pair_screen.cpp benchmark.cpp -o $@

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)
