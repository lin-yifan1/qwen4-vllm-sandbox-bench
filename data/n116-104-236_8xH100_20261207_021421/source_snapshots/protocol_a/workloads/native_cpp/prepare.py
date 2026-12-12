#!/usr/bin/env python3
"""Generate a bounded, deterministic C++ build/memory/file verification project."""
import argparse
import json
from pathlib import Path


MODULE = r'''
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>
uint64_t module_INDEX(uint64_t seed) {
    std::vector<uint64_t> values(131072);
    uint64_t state = seed + INDEX + 1;
    for (auto &value : values) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        value = state;
    }
    const auto sum = std::accumulate(values.begin(), values.end(), uint64_t(0));
    std::sort(values.begin(), values.end());
    if (!std::is_sorted(values.begin(), values.end()) ||
        sum != std::accumulate(values.begin(), values.end(), uint64_t(0)))
        throw std::runtime_error("sort checksum mismatch");
    return sum;
}
'''

MAIN = r'''
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <unistd.h>
#include <vector>
DECLARATIONS
int main() {
  try {
    const auto started = std::chrono::steady_clock::now();
    uint64_t checksum = 0;
    CALLS
    const uint64_t seed = SEED;
    std::vector<uint64_t> values(MEMORY_MIB * 1024ULL * 1024 / sizeof(uint64_t));
    for (size_t i = 0; i < values.size(); ++i) values[i] = i ^ seed;
    for (uint64_t pass = 0; pass < PASSES; ++pass)
      for (auto &value : values) value = value * 3 + pass;
    for (size_t i = 0; i < values.size(); ++i) {
      uint64_t expected = i ^ seed;
      for (uint64_t pass = 0; pass < PASSES; ++pass) expected = expected * 3 + pass;
      if (values[i] != expected) throw std::runtime_error("memory check mismatch");
    }
    const size_t bytes = IO_MIB * 1024ULL * 1024;
    const auto *data = reinterpret_cast<const unsigned char *>(values.data());
    const int fd = open("io.dat", O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) throw std::runtime_error("file open failed");
    size_t offset = 0;
    while (offset < bytes) {
      const auto n = write(fd, data + offset, bytes - offset);
      if (n <= 0) throw std::runtime_error("file write failed");
      offset += n;
    }
    if (fsync(fd) != 0 || lseek(fd, 0, SEEK_SET) < 0) throw std::runtime_error("file sync failed");
    std::vector<unsigned char> readback(1024 * 1024);
    offset = 0;
    while (offset < bytes) {
      const auto n = read(fd, readback.data(), std::min(readback.size(), bytes - offset));
      if (n <= 0 || !std::equal(readback.begin(), readback.begin() + n, data + offset))
        throw std::runtime_error("file readback mismatch");
      offset += n;
    }
    close(fd);
    unlink("io.dat");
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started).count();
    std::cout << "{\"status\":\"passed\",\"seed\":" << seed
              << ",\"sort_modules\":MODULES,\"memory_mib\":MEMORY_MIB,\"memory_passes\":PASSES,"
              << "\"file_bytes_written_and_verified\":" << bytes
              << ",\"sort_checksum\":" << checksum << ",\"elapsed_ms\":" << ms << "}\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
'''


def prepare(destination: Path, task: dict) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    count = task["modules"]
    for index in range(count):
        (destination / f"module_{index}.cpp").write_text(MODULE.replace("INDEX", str(index)))
    source = MAIN.replace("DECLARATIONS", "\n".join(
        f"uint64_t module_{i}(uint64_t);" for i in range(count)))
    source = source.replace("CALLS", "\n".join(
        f"checksum ^= module_{i}({task['seed']});" for i in range(count)))
    for key, value in {"SEED": task["seed"], "MEMORY_MIB": task["memory_mib"],
                       "PASSES": task["memory_passes"], "IO_MIB": task["io_mib"],
                       "MODULES": count}.items():
        source = source.replace(key, str(value))
    (destination / "main.cpp").write_text(source)
    (destination / "Makefile").write_text(
        "CXX := /usr/bin/g++\nCXXFLAGS := -O2 -std=c++17 -Wall -Wextra -Werror\n"
        "OBJECTS := main.o " + " ".join(f"module_{i}.o" for i in range(count)) + "\n"
        "all: native_check\nnative_check: $(OBJECTS)\n\t$(CXX) $(CXXFLAGS) -o $@ $^\n"
        "%.o: %.cpp\n\t$(CXX) $(CXXFLAGS) -c -o $@ $<\n")
    (destination / "task.json").write_text(json.dumps(task, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    prepare(args.destination, {"seed": args.seed, "modules": 8, "memory_mib": 256,
                               "memory_passes": 12 + (args.seed % 4) * 4, "io_mib": 32})
