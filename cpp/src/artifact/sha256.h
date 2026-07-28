#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace ocat {
class ArtifactFile;
}

namespace ocat::artifact_internal {

class Sha256 {
 public:
  void update(std::span<const std::byte> input);
  std::array<std::byte, 32> finish();

 private:
  void transform(const std::byte *block);

  std::array<uint32_t, 8> state_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                 0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                 0x1f83d9abu, 0x5be0cd19u};
  std::array<std::byte, 64> buffer_{};
  uint64_t total_bytes_ = 0;
  size_t buffered_bytes_ = 0;
  bool finished_ = false;
};

std::string sha256_hex(std::span<const std::byte> input);
std::string sha256_hex(const ArtifactFile &file, uint64_t offset,
                       uint64_t size);
bool is_lowercase_sha256(std::string_view value) noexcept;

}  // namespace ocat::artifact_internal
