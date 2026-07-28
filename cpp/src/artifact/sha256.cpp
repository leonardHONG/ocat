#include "artifact/sha256.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ocat/artifact_loader.h"

namespace ocat::artifact_internal {
namespace {

constexpr std::array<uint32_t, 64> kRoundConstants = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
    0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
    0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
    0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
    0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
    0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
    0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
    0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

uint32_t load_be32(const std::byte *input) {
  return (std::to_integer<uint32_t>(input[0]) << 24) |
         (std::to_integer<uint32_t>(input[1]) << 16) |
         (std::to_integer<uint32_t>(input[2]) << 8) |
         std::to_integer<uint32_t>(input[3]);
}

void store_be32(std::byte *output, uint32_t value) {
  output[0] = static_cast<std::byte>(value >> 24);
  output[1] = static_cast<std::byte>(value >> 16);
  output[2] = static_cast<std::byte>(value >> 8);
  output[3] = static_cast<std::byte>(value);
}

std::string digest_hex(const std::array<std::byte, 32> &digest) {
  constexpr char kHex[] = "0123456789abcdef";
  std::string result(digest.size() * 2, '\0');
  for (size_t index = 0; index < digest.size(); ++index) {
    const uint8_t value = std::to_integer<uint8_t>(digest[index]);
    result[index * 2] = kHex[value >> 4];
    result[index * 2 + 1] = kHex[value & 0x0f];
  }
  return result;
}

}  // namespace

void Sha256::transform(const std::byte *block) {
  std::array<uint32_t, 64> words{};
  for (size_t index = 0; index < 16; ++index) {
    words[index] = load_be32(block + index * 4);
  }
  for (size_t index = 16; index < words.size(); ++index) {
    const uint32_t s0 = std::rotr(words[index - 15], 7) ^
                        std::rotr(words[index - 15], 18) ^
                        (words[index - 15] >> 3);
    const uint32_t s1 = std::rotr(words[index - 2], 17) ^
                        std::rotr(words[index - 2], 19) ^
                        (words[index - 2] >> 10);
    words[index] = words[index - 16] + s0 + words[index - 7] + s1;
  }

  uint32_t a = state_[0];
  uint32_t b = state_[1];
  uint32_t c = state_[2];
  uint32_t d = state_[3];
  uint32_t e = state_[4];
  uint32_t f = state_[5];
  uint32_t g = state_[6];
  uint32_t h = state_[7];

  for (size_t index = 0; index < words.size(); ++index) {
    const uint32_t choice = (e & f) ^ (~e & g);
    const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t sum0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
    const uint32_t sum1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
    const uint32_t temporary1 =
        h + sum1 + choice + kRoundConstants[index] + words[index];
    const uint32_t temporary2 = sum0 + majority;
    h = g;
    g = f;
    f = e;
    e = d + temporary1;
    d = c;
    c = b;
    b = a;
    a = temporary1 + temporary2;
  }

  state_[0] += a;
  state_[1] += b;
  state_[2] += c;
  state_[3] += d;
  state_[4] += e;
  state_[5] += f;
  state_[6] += g;
  state_[7] += h;
}

void Sha256::update(std::span<const std::byte> input) {
  if (finished_) throw std::logic_error("SHA-256 is already finalized");
  if (input.size() > std::numeric_limits<uint64_t>::max() - total_bytes_) {
    throw std::overflow_error("SHA-256 input size overflow");
  }
  total_bytes_ += static_cast<uint64_t>(input.size());

  size_t consumed = 0;
  if (buffered_bytes_ != 0) {
    const size_t copied =
        std::min(buffer_.size() - buffered_bytes_, input.size());
    std::memcpy(buffer_.data() + buffered_bytes_, input.data(), copied);
    buffered_bytes_ += copied;
    consumed += copied;
    if (buffered_bytes_ == buffer_.size()) {
      transform(buffer_.data());
      buffered_bytes_ = 0;
    }
  }

  while (input.size() - consumed >= buffer_.size()) {
    transform(input.data() + consumed);
    consumed += buffer_.size();
  }

  if (consumed != input.size()) {
    buffered_bytes_ = input.size() - consumed;
    std::memcpy(buffer_.data(), input.data() + consumed, buffered_bytes_);
  }
}

std::array<std::byte, 32> Sha256::finish() {
  if (finished_) throw std::logic_error("SHA-256 is already finalized");
  finished_ = true;

  if (total_bytes_ > std::numeric_limits<uint64_t>::max() / 8) {
    throw std::overflow_error("SHA-256 bit length overflow");
  }
  const uint64_t bit_length = total_bytes_ * 8;

  buffer_[buffered_bytes_++] = std::byte{0x80};
  if (buffered_bytes_ > 56) {
    std::fill(buffer_.begin() + static_cast<ptrdiff_t>(buffered_bytes_),
              buffer_.end(), std::byte{0});
    transform(buffer_.data());
    buffered_bytes_ = 0;
  }
  std::fill(buffer_.begin() + static_cast<ptrdiff_t>(buffered_bytes_),
            buffer_.begin() + 56, std::byte{0});
  for (size_t index = 0; index < 8; ++index) {
    buffer_[63 - index] = static_cast<std::byte>(bit_length >> (index * 8));
  }
  transform(buffer_.data());

  std::array<std::byte, 32> digest{};
  for (size_t index = 0; index < state_.size(); ++index) {
    store_be32(digest.data() + index * 4, state_[index]);
  }
  return digest;
}

std::string sha256_hex(std::span<const std::byte> input) {
  Sha256 hash;
  hash.update(input);
  return digest_hex(hash.finish());
}

std::string sha256_hex(const ArtifactFile &file, uint64_t offset,
                       uint64_t size) {
  constexpr size_t kChunkBytes = 1024 * 1024;
  std::vector<std::byte> buffer(
      static_cast<size_t>(std::min<uint64_t>(kChunkBytes, size)));
  Sha256 hash;
  uint64_t consumed = 0;
  while (consumed != size) {
    const size_t current =
        static_cast<size_t>(std::min<uint64_t>(buffer.size(), size - consumed));
    file.read_exact(offset + consumed,
                    std::span<std::byte>(buffer.data(), current));
    hash.update(std::span<const std::byte>(buffer.data(), current));
    consumed += current;
  }
  return digest_hex(hash.finish());
}

bool is_lowercase_sha256(std::string_view value) noexcept {
  if (value.size() != 64) return false;
  for (const char character : value) {
    if (!((character >= '0' && character <= '9') ||
          (character >= 'a' && character <= 'f'))) {
      return false;
    }
  }
  return true;
}

}  // namespace ocat::artifact_internal
