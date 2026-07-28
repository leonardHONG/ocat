#include "artifact/json.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>

#include "ocat/artifact_loader.h"

namespace ocat::artifact_internal {
namespace {

constexpr size_t kMaxJsonDepth = 128;

std::string quote_key(std::string_view value) {
  return "'" + std::string(value) + "'";
}

class Parser {
 public:
  Parser(std::string_view text, std::string_view context)
      : text_(text), context_(context) {}

  JsonValue parse() {
    skip_whitespace();
    JsonValue value = parse_value(0);
    skip_whitespace();
    if (position_ != text_.size()) fail("trailing content");
    return value;
  }

 private:
  [[noreturn]] void fail(std::string_view message) const {
    std::ostringstream stream;
    stream << context_ << ": invalid JSON at byte " << position_ << ": "
           << message;
    throw ArtifactError(stream.str());
  }

  void skip_whitespace() {
    while (position_ < text_.size()) {
      const char value = text_[position_];
      if (value != ' ' && value != '\t' && value != '\r' && value != '\n') {
        break;
      }
      ++position_;
    }
  }

  bool consume(char expected) {
    if (position_ < text_.size() && text_[position_] == expected) {
      ++position_;
      return true;
    }
    return false;
  }

  void expect(char expected) {
    if (!consume(expected)) {
      std::string message = "expected '";
      message.push_back(expected);
      message.push_back('\'');
      fail(message);
    }
  }

  JsonValue parse_value(size_t depth) {
    if (depth > kMaxJsonDepth) fail("nesting limit exceeded");
    if (position_ == text_.size()) fail("expected value");

    switch (text_[position_]) {
      case 'n':
        consume_literal("null");
        return JsonValue{nullptr};
      case 't':
        consume_literal("true");
        return JsonValue{true};
      case 'f':
        consume_literal("false");
        return JsonValue{false};
      case '"':
        return JsonValue{parse_string()};
      case '[':
        return JsonValue{parse_array(depth + 1)};
      case '{':
        return JsonValue{parse_object(depth + 1)};
      default:
        if (text_[position_] == '-' ||
            (text_[position_] >= '0' && text_[position_] <= '9')) {
          return parse_number();
        }
        fail("expected value");
    }
  }

  void consume_literal(std::string_view literal) {
    if (text_.substr(position_, literal.size()) != literal) {
      fail("invalid literal");
    }
    position_ += literal.size();
  }

  JsonValue::Array parse_array(size_t depth) {
    expect('[');
    skip_whitespace();
    JsonValue::Array result;
    if (consume(']')) return result;

    while (true) {
      skip_whitespace();
      result.push_back(parse_value(depth));
      skip_whitespace();
      if (consume(']')) return result;
      expect(',');
      skip_whitespace();
      if (position_ < text_.size() && text_[position_] == ']') {
        fail("trailing comma");
      }
    }
  }

  JsonValue::Object parse_object(size_t depth) {
    expect('{');
    skip_whitespace();
    JsonValue::Object result;
    if (consume('}')) return result;

    while (true) {
      if (position_ == text_.size() || text_[position_] != '"') {
        fail("expected object key");
      }
      std::string key = parse_string();
      skip_whitespace();
      expect(':');
      skip_whitespace();
      JsonValue value = parse_value(depth);
      if (!result.emplace(key, std::move(value)).second) {
        fail("duplicate key " + quote_key(key));
      }
      skip_whitespace();
      if (consume('}')) return result;
      expect(',');
      skip_whitespace();
      if (position_ < text_.size() && text_[position_] == '}') {
        fail("trailing comma");
      }
    }
  }

  JsonValue parse_number() {
    const size_t begin = position_;
    consume('-');
    if (position_ == text_.size()) fail("incomplete number");

    if (consume('0')) {
      if (position_ < text_.size() && text_[position_] >= '0' &&
          text_[position_] <= '9') {
        fail("leading zero in number");
      }
    } else {
      if (text_[position_] < '1' || text_[position_] > '9') {
        fail("invalid number");
      }
      while (position_ < text_.size() && text_[position_] >= '0' &&
             text_[position_] <= '9') {
        ++position_;
      }
    }

    bool integral = true;
    if (consume('.')) {
      integral = false;
      const size_t digits = position_;
      while (position_ < text_.size() && text_[position_] >= '0' &&
             text_[position_] <= '9') {
        ++position_;
      }
      if (digits == position_) fail("fraction has no digits");
    }

    if (position_ < text_.size() &&
        (text_[position_] == 'e' || text_[position_] == 'E')) {
      integral = false;
      ++position_;
      if (position_ < text_.size() &&
          (text_[position_] == '+' || text_[position_] == '-')) {
        ++position_;
      }
      const size_t digits = position_;
      while (position_ < text_.size() && text_[position_] >= '0' &&
             text_[position_] <= '9') {
        ++position_;
      }
      if (digits == position_) fail("exponent has no digits");
    }

    const std::string_view token = text_.substr(begin, position_ - begin);
    if (integral) {
      int64_t value = 0;
      const auto result =
          std::from_chars(token.data(), token.data() + token.size(), value);
      if (result.ec == std::errc::result_out_of_range) {
        fail("integer is outside int64 range");
      }
      if (result.ec != std::errc{} ||
          result.ptr != token.data() + token.size()) {
        fail("invalid integer");
      }
      return JsonValue{value};
    }

    double value = 0.0;
    const auto result =
        std::from_chars(token.data(), token.data() + token.size(), value,
                        std::chars_format::general);
    if (result.ec != std::errc{} || result.ptr != token.data() + token.size() ||
        !std::isfinite(value)) {
      fail("invalid finite number");
    }
    return JsonValue{value};
  }

  static uint32_t hex_value(char value) {
    if (value >= '0' && value <= '9') {
      return static_cast<uint32_t>(value - '0');
    }
    if (value >= 'a' && value <= 'f') {
      return static_cast<uint32_t>(value - 'a' + 10);
    }
    if (value >= 'A' && value <= 'F') {
      return static_cast<uint32_t>(value - 'A' + 10);
    }
    return std::numeric_limits<uint32_t>::max();
  }

  uint32_t parse_hex_quad() {
    if (text_.size() - position_ < 4) fail("incomplete Unicode escape");
    uint32_t result = 0;
    for (int index = 0; index < 4; ++index) {
      const uint32_t digit = hex_value(text_[position_++]);
      if (digit == std::numeric_limits<uint32_t>::max()) {
        fail("invalid Unicode escape");
      }
      result = (result << 4) | digit;
    }
    return result;
  }

  static void append_utf8(std::string &output, uint32_t codepoint) {
    if (codepoint <= 0x7f) {
      output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ff) {
      output.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
      output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else if (codepoint <= 0xffff) {
      output.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
      output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
      output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else {
      output.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
      output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
      output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
      output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    }
  }

  void append_raw_utf8(std::string &output) {
    const size_t begin = position_;
    const uint8_t first = static_cast<uint8_t>(text_[position_++]);
    size_t count = 0;
    uint32_t codepoint = 0;
    uint32_t minimum = 0;
    if ((first & 0xe0) == 0xc0) {
      count = 1;
      codepoint = first & 0x1f;
      minimum = 0x80;
    } else if ((first & 0xf0) == 0xe0) {
      count = 2;
      codepoint = first & 0x0f;
      minimum = 0x800;
    } else if ((first & 0xf8) == 0xf0) {
      count = 3;
      codepoint = first & 0x07;
      minimum = 0x10000;
    } else {
      fail("invalid UTF-8 leading byte");
    }
    if (text_.size() - position_ < count) fail("truncated UTF-8");
    for (size_t index = 0; index < count; ++index) {
      const uint8_t continuation = static_cast<uint8_t>(text_[position_++]);
      if ((continuation & 0xc0) != 0x80) {
        fail("invalid UTF-8 continuation byte");
      }
      codepoint = (codepoint << 6) | (continuation & 0x3f);
    }
    if (codepoint < minimum || codepoint > 0x10ffff ||
        (codepoint >= 0xd800 && codepoint <= 0xdfff)) {
      fail("invalid UTF-8 code point");
    }
    output.append(text_.substr(begin, position_ - begin));
  }

  std::string parse_string() {
    expect('"');
    std::string result;
    while (position_ < text_.size()) {
      const uint8_t value = static_cast<uint8_t>(text_[position_++]);
      if (value == '"') return result;
      if (value < 0x20) fail("unescaped control character in string");
      if (value >= 0x80) {
        --position_;
        append_raw_utf8(result);
        continue;
      }
      if (value != '\\') {
        result.push_back(static_cast<char>(value));
        continue;
      }
      if (position_ == text_.size()) fail("incomplete escape");
      switch (text_[position_++]) {
        case '"':
          result.push_back('"');
          break;
        case '\\':
          result.push_back('\\');
          break;
        case '/':
          result.push_back('/');
          break;
        case 'b':
          result.push_back('\b');
          break;
        case 'f':
          result.push_back('\f');
          break;
        case 'n':
          result.push_back('\n');
          break;
        case 'r':
          result.push_back('\r');
          break;
        case 't':
          result.push_back('\t');
          break;
        case 'u': {
          uint32_t codepoint = parse_hex_quad();
          if (codepoint >= 0xd800 && codepoint <= 0xdbff) {
            if (text_.size() - position_ < 2 || text_[position_] != '\\' ||
                text_[position_ + 1] != 'u') {
              fail("high surrogate has no low surrogate");
            }
            position_ += 2;
            const uint32_t low = parse_hex_quad();
            if (low < 0xdc00 || low > 0xdfff) {
              fail("invalid low surrogate");
            }
            codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
          } else if (codepoint >= 0xdc00 && codepoint <= 0xdfff) {
            fail("unpaired low surrogate");
          }
          append_utf8(result, codepoint);
          break;
        }
        default:
          fail("invalid escape");
      }
    }
    fail("unterminated string");
  }

  std::string_view text_;
  std::string context_;
  size_t position_ = 0;
};

[[noreturn]] void type_error(std::string_view field,
                             std::string_view expected) {
  throw ArtifactError(std::string(field) + ": expected " +
                      std::string(expected));
}

}  // namespace

JsonValue parse_json(std::string_view text, std::string_view context) {
  return Parser(text, context).parse();
}

const JsonValue::Object &json_object(const JsonValue &value,
                                     std::string_view field) {
  const auto *result = std::get_if<JsonValue::Object>(&value.data);
  if (result == nullptr) type_error(field, "object");
  return *result;
}

const JsonValue::Array &json_array(const JsonValue &value,
                                   std::string_view field) {
  const auto *result = std::get_if<JsonValue::Array>(&value.data);
  if (result == nullptr) type_error(field, "array");
  return *result;
}

const std::string &json_string(const JsonValue &value, std::string_view field,
                               bool allow_empty) {
  const auto *result = std::get_if<std::string>(&value.data);
  if (result == nullptr) type_error(field, "string");
  if (!allow_empty && result->empty()) {
    throw ArtifactError(std::string(field) + ": must not be empty");
  }
  return *result;
}

int64_t json_integer(const JsonValue &value, std::string_view field,
                     int64_t minimum) {
  const auto *result = std::get_if<int64_t>(&value.data);
  if (result == nullptr) type_error(field, "integer");
  if (*result < minimum) {
    throw ArtifactError(std::string(field) + ": value is below minimum");
  }
  return *result;
}

double json_number(const JsonValue &value, std::string_view field) {
  if (const auto *integer = std::get_if<int64_t>(&value.data)) {
    return static_cast<double>(*integer);
  }
  if (const auto *number = std::get_if<double>(&value.data)) {
    if (std::isfinite(*number)) return *number;
  }
  type_error(field, "finite number");
}

bool json_boolean(const JsonValue &value, std::string_view field) {
  const auto *result = std::get_if<bool>(&value.data);
  if (result == nullptr) type_error(field, "boolean");
  return *result;
}

bool json_is_null(const JsonValue &value) noexcept {
  return std::holds_alternative<std::nullptr_t>(value.data);
}

const JsonValue &json_member(const JsonValue::Object &object,
                             std::string_view name, std::string_view field) {
  const auto iterator = object.find(name);
  if (iterator == object.end()) {
    throw ArtifactError(std::string(field) + ": missing key " +
                        quote_key(name));
  }
  return iterator->second;
}

void json_exact_keys(const JsonValue::Object &object,
                     std::initializer_list<std::string_view> expected,
                     std::string_view field) {
  std::set<std::string, std::less<>> remaining;
  for (const std::string_view key : expected) {
    remaining.emplace(key);
  }
  for (const auto &[key, value] : object) {
    static_cast<void>(value);
    if (remaining.erase(key) == 0) {
      throw ArtifactError(std::string(field) + ": unknown key " +
                          quote_key(key));
    }
  }
  if (!remaining.empty()) {
    throw ArtifactError(std::string(field) + ": missing key " +
                        quote_key(*remaining.begin()));
  }
}

}  // namespace ocat::artifact_internal
