#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ocat::artifact_internal {

struct JsonValue {
  using Array = std::vector<JsonValue>;
  using Object = std::map<std::string, JsonValue, std::less<>>;

  std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array,
               Object>
      data;
};

JsonValue parse_json(std::string_view text, std::string_view context);

const JsonValue::Object &json_object(const JsonValue &value,
                                     std::string_view field);
const JsonValue::Array &json_array(const JsonValue &value,
                                   std::string_view field);
const std::string &json_string(const JsonValue &value, std::string_view field,
                               bool allow_empty = false);
int64_t json_integer(const JsonValue &value, std::string_view field,
                     int64_t minimum);
double json_number(const JsonValue &value, std::string_view field);
bool json_boolean(const JsonValue &value, std::string_view field);
bool json_is_null(const JsonValue &value) noexcept;

const JsonValue &json_member(const JsonValue::Object &object,
                             std::string_view name, std::string_view field);
void json_exact_keys(const JsonValue::Object &object,
                     std::initializer_list<std::string_view> expected,
                     std::string_view field);

}  // namespace ocat::artifact_internal
