#include "ocat/engine.h"

#include <stdexcept>

namespace ocat {

struct Engine::Impl {};  // TODO(M1)

Engine::Engine(const EngineConfig& /*config*/) {
  throw std::runtime_error("ocat::Engine: not implemented (M1)");
}

Engine::~Engine() = default;

RequestId Engine::submit(std::vector<TokenId> /*input_ids*/,
                         SamplingParams /*params*/) {
  throw std::runtime_error("ocat::Engine::submit: not implemented (M1)");
}

StepResult Engine::step() {
  throw std::runtime_error("ocat::Engine::step: not implemented (M1)");
}

void Engine::cancel(RequestId /*id*/) {
  throw std::runtime_error("ocat::Engine::cancel: not implemented (M1)");
}

bool Engine::has_active_requests() const { return false; }

std::vector<TokenId> Engine::generate(std::vector<TokenId> input_ids,
                                      SamplingParams params) {
  RequestId id = submit(std::move(input_ids), params);
  std::vector<TokenId> out;
  while (has_active_requests()) {
    for (const auto& e : step().emissions) {
      if (e.id == id) out.push_back(e.token);
    }
  }
  return out;
}

}  // namespace ocat
