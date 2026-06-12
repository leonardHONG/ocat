#include "ocat/plan.h"

#include <stdexcept>

namespace ocat {

ExecutionPlan ExecutionPlanner::plan(const ModelSpec& /*spec*/,
                                     const PlannerInputs& /*inputs*/) {
  throw std::runtime_error("ocat::ExecutionPlanner: not implemented (M1)");
}

}  // namespace ocat
