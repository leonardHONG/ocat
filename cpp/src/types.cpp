#include "ocat/types.h"

namespace ocat {

ArchFamily arch_family_from_sm(int major, int minor) {
  if (major == 8 && minor == 9) return ArchFamily::kAdaSM89;
  if (major == 8) return ArchFamily::kAmpereSM80;
  if (major == 9) return ArchFamily::kHopperSM90A;
  if (major == 10) return ArchFamily::kBlackwellDatacenterSM100;
  if (major == 12) return ArchFamily::kBlackwellGeForceSM120;
  return ArchFamily::kUnknown;
}

size_t dtype_size_bits(DType dtype) {
  switch (dtype) {
    case DType::kF32:
      return 32;
    case DType::kF16:
    case DType::kBF16:
      return 16;
    case DType::kFP8E4M3:
    case DType::kFP8E5M2:
    case DType::kInt8:
      return 8;
    case DType::kI32:
      return 32;
    case DType::kInt4:
      return 4;
  }
  return 0;
}

}  // namespace ocat
