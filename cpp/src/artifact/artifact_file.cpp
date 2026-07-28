#include "artifact/artifact_file.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <string_view>
#include <system_error>
#include <utility>

#include "artifact/artifact_path.h"
#include "ocat/artifact_loader.h"

#ifdef _WIN32
#define NOMINMAX
#include <Windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ocat {
namespace {

std::string system_message(const std::string &action,
                           const std::filesystem::path &path, int error) {
  return action + " '" + path.string() +
         "': " + std::system_category().message(error);
}

std::filesystem::path absolute_path(const std::filesystem::path &path) {
  std::error_code error;
  std::filesystem::path result = std::filesystem::absolute(path, error);
  if (error) {
    throw ArtifactError("cannot resolve artifact root '" + path.string() +
                        "': " + error.message());
  }
  return result.lexically_normal();
}

bool contains_nul(const std::filesystem::path &path) {
  const auto &native = path.native();
  return std::find(native.begin(), native.end(),
                   std::filesystem::path::value_type{}) != native.end();
}

#ifdef _WIN32
std::filesystem::path path_from_ascii(std::string_view value) {
  std::wstring wide;
  wide.reserve(value.size());
  for (const unsigned char character : value) {
    wide.push_back(static_cast<wchar_t>(character));
  }
  return std::filesystem::path(std::move(wide));
}

std::wstring final_handle_path(HANDLE handle,
                               const std::filesystem::path &context) {
  constexpr DWORD kFlags = FILE_NAME_NORMALIZED | VOLUME_NAME_NT;
  const DWORD required = GetFinalPathNameByHandleW(handle, nullptr, 0, kFlags);
  if (required == 0) {
    throw ArtifactError(system_message("cannot resolve opened artifact path",
                                       context,
                                       static_cast<int>(GetLastError())));
  }
  std::wstring result(static_cast<size_t>(required) + 1, L'\0');
  const DWORD written = GetFinalPathNameByHandleW(
      handle, result.data(), static_cast<DWORD>(result.size()), kFlags);
  if (written == 0 || written >= result.size()) {
    throw ArtifactError(system_message("cannot resolve opened artifact path",
                                       context,
                                       static_cast<int>(GetLastError())));
  }
  result.resize(written);
  return result;
}

bool is_handle_path_within(std::wstring root, const std::wstring &file) {
  while (root.size() > 1 && (root.back() == L'\\' || root.back() == L'/')) {
    root.pop_back();
  }
  root.push_back(L'\\');
  if (file.size() <= root.size()) return false;
  return CompareStringOrdinal(file.data(), static_cast<int>(root.size()),
                              root.data(), static_cast<int>(root.size()),
                              TRUE) == CSTR_EQUAL;
}
#endif

}  // namespace

struct ArtifactFile::Impl {
  std::filesystem::path absolute_path;
  std::string relative_path;
  uint64_t size_bytes = 0;

#ifdef _WIN32
  HANDLE handle = INVALID_HANDLE_VALUE;
  DWORD volume_serial = 0;
  DWORD file_index_high = 0;
  DWORD file_index_low = 0;
  FILETIME last_write{};
  mutable std::mutex mutex;

  ~Impl() {
    if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
  }

  void validate_unchanged() const {
    BY_HANDLE_FILE_INFORMATION current{};
    if (!GetFileInformationByHandle(handle, &current)) {
      throw ArtifactError(system_message("cannot stat artifact file",
                                         absolute_path,
                                         static_cast<int>(GetLastError())));
    }
    const uint64_t current_size =
        (static_cast<uint64_t>(current.nFileSizeHigh) << 32) |
        current.nFileSizeLow;
    if (current.dwVolumeSerialNumber != volume_serial ||
        current.nFileIndexHigh != file_index_high ||
        current.nFileIndexLow != file_index_low || current_size != size_bytes ||
        CompareFileTime(&current.ftLastWriteTime, &last_write) != 0) {
      throw ArtifactError("artifact file changed after validation: " +
                          relative_path);
    }
  }
#else
  int descriptor = -1;
  dev_t device = 0;
  ino_t inode = 0;
  timespec modified{};
  timespec changed{};

  ~Impl() {
    if (descriptor >= 0) close(descriptor);
  }

  void validate_unchanged() const {
    struct stat current{};
    if (fstat(descriptor, &current) != 0) {
      throw ArtifactError(
          system_message("cannot stat artifact file", absolute_path, errno));
    }
#if defined(__APPLE__)
    const timespec current_modified = current.st_mtimespec;
    const timespec current_changed = current.st_ctimespec;
#else
    const timespec current_modified = current.st_mtim;
    const timespec current_changed = current.st_ctim;
#endif
    if (current.st_dev != device || current.st_ino != inode ||
        current.st_size < 0 ||
        static_cast<uint64_t>(current.st_size) != size_bytes ||
        current_modified.tv_sec != modified.tv_sec ||
        current_modified.tv_nsec != modified.tv_nsec ||
        current_changed.tv_sec != changed.tv_sec ||
        current_changed.tv_nsec != changed.tv_nsec) {
      throw ArtifactError("artifact file changed after validation: " +
                          relative_path);
    }
  }
#endif
};

namespace artifact_internal {

struct ArtifactDirectory::Impl {
  std::filesystem::path root_path;
#ifdef _WIN32
  HANDLE handle = INVALID_HANDLE_VALUE;

  ~Impl() {
    if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
  }
#else
  int descriptor = -1;

  ~Impl() {
    if (descriptor >= 0) close(descriptor);
  }
#endif
};

ArtifactDirectory::ArtifactDirectory(const std::filesystem::path &root_path)
    : impl_(std::make_unique<Impl>()) {
  if (root_path.empty() || contains_nul(root_path)) {
    throw ArtifactError("artifact root path is invalid");
  }
  impl_->root_path = absolute_path(root_path);
#ifdef _WIN32
  impl_->handle = CreateFileW(
      impl_->root_path.c_str(), FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
      nullptr);
  if (impl_->handle == INVALID_HANDLE_VALUE) {
    throw ArtifactError(system_message("cannot open artifact root",
                                       impl_->root_path,
                                       static_cast<int>(GetLastError())));
  }
  BY_HANDLE_FILE_INFORMATION information{};
  if (!GetFileInformationByHandle(impl_->handle, &information)) {
    throw ArtifactError(system_message("cannot stat artifact root",
                                       impl_->root_path,
                                       static_cast<int>(GetLastError())));
  }
  if ((information.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0 ||
      (information.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
    throw ArtifactError("artifact root must be a non-link directory: " +
                        impl_->root_path.string());
  }
  static_cast<void>(final_handle_path(impl_->handle, impl_->root_path));
#else
  int flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW;
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif
  impl_->descriptor = ::open(impl_->root_path.c_str(), flags);
  if (impl_->descriptor < 0) {
    throw ArtifactError(
        system_message("cannot open artifact root", impl_->root_path, errno));
  }
  struct stat information{};
  if (fstat(impl_->descriptor, &information) != 0) {
    throw ArtifactError(
        system_message("cannot stat artifact root", impl_->root_path, errno));
  }
  if (!S_ISDIR(information.st_mode)) {
    throw ArtifactError("artifact root is not a directory: " +
                        impl_->root_path.string());
  }
#endif
}

ArtifactDirectory::~ArtifactDirectory() = default;

const std::filesystem::path &ArtifactDirectory::root_path() const noexcept {
  return impl_->root_path;
}

std::shared_ptr<ArtifactFile> ArtifactDirectory::open_file(
    const std::string &relative_path) const {
  validate_relative_artifact_path(relative_path, "artifact file path");
  auto file = std::make_unique<ArtifactFile::Impl>();
  file->relative_path = relative_path;

#ifdef _WIN32
  file->absolute_path = impl_->root_path / path_from_ascii(relative_path);
  file->handle = CreateFileW(
      file->absolute_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
      nullptr);
  if (file->handle == INVALID_HANDLE_VALUE) {
    throw ArtifactError(system_message("cannot open artifact file",
                                       file->absolute_path,
                                       static_cast<int>(GetLastError())));
  }
  if (GetFileType(file->handle) != FILE_TYPE_DISK) {
    throw ArtifactError("artifact path is not a disk file: " +
                        file->absolute_path.string());
  }
  BY_HANDLE_FILE_INFORMATION information{};
  if (!GetFileInformationByHandle(file->handle, &information)) {
    throw ArtifactError(system_message("cannot stat artifact file",
                                       file->absolute_path,
                                       static_cast<int>(GetLastError())));
  }
  if ((information.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
      (information.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
    throw ArtifactError("artifact path is not a regular non-link file: " +
                        file->absolute_path.string());
  }
  const std::wstring root_final =
      final_handle_path(impl_->handle, impl_->root_path);
  const std::wstring file_final =
      final_handle_path(file->handle, file->absolute_path);
  if (!is_handle_path_within(root_final, file_final)) {
    throw ArtifactError("artifact path escapes the opened root: " +
                        relative_path);
  }
  file->size_bytes = (static_cast<uint64_t>(information.nFileSizeHigh) << 32) |
                     information.nFileSizeLow;
  file->volume_serial = information.dwVolumeSerialNumber;
  file->file_index_high = information.nFileIndexHigh;
  file->file_index_low = information.nFileIndexLow;
  file->last_write = information.ftLastWriteTime;
#else
  file->absolute_path = impl_->root_path / std::filesystem::path(relative_path);
  int current = impl_->descriptor;
  bool owns_current = false;
  size_t begin = 0;
  while (true) {
    const size_t end = relative_path.find('/', begin);
    const bool final = end == std::string::npos;
    const std::string component =
        relative_path.substr(begin, final ? std::string::npos : end - begin);
    int flags = O_RDONLY | O_NOFOLLOW;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    if (!final) {
      flags |= O_DIRECTORY;
    }
#ifdef O_NONBLOCK
    if (final) flags |= O_NONBLOCK;
#endif
    const int opened = openat(current, component.c_str(), flags);
    if (opened < 0) {
      const int error = errno;
      if (owns_current) close(current);
      throw ArtifactError(system_message("cannot open artifact file",
                                         file->absolute_path, error));
    }
    if (final) {
      if (owns_current) close(current);
      file->descriptor = opened;
      break;
    }
    struct stat directory{};
    if (fstat(opened, &directory) != 0) {
      const int error = errno;
      close(opened);
      if (owns_current) close(current);
      throw ArtifactError(system_message("cannot inspect artifact directory",
                                         file->absolute_path, error));
    }
    if (!S_ISDIR(directory.st_mode)) {
      close(opened);
      if (owns_current) close(current);
      throw ArtifactError("artifact path component is not a directory: " +
                          relative_path);
    }
    if (owns_current) close(current);
    current = opened;
    owns_current = true;
    begin = end + 1;
  }
  struct stat information{};
  if (fstat(file->descriptor, &information) != 0) {
    throw ArtifactError(system_message("cannot stat artifact file",
                                       file->absolute_path, errno));
  }
  if (!S_ISREG(information.st_mode) || information.st_size < 0) {
    throw ArtifactError("artifact path is not a regular non-link file: " +
                        file->absolute_path.string());
  }
  file->size_bytes = static_cast<uint64_t>(information.st_size);
  file->device = information.st_dev;
  file->inode = information.st_ino;
#if defined(__APPLE__)
  file->modified = information.st_mtimespec;
  file->changed = information.st_ctimespec;
#else
  file->modified = information.st_mtim;
  file->changed = information.st_ctim;
#endif
#endif

  return std::shared_ptr<ArtifactFile>(new ArtifactFile(std::move(file)));
}

}  // namespace artifact_internal

ArtifactFile::ArtifactFile(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

ArtifactFile::~ArtifactFile() = default;

const std::string &ArtifactFile::relative_path() const noexcept {
  return impl_->relative_path;
}

uint64_t ArtifactFile::size_bytes() const noexcept { return impl_->size_bytes; }

bool ArtifactFile::same_physical_file(
    const ArtifactFile &other) const noexcept {
#ifdef _WIN32
  return impl_->volume_serial == other.impl_->volume_serial &&
         impl_->file_index_high == other.impl_->file_index_high &&
         impl_->file_index_low == other.impl_->file_index_low;
#else
  return impl_->device == other.impl_->device &&
         impl_->inode == other.impl_->inode;
#endif
}

void ArtifactFile::read_exact(uint64_t offset,
                              std::span<std::byte> destination) const {
  if (offset > impl_->size_bytes ||
      destination.size() > impl_->size_bytes - offset) {
    throw ArtifactError("read exceeds artifact file bounds: " +
                        impl_->relative_path);
  }
  impl_->validate_unchanged();

#ifdef _WIN32
  std::lock_guard lock(impl_->mutex);
  LARGE_INTEGER position{};
  position.QuadPart = static_cast<LONGLONG>(offset);
  if (!SetFilePointerEx(impl_->handle, position, nullptr, FILE_BEGIN)) {
    throw ArtifactError(system_message("cannot seek artifact file",
                                       impl_->absolute_path,
                                       static_cast<int>(GetLastError())));
  }
  size_t consumed = 0;
  while (consumed != destination.size()) {
    const DWORD requested = static_cast<DWORD>(std::min<size_t>(
        destination.size() - consumed, std::numeric_limits<DWORD>::max()));
    DWORD received = 0;
    if (!ReadFile(impl_->handle, destination.data() + consumed, requested,
                  &received, nullptr)) {
      throw ArtifactError(system_message("cannot read artifact file",
                                         impl_->absolute_path,
                                         static_cast<int>(GetLastError())));
    }
    if (received == 0) {
      throw ArtifactError("unexpected end of artifact file: " +
                          impl_->relative_path);
    }
    consumed += received;
  }
#else
  size_t consumed = 0;
  while (consumed != destination.size()) {
    const size_t requested = std::min<size_t>(
        destination.size() - consumed,
        static_cast<size_t>(std::numeric_limits<ssize_t>::max()));
    const ssize_t received =
        pread(impl_->descriptor, destination.data() + consumed, requested,
              static_cast<off_t>(offset + consumed));
    if (received < 0) {
      if (errno == EINTR) continue;
      throw ArtifactError(system_message("cannot read artifact file",
                                         impl_->absolute_path, errno));
    }
    if (received == 0) {
      throw ArtifactError("unexpected end of artifact file: " +
                          impl_->relative_path);
    }
    consumed += static_cast<size_t>(received);
  }
#endif

  impl_->validate_unchanged();
}

}  // namespace ocat
