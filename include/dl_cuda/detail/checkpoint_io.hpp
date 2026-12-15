#pragma once

#include "dl_cuda/runtime.hpp"
#include "dl_cuda/status.hpp"
#include "dl_cuda/tensor.hpp"

#include <cstdio>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace dlcuda::detail {

inline constexpr uint32_t kMaxCheckpointTensorRank = 16;
inline constexpr uint32_t kMaxCheckpointStringBytes = 1U << 20;

struct FileCloser {
  void operator()(FILE *file) const {
    if (file != nullptr) {
      std::fclose(file);
    }
  }
};

using FilePtr = std::unique_ptr<FILE, FileCloser>;

inline Status CloseFile(FilePtr *file, const char *context) {
  if (file == nullptr || !*file) {
    return Status::Ok();
  }
  FILE *raw = file->release();
  if (std::fclose(raw) != 0) {
    return Status::IoError(std::string("Failed to close ") + context);
  }
  return Status::Ok();
}

inline bool WriteExact(FILE *file, const void *data, size_t size) {
  return std::fwrite(data, 1, size, file) == size;
}

inline bool ReadExact(FILE *file, void *data, size_t size) {
  return std::fread(data, 1, size, file) == size;
}

inline Status WriteString(FILE *file, const std::string &text, const char *context) {
  if (text.size() > kMaxCheckpointStringBytes) {
    return Status::InvalidArgument(std::string(context) + " string is too large");
  }
  uint32_t len = static_cast<uint32_t>(text.size());
  if (!WriteExact(file, &len, sizeof(len))) {
    return Status::IoError(std::string("Failed to write ") + context + " string length");
  }
  if (len > 0 && !WriteExact(file, text.data(), len)) {
    return Status::IoError(std::string("Failed to write ") + context + " string bytes");
  }
  return Status::Ok();
}

inline Status ReadString(FILE *file, std::string *text, const char *context) {
  if (text == nullptr) {
    return Status::InvalidArgument("ReadString destination is null");
  }
  uint32_t len = 0;
  if (!ReadExact(file, &len, sizeof(len))) {
    return Status::IoError(std::string("Failed to read ") + context + " string length");
  }
  if (len > kMaxCheckpointStringBytes) {
    return Status::InvalidArgument(std::string(context) + " string is too large");
  }
  text->assign(len, '\0');
  if (len > 0 && !ReadExact(file, text->data(), len)) {
    return Status::IoError(std::string("Failed to read ") + context + " string bytes");
  }
  return Status::Ok();
}

inline Result<uint64_t> TensorByteSizeForShape(DType dtype, const std::vector<int64_t> &shape,
                                               const char *context) {
  size_t dtype_size = DTypeSize(dtype);
  if (dtype_size == 0) {
    return Status::InvalidArgument(std::string("Unsupported ") + context + " dtype");
  }
  auto numel_result = ShapeNumel(shape);
  if (!numel_result.ok()) {
    return numel_result.status();
  }
  int64_t numel = numel_result.value();
  if (static_cast<uint64_t>(numel) >
      std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dtype_size)) {
    return Status::InvalidArgument(std::string(context) + " byte size overflow");
  }
  return static_cast<uint64_t>(numel) * static_cast<uint64_t>(dtype_size);
}

inline Status CopyDeviceToHost(RuntimeContext &ctx, const Tensor &src, std::vector<char> *dst) {
  if (dst == nullptr) {
    return Status::InvalidArgument("CopyDeviceToHost destination is null");
  }
  dst->resize(src.bytes());
  if (dst->empty()) {
    return Status::Ok();
  }
  DLCUDA_RETURN_IF_ERROR(src.CopyToHost(dst->data(), dst->size(), ctx.stream()));
  return ctx.Synchronize();
}

inline Status CopyHostToDevice(RuntimeContext &ctx, const std::vector<char> &src, Tensor *dst,
                               const char *size_mismatch_message) {
  if (dst == nullptr || !dst->defined()) {
    return Status::InvalidArgument("CopyHostToDevice destination is undefined");
  }
  if (src.empty()) {
    return Status::Ok();
  }
  if (src.size() != dst->bytes()) {
    return Status::InvalidArgument(size_mismatch_message);
  }
  DLCUDA_RETURN_IF_ERROR(dst->CopyFromHost(src.data(), src.size(), ctx.stream()));
  return ctx.Synchronize();
}

struct HostTensorRecord {
  DType dtype = DType::kFloat32;
  std::vector<int64_t> shape;
  std::vector<char> bytes;
};

inline Status WriteNamedTensor(RuntimeContext &ctx, FILE *file, const std::string &name,
                               const Tensor &tensor, const char *context,
                               const char *tensor_label) {
  DLCUDA_RETURN_IF_ERROR(WriteString(file, name, context));
  uint32_t dtype = static_cast<uint32_t>(tensor.dtype());
  if (!WriteExact(file, &dtype, sizeof(dtype))) {
    return Status::IoError(std::string("Failed to write ") + tensor_label + " dtype");
  }
  if (tensor.shape().size() > kMaxCheckpointTensorRank) {
    return Status::InvalidArgument(std::string(tensor_label) + " rank is too large: " + name);
  }
  uint32_t rank = static_cast<uint32_t>(tensor.shape().size());
  if (!WriteExact(file, &rank, sizeof(rank))) {
    return Status::IoError(std::string("Failed to write ") + tensor_label + " rank");
  }
  if (rank > 0 && !WriteExact(file, tensor.shape().data(), rank * sizeof(int64_t))) {
    return Status::IoError(std::string("Failed to write ") + tensor_label + " shape");
  }
  uint64_t bytes = static_cast<uint64_t>(tensor.bytes());
  if (!WriteExact(file, &bytes, sizeof(bytes))) {
    return Status::IoError(std::string("Failed to write ") + tensor_label + " byte size");
  }

  std::vector<char> host_data;
  DLCUDA_RETURN_IF_ERROR(CopyDeviceToHost(ctx, tensor, &host_data));
  if (bytes > 0 && !WriteExact(file, host_data.data(), static_cast<size_t>(bytes))) {
    return Status::IoError(std::string("Failed to write ") + tensor_label + " bytes");
  }
  return Status::Ok();
}

inline Status ReadNamedTensor(FILE *file, const char *context, const char *tensor_label,
                              std::string *name, HostTensorRecord *record) {
  if (name == nullptr || record == nullptr) {
    return Status::InvalidArgument("ReadNamedTensor destination is null");
  }
  DLCUDA_RETURN_IF_ERROR(ReadString(file, name, context));

  uint32_t dtype_u32 = 0;
  if (!ReadExact(file, &dtype_u32, sizeof(dtype_u32))) {
    return Status::IoError(std::string("Failed to read ") + tensor_label + " dtype");
  }
  DType dtype = static_cast<DType>(dtype_u32);
  if (DTypeSize(dtype) == 0) {
    return Status::InvalidArgument(std::string("Unsupported ") + context + " dtype");
  }

  uint32_t rank = 0;
  if (!ReadExact(file, &rank, sizeof(rank))) {
    return Status::IoError(std::string("Failed to read ") + tensor_label + " rank");
  }
  if (rank > kMaxCheckpointTensorRank) {
    return Status::InvalidArgument(std::string(context) + " tensor rank is too large");
  }

  record->dtype = dtype;
  record->shape.resize(rank);
  if (rank > 0 && !ReadExact(file, record->shape.data(), rank * sizeof(int64_t))) {
    return Status::IoError(std::string("Failed to read ") + tensor_label + " shape");
  }

  uint64_t bytes = 0;
  if (!ReadExact(file, &bytes, sizeof(bytes))) {
    return Status::IoError(std::string("Failed to read ") + tensor_label + " byte size");
  }
  std::string tensor_context = std::string(context) + " tensor";
  auto expected_bytes = TensorByteSizeForShape(dtype, record->shape, tensor_context.c_str());
  if (!expected_bytes.ok()) {
    return expected_bytes.status();
  }
  if (bytes != expected_bytes.value()) {
    return Status::InvalidArgument(tensor_context + " byte size mismatch");
  }
  if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    return Status::InvalidArgument(tensor_context + " byte size is too large");
  }

  record->bytes.resize(static_cast<size_t>(bytes));
  if (bytes > 0 && !ReadExact(file, record->bytes.data(), static_cast<size_t>(bytes))) {
    return Status::IoError(std::string("Failed to read ") + tensor_label + " bytes");
  }
  return Status::Ok();
}

inline Status RestoreNamedTensor(RuntimeContext &ctx, const HostTensorRecord &record, Tensor *dst,
                                 const std::string &name, const char *context) {
  if (dst == nullptr || !dst->defined()) {
    return Status::InvalidArgument(std::string(context) + " destination is undefined: " + name);
  }
  if (record.dtype != dst->dtype()) {
    return Status::InvalidArgument(std::string(context) + " dtype mismatch: " + name +
                                   " expected " + DTypeName(dst->dtype()) + " got " +
                                   DTypeName(record.dtype));
  }
  if (record.shape != dst->shape()) {
    return Status::InvalidArgument(std::string(context) + " shape mismatch: " + name);
  }
  if (record.bytes.size() != dst->bytes()) {
    return Status::InvalidArgument(std::string(context) + " byte size mismatch: " + name);
  }
  std::string mismatch = std::string(context) + " byte size mismatch";
  return CopyHostToDevice(ctx, record.bytes, dst, mismatch.c_str());
}

} // namespace dlcuda::detail
