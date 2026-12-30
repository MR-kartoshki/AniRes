#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace anires {

enum class GateKind : uint32_t {
    None = 0,
    Linear = 1,
    Tanh = 2,
};

struct alignas(64) AsrHeader {
    char magic[4];            // "ASR1"
    uint32_t version;         // 1
    uint32_t width;           // channel width (32 reference)
    uint32_t blocks;          // residual block count (5 reference)
    uint32_t gate_kind;       // GateKind
    uint32_t scale;           // 2, 3, or 4
    uint32_t flags;           // bit 0 = fp16 payload
    uint32_t payload_bytes;   // byte size following header
    uint8_t payload_sha256[32];
};
static_assert(sizeof(AsrHeader) == 64, "AsrHeader must be 64 bytes");

struct AsrModel {
    AsrHeader header{};
    std::vector<uint8_t> payload;  // raw FP16 tensors matching export_asr.py

    uint32_t width() const { return header.width; }
    uint32_t blocks() const { return header.blocks; }
    GateKind gate_kind() const { return static_cast<GateKind>(header.gate_kind); }
    uint32_t scale() const { return header.scale; }
};

AsrModel load_asr_model(const std::string& path);

}  // namespace anires
