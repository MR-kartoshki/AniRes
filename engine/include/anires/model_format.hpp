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

enum class SkipKind : uint16_t {
    Bicubic = 0,
    LearnedNear = 1,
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

struct alignas(64) Asr2Header {
    char magic[4];            // "ASR2"
    uint32_t version;         // 2
    uint16_t poly_p;          // 2 (polyphase contraction)
    uint16_t width;           // C (multiple of 16)
    uint16_t expand;          // E (multiple of 16)
    uint16_t blocks;          // B
    uint16_t gate_kind;       // GateKind
    uint16_t scale;           // 2, 3, or 4
    uint16_t skip_kind;       // SkipKind
    uint16_t flags;           // bit 0 = fp16 payload
    uint32_t payload_bytes;   // byte size following header
    uint32_t reserved;        // 0
    uint8_t payload_sha256[32];
};
static_assert(sizeof(Asr2Header) == 64, "Asr2Header must be 64 bytes");

struct AsrModel {
    bool is_v2 = false;
    AsrHeader header{};
    Asr2Header header2{};
    std::vector<uint8_t> payload;  // raw FP16 tensors

    uint32_t width() const { return is_v2 ? header2.width : header.width; }
    uint32_t expand() const { return is_v2 ? header2.expand : header.width; }
    uint32_t blocks() const { return is_v2 ? header2.blocks : header.blocks; }
    uint32_t poly_p() const { return is_v2 ? header2.poly_p : 1; }
    SkipKind skip_kind() const { return is_v2 ? static_cast<SkipKind>(header2.skip_kind) : SkipKind::LearnedNear; }
    GateKind gate_kind() const {
        return static_cast<GateKind>(is_v2 ? header2.gate_kind : header.gate_kind);
    }
    uint32_t scale() const { return is_v2 ? header2.scale : header.scale; }
};

AsrModel load_asr_model(const std::string& path);

}  // namespace anires
