#include "anires/model_format.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace anires {

AsrModel load_asr_model(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open .asr model: " + path);
    }
    const auto file_size = static_cast<size_t>(ifs.tellg());
    if (file_size < sizeof(AsrHeader)) {
        throw std::runtime_error("Truncated .asr header: " + path);
    }
    ifs.seekg(0, std::ios::beg);

    char magic[4] = {};
    ifs.read(magic, 4);
    ifs.seekg(0, std::ios::beg);

    AsrModel model;
    if (std::memcmp(magic, "ASR1", 4) == 0) {
        ifs.read(reinterpret_cast<char*>(&model.header), sizeof(AsrHeader));
        if (model.header.version != 1) {
            throw std::runtime_error("Unsupported ASR1 version");
        }
        if (model.header.width != 32) {
            throw std::runtime_error("ASR1 native kernel currently targets width=32");
        }
        if (model.header.scale < 2 || model.header.scale > 4) {
            throw std::runtime_error("Unsupported .asr scale (expected 2, 3, or 4)");
        }
        if (file_size != sizeof(AsrHeader) + model.header.payload_bytes) {
            throw std::runtime_error(".asr payload size mismatch");
        }
        model.payload.resize(model.header.payload_bytes);
        ifs.read(reinterpret_cast<char*>(model.payload.data()), model.header.payload_bytes);
        return model;
    }

    if (std::memcmp(magic, "ASR2", 4) == 0) {
        model.is_v2 = true;
        ifs.read(reinterpret_cast<char*>(&model.header2), sizeof(Asr2Header));
        if (model.header2.version != 2) {
            throw std::runtime_error("Unsupported ASR2 version");
        }
        if (model.header2.poly_p != 2) {
            throw std::runtime_error("ASR2 native kernel currently targets poly_p=2");
        }
        if (model.header2.width == 0 || (model.header2.width % 16) != 0) {
            throw std::runtime_error("ASR2 width must be a positive multiple of 16");
        }
        if (model.header2.expand == 0 || (model.header2.expand % 16) != 0) {
            throw std::runtime_error("ASR2 expand must be a positive multiple of 16");
        }
        if (model.header2.blocks == 0) {
            throw std::runtime_error("ASR2 blocks must be >= 1");
        }
        if (model.header2.scale < 2 || model.header2.scale > 4) {
            throw std::runtime_error("Unsupported ASR2 scale (expected 2, 3, or 4)");
        }
        if (file_size != sizeof(Asr2Header) + model.header2.payload_bytes) {
            throw std::runtime_error("ASR2 payload size mismatch");
        }
        model.payload.resize(model.header2.payload_bytes);
        ifs.read(reinterpret_cast<char*>(model.payload.data()), model.header2.payload_bytes);
        return model;
    }

    throw std::runtime_error("Invalid .asr magic (expected ASR1 or ASR2): " + path);
}

}  // namespace anires
