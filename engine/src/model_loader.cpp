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

    AsrModel model;
    ifs.read(reinterpret_cast<char*>(&model.header), sizeof(AsrHeader));
    if (std::memcmp(model.header.magic, "ASR1", 4) != 0) {
        throw std::runtime_error("Invalid .asr magic: " + path);
    }
    if (model.header.version != 1) {
        throw std::runtime_error("Unsupported .asr version");
    }
    if (model.header.width != 32) {
        throw std::runtime_error("Native SM86 kernel currently targets width=32");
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

}  // namespace anires
