#pragma once
/**
 * Minimal read-only .npz / .npy loader for the add_custom verification program.
 *
 * Supports:
 *   - .npz archives written by numpy with np.savez (uncompressed, zip method 0)
 *   - .npy arrays with little-endian dtype '<f2' (float16), '<f4' or '<f8'
 *
 * Arrays are returned as flat std::vector<float> (float16 / float64 are
 * converted to float). This is intentionally dependency-free: no zlib, no
 * python.
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace npy {

// ---- IEEE half <-> float ----------------------------------------------------
inline float halfToFloat(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (uint32_t)(h & 0x7C00u) >> 10;
    const uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign; // +/- 0
        } else {
            uint32_t m = mant;
            uint32_t e = 0u;
            while ((m & 0x400u) == 0u) {
                m <<= 1u;
                ++e;
            }
            m &= 0x3FFu;
            bits = sign | ((127u - 15u - e) << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13); // inf / nan
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ---- zip container (store method only) --------------------------------------
struct ZipEntry {
    std::string name;
    uint32_t method; // 0 = store, 8 = deflate (not supported here)
    uint32_t compressedSize;
    uint32_t uncompressedSize;
    uint32_t localHeaderOffset;
};

inline uint16_t rdU16(const char *p)
{
    return (uint16_t)(uint8_t)p[0] | ((uint16_t)(uint8_t)p[1] << 8);
}

inline uint32_t rdU32(const char *p)
{
    return (uint32_t)(uint8_t)p[0] | ((uint32_t)(uint8_t)p[1] << 8) |
           ((uint32_t)(uint8_t)p[2] << 16) | ((uint32_t)(uint8_t)p[3] << 24);
}

class NpzFile {
public:
    explicit NpzFile(const std::string &path) { load(path); }

    std::vector<float> getFloatArray(const std::string &name) const
    {
        const ZipEntry *entry = nullptr;
        for (const ZipEntry &e : entries_) {
            if (e.name == name || e.name == name + ".npy") {
                entry = &e;
                break;
            }
        }
        if (entry == nullptr) {
            throw std::runtime_error("entry '" + name + "' not found in npz");
        }
        return parseNpy(extract(*entry));
    }

private:
    void load(const std::string &path)
    {
        std::FILE *f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            throw std::runtime_error("cannot open " + path);
        }
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        buf_.resize((size_t)size);
        if (size > 0 && std::fread(buf_.data(), 1, (size_t)size, f) != (size_t)size) {
            std::fclose(f);
            throw std::runtime_error("cannot read " + path);
        }
        std::fclose(f);

        // Locate the End Of Central Directory record (scan backwards).
        int64_t i = (int64_t)buf_.size() - 22;
        for (; i >= 0 && i >= (int64_t)buf_.size() - 22 - 0xFFFF; --i) {
            if ((uint8_t)buf_[i] == 'P' && (uint8_t)buf_[i + 1] == 'K' &&
                (uint8_t)buf_[i + 2] == 0x05 && (uint8_t)buf_[i + 3] == 0x06) {
                break;
            }
        }
        if (i < 0) {
            throw std::runtime_error("no zip end-of-central-directory record in " + path);
        }
        const uint16_t count = rdU16(buf_.data() + i + 10);
        size_t off = (size_t)i + rdU32(buf_.data() + i + 12);
        for (uint16_t k = 0; k < count; ++k) {
            if (buf_[off] != 'P' || buf_[off + 1] != 'K' || buf_[off + 2] != 0x01 ||
                buf_[off + 3] != 0x02) {
                throw std::runtime_error("bad central directory entry");
            }
            ZipEntry e;
            e.method = rdU16(buf_.data() + off + 10);
            e.compressedSize = rdU32(buf_.data() + off + 20);
            e.uncompressedSize = rdU32(buf_.data() + off + 24);
            const uint16_t nameLen = rdU16(buf_.data() + off + 28);
            const uint16_t extraLen = rdU16(buf_.data() + off + 30);
            const uint16_t commentLen = rdU16(buf_.data() + off + 32);
            e.localHeaderOffset = rdU32(buf_.data() + off + 42);
            e.name.assign(buf_.data() + off + 46, (size_t)nameLen);
            off += 46 + (size_t)nameLen + (size_t)extraLen + (size_t)commentLen;
            entries_.push_back(std::move(e));
        }
    }

    std::vector<char> extract(const ZipEntry &e) const
    {
        const size_t lh = (size_t)e.localHeaderOffset;
        if (buf_[lh] != 'P' || buf_[lh + 1] != 'K' || buf_[lh + 2] != 0x03 ||
            buf_[lh + 3] != 0x04) {
            throw std::runtime_error("bad local file header for " + e.name);
        }
        const uint16_t nameLen = rdU16(buf_.data() + lh + 26);
        const uint16_t extraLen = rdU16(buf_.data() + lh + 28);
        const char *data = buf_.data() + lh + 30 + (size_t)nameLen + (size_t)extraLen;
        if (e.method != 0) {
            throw std::runtime_error(
                "compressed npz entry '" + e.name +
                "' is not supported; generate data with np.savez (uncompressed)");
        }
        return std::vector<char>(data, data + (size_t)e.compressedSize);
    }

    std::vector<char> buf_;
    std::vector<ZipEntry> entries_;
};

// ---- .npy array -------------------------------------------------------------
inline std::vector<float> parseNpy(const std::vector<char> &raw)
{
    if (raw.size() < 10 || std::memcmp(raw.data(), "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("not an .npy file");
    }
    const uint8_t ver = (uint8_t)raw[6];
    uint32_t headerLen = 0;
    size_t off = 0;
    if (ver == 1) {
        headerLen = rdU16(raw.data() + 8);
        off = 10;
    } else if (ver == 2) {
        headerLen = rdU32(raw.data() + 8);
        off = 12;
    } else {
        throw std::runtime_error("unsupported npy version");
    }
    const std::string header(raw.data() + off, headerLen);
    off += headerLen;

    // Extract the 'descr' field, e.g. '<f2'.
    const size_t descrIt = header.find("'descr'");
    if (descrIt == std::string::npos) {
        throw std::runtime_error("missing descr in npy header");
    }
    const size_t q1 = header.find('\'', descrIt + 7);
    const size_t q2 = header.find('\'', q1 + 1);
    const std::string descr = header.substr(q1 + 1, q2 - q1 - 1);

    const char *src = raw.data() + off;
    const size_t remaining = raw.size() - off;
    std::vector<float> out;

    if (descr == "<f2") {
        out.reserve(remaining / 2);
        for (size_t i = 0; i + 1 < remaining; i += 2) {
            const uint16_t h = (uint16_t)(uint8_t)src[i] | ((uint16_t)(uint8_t)src[i + 1] << 8);
            out.push_back(halfToFloat(h));
        }
    } else if (descr == "<f4") {
        out.reserve(remaining / 4);
        for (size_t i = 0; i + 4 <= remaining; i += 4) {
            float v = 0.0f;
            std::memcpy(&v, src + i, 4);
            out.push_back(v);
        }
    } else if (descr == "<f8") {
        out.reserve(remaining / 8);
        for (size_t i = 0; i + 8 <= remaining; i += 8) {
            double v = 0.0;
            std::memcpy(&v, src + i, 8);
            out.push_back((float)v);
        }
    } else {
        throw std::runtime_error("unsupported dtype: " + descr);
    }
    return out;
}

// Load one array (e.g. "x") from an .npz file as flat float values.
inline std::vector<float> loadNpzAsFloat(const std::string &path, const std::string &name)
{
    NpzFile f(path);
    return f.getFloatArray(name);
}

} // namespace npy
