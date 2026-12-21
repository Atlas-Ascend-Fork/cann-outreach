/**
 * add_custom 精度比对辅助程序（Host 侧，x86 可运行）
 *
 * 读取 gen_data.py 生成的 x.dat / y.dat 与实测结果 z.dat，
 * 在 float16 精度下逐元素比对 z 与参考值 z_ref = x + y，
 * 输出最大绝对误差与通过率，全部通过返回 0，否则返回 1。
 *
 * 编译与运行（无需 CANN 环境）：
 *   g++ -O2 -std=c++17 -o precision_check scripts/precision_check.cpp
 *   ./precision_check test_data/x.dat test_data/y.dat test_data/z.dat \
 *       test_data/z_ref.dat 8 256
 *
 * 数据文件均为 ND 连续布局的 raw float16（每个元素 2 字节）。
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <vector>

// float16 <-> float32 转换（IEEE 754 half）
static float half2float(uint16_t h)
{
    uint32_t sign = (h >> 15) & 0x1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign << 31;  // +/-0
        } else {
            // denormal -> normalize
            exp = 127 - 15 + 1;
            uint32_t m = frac;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                exp--;
            }
            m &= 0x3FFu;
            bits = (sign << 31) | (exp << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | (0xFFu << 23) | (frac << 13);  // inf/nan
    } else {
        bits = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t float2half(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 31) & 0x1u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t frac = bits & 0x7FFFFFu;
    if (exp > 15) {
        return static_cast<uint16_t>((sign << 15) | 0x7C00u);  // inf
    }
    if (exp < -14) {
        if (exp < -24) {
            return static_cast<uint16_t>(sign << 15);  // underflow to zero
        }
        frac |= 0x800000u;
        int shift = -14 - exp + 13;
        uint32_t rounded = (frac + (1u << (shift - 1)) ) >> shift;
        return static_cast<uint16_t>((sign << 15) | rounded);
    }
    uint32_t h = (sign << 15) |
                  static_cast<uint32_t>(exp + 15) << 10 |
                  (frac >> 13);
    if ((frac & 0x1FFFu) > 0x1000u) {
        h += 1;  // round to nearest (ties away, sufficient for check)
    }
    return static_cast<uint16_t>(h);
}

static std::vector<uint16_t> readFile(const char *path, size_t expectBytes)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: cannot open %s\n", path);
        std::exit(2);
    }
    size_t size = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    if (size != expectBytes) {
        std::fprintf(stderr, "ERROR: %s size mismatch: got %zu, expect %zu\n",
                     path, size, expectBytes);
        std::exit(2);
    }
    std::vector<uint16_t> buf(size / 2);
    ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(size));
    return buf;
}

int main(int argc, char **argv)
{
    if (argc != 7) {
        std::fprintf(stderr,
            "usage: %s x.dat y.dat z.dat z_ref.dat N2 N1\n", argv[0]);
        return 2;
    }
    size_t n2 = std::strtoull(argv[5], nullptr, 10);
    size_t n1 = std::strtoull(argv[6], nullptr, 10);
    size_t count = n2 * n1;
    size_t bytes = count * 2;

    std::vector<uint16_t> x = readFile(argv[1], bytes);
    std::vector<uint16_t> y = readFile(argv[2], bytes);
    std::vector<uint16_t> z = readFile(argv[3], bytes);
    std::vector<uint16_t> zRef = readFile(argv[4], bytes);

    const float atol = 1e-2f;
    const float rtol = 1e-2f;
    double maxDiff = 0.0;
    size_t passCount = 0;
    for (size_t i = 0; i < count; ++i) {
        float fx = half2float(x[i]);
        float fy = half2float(y[i]);
        float fz = half2float(z[i]);
        float fzRef = half2float(zRef[i]);
        // 参考值按 float16 精度重算一次，消除生成端与比对端舍入差异
        float refHalf = half2float(float2half(fx + fy));
        (void)fzRef;
        float diff = std::fabs(fz - refHalf);
        float tol = atol + rtol * std::fabs(refHalf);
        if (diff <= tol) {
            ++passCount;
        }
        if (diff > maxDiff) {
            maxDiff = static_cast<double>(diff);
        }
    }

    double passRate = static_cast<double>(passCount) / static_cast<double>(count);
    std::printf("precision_check: max abs diff = %.6e, pass rate = %.4f%%\n",
                maxDiff, passRate * 100.0);
    if (passCount == count) {
        std::printf("precision_check: PASS\n");
        return 0;
    }
    std::printf("precision_check: FAIL (%zu / %zu mismatch)\n",
                count - passCount, count);
    return 1;
}