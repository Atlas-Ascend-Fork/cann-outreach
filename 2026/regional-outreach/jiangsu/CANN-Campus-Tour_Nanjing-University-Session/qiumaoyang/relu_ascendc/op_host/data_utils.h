/**
 * @file data_utils.h
 * @brief Host 侧通用工具：二进制文件读写与日志宏。
 *
 * 说明：本头文件只被 Host 侧源码引用，不参与 Kernel 侧编译，
 *       因此可以安全使用标准库文件流与 POSIX 目录接口。
 */
#ifndef RELU_DATA_UTILS_H
#define RELU_DATA_UTILS_H

#include <sys/stat.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

#define INFO_LOG(fmt, ...) fprintf(stdout, "[INFO]  " fmt "\n", ##__VA_ARGS__)
#define WARN_LOG(fmt, ...) fprintf(stdout, "[WARN]  " fmt "\n", ##__VA_ARGS__)
#define ERROR_LOG(fmt, ...) fprintf(stderr, "[ERROR] " fmt "\n", ##__VA_ARGS__)

/**
 * @brief 递归创建文件所在目录（简化版 mkdir -p），目录已存在时忽略。
 * @param [in] filePath 目标文件路径
 */
inline void EnsureParentDirectory(const std::string &filePath)
{
    for (size_t i = 1U; i < filePath.size(); ++i) {
        if (filePath[i] != '/') {
            continue;
        }
        const std::string dir = filePath.substr(0U, i);
        if (dir.empty()) {
            continue;
        }
        // 目录已存在时 mkdir 返回非 0，这里无需处理，后续文件操作会给出明确错误
        (void)mkdir(dir.c_str(), S_IRWXU);
    }
}

/**
 * @brief 从二进制文件读取数据。
 * @param [in]  filePath   文件路径
 * @param [out] fileSize   实际读取的字节数
 * @param [out] buffer     目的缓冲区
 * @param [in]  bufferSize 目的缓冲区大小
 * @return 读取成功返回 true
 */
inline bool ReadFile(const std::string &filePath, size_t &fileSize, void *buffer, size_t bufferSize)
{
    if (buffer == nullptr || bufferSize == 0U) {
        ERROR_LOG("read file failed, invalid buffer, path = %s", filePath.c_str());
        return false;
    }

    std::ifstream file(filePath, std::ios::binary | std::ios::in);
    if (!file.is_open()) {
        ERROR_LOG("open file failed, path = %s", filePath.c_str());
        return false;
    }

    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    file.seekg(0, std::ios::beg);
    if (size <= 0) {
        ERROR_LOG("file is empty, path = %s", filePath.c_str());
        return false;
    }
    if (static_cast<size_t>(size) > bufferSize) {
        ERROR_LOG("file size %zu is larger than buffer size %zu, path = %s",
                  static_cast<size_t>(size), bufferSize, filePath.c_str());
        return false;
    }

    file.read(static_cast<char *>(buffer), size);
    if (!file.good() && !file.eof()) {
        ERROR_LOG("read file failed, path = %s", filePath.c_str());
        return false;
    }
    fileSize = static_cast<size_t>(size);
    return true;
}

/**
 * @brief 把数据写入二进制文件（自动创建父目录）。
 * @param [in] filePath 文件路径
 * @param [in] buffer   数据缓冲区
 * @param [in] size     写入字节数
 * @return 写入成功返回 true
 */
inline bool WriteFile(const std::string &filePath, const void *buffer, size_t size)
{
    if (buffer == nullptr || size == 0U) {
        ERROR_LOG("write file failed, invalid buffer, path = %s", filePath.c_str());
        return false;
    }

    EnsureParentDirectory(filePath);
    std::ofstream file(filePath, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!file.is_open()) {
        ERROR_LOG("open file failed, path = %s", filePath.c_str());
        return false;
    }

    file.write(static_cast<const char *>(buffer), static_cast<std::streamsize>(size));
    file.flush();
    if (!file.good()) {
        ERROR_LOG("write file failed, path = %s", filePath.c_str());
        return false;
    }
    return true;
}

#endif  // RELU_DATA_UTILS_H
