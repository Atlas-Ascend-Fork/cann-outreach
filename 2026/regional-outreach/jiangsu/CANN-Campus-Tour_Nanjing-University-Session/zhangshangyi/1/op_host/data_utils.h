/**
 * @file data_utils.h
 * @brief add_custom 工程 Host 侧辅助函数：ACL 返回值检查、二进制文件读写。
 *
 *        仅使用 C++ 标准库，不依赖 POSIX 头文件，便于在不同 CANN 环境下复用。
 */
#ifndef DATA_UTILS_H
#define DATA_UTILS_H

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "acl/acl.h"

#define INFO_LOG(fmt, args...)  fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define WARN_LOG(fmt, args...)  fprintf(stdout, "[WARN]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stderr, "[ERROR] " fmt "\n", ##args)

/* ACL 接口返回值检查：失败时打印文件/行号与错误码并终止程序。 */
#define CHECK_ACL(expr)                                                                  \
    do {                                                                                 \
        aclError aclRet = (expr);                                                           \
        if (aclRet != ACL_ERROR_NONE) {                                                      \
            fprintf(stderr, "[ERROR] %s:%d aclError = %d\n", __FILE__, __LINE__,         \
                    static_cast<int>(aclRet));                                               \
            std::exit(EXIT_FAILURE);                                                         \
        }                                                                                    \
    } while (0)

/**
 * @brief 从二进制文件读取 expectSize 字节到 buffer 起始处
 * @param filePath    文件路径
 * @param expectSize  期望读到的字节数（输入张量的有效数据长度）
 * @param buffer      目标缓冲区
 * @param bufferSize  缓冲区总大小（含 32B 对齐补零区，必须 >= expectSize）
 * @return            是否读取成功
 */
inline bool ReadFile(const std::string &filePath, size_t expectSize, void *buffer,
                     size_t bufferSize)
{
    if (buffer == nullptr || expectSize > bufferSize) {
        ERROR_LOG("invalid buffer for %s", filePath.c_str());
        return false;
    }
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        ERROR_LOG("open file failed: %s", filePath.c_str());
        return false;
    }
    file.seekg(0, std::ios::end);
    size_t fileSize = static_cast<size_t>(static_cast<std::streamoff>(file.tellg()));
    file.seekg(0, std::ios::beg);
    if (fileSize != expectSize) {
        ERROR_LOG("file size mismatch: %s, expect %zu bytes, got %zu bytes",
                  filePath.c_str(), expectSize, fileSize);
        return false;
    }
    file.read(static_cast<char *>(buffer), static_cast<std::streamsize>(expectSize));
    return file.good();
}

/**
 * @brief 将缓冲区前 size 字节写入二进制文件
 */
inline bool WriteFile(const std::string &filePath, const void *buffer, size_t size)
{
    if (buffer == nullptr) {
        ERROR_LOG("write file failed: buffer is nullptr");
        return false;
    }
    std::ofstream file(filePath, std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        ERROR_LOG("open file failed: %s", filePath.c_str());
        return false;
    }
    file.write(static_cast<const char *>(buffer), static_cast<std::streamsize>(size));
    return file.good();
}

#endif  // DATA_UTILS_H
