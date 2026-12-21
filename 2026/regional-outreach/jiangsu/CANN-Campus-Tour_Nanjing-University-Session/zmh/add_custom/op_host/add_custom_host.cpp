/**
 * @file add_custom_host.cpp
 * @brief add_custom 算子 Host 侧实现。
 *
 * 算子功能：z = x + y（逐元素加法）
 *   - 输入 x: [N2, N1] float16 ND
 *   - 输入 y: [N2, N1] float16 ND
 *   - 输出 z: [N2, N1] float16 ND
 *
 * 职责：
 *   - 推断输出 shape 与 dtype（InferShape / InferDataType）；
 *   - 校验输入合法性（维度、dtype、shape 一致性、ND 格式）；
 *   - 回调 tiling 函数计算切分参数（add_custom_tiling.cpp）；
 *   - 组装算子信息（op 类型、输入输出描述），供框架注册与调度。
 *
 * 说明：
 *   - 本文件为独立可编译的参考实现，依赖 ACL 头文件（随 CANN toolkit 提供）。
 *   - 若框架要求特定的注册宏（如 ASCENDC_OP_REGISTRY），请按目标 CANN 版本
 *     的自定义算子接入规范替换注册部分，其余逻辑（shape 推断、tiling 回调）
 *     保持不变即可。
 */

#include "add_custom_tiling.h"

#include <acl/acl.h>          // ACL 基础接口（CANN toolkit 提供）
#include <vector>
#include <string>
#include <cstring>
#include <iostream>

namespace AddCustom {

    // 算子名称与类型标识（与 Kernel 侧 extern "C" 入口保持一致）
    static const std::string kOpName = "AddCustom";
    static const std::string kOpImplName = "AddCustomKernel";

    // 支持的输入输出 dtype：float16
    static const aclDataType kSupportDtype = ACL_DT_FLOAT16;

    // 输入输出数量
    static constexpr int32_t kInputNum = 2;   // x, y
    static constexpr int32_t kOutputNum = 1;  // z

    /**
     * @brief 推断输出 shape。
     *
     * z 与 x（或 y）shape 相同：[N2, N1]。
     *
     * @param inputShapes  输入 shape 列表（x、y）。
     * @param outputShapes 输出 shape 列表（z），调用方预分配。
     * @return 0 成功；非 0 失败。
     */
    int64_t inferShape(const std::vector<std::vector<int64_t>> &inputShapes,
                       std::vector<std::vector<int64_t>> &outputShapes)
    {
        // 校验输入数量与维度
        if (static_cast<int64_t>(inputShapes.size()) != kInputNum) {
            std::cerr << "[AddCustom] InferShape: 输入数量应为 " << kInputNum << "，实际 "
                      << inputShapes.size() << std::endl;
            return -1;
        }
        for (size_t i = 0; i < inputShapes.size(); ++i) {
            if (inputShapes[i].size() != 2) {
                std::cerr << "[AddCustom] InferShape: 输入[" << i << "] 维度应为 2，实际 "
                          << inputShapes[i].size() << std::endl;
                return -1;
            }
        }
        // 校验 x、y shape 一致
        if (inputShapes[0] != inputShapes[1]) {
            std::cerr << "[AddCustom] InferShape: x 与 y shape 不一致" << std::endl;
            return -1;
        }

        // z shape = x shape
        outputShapes.resize(1);
        outputShapes[0] = inputShapes[0];
        return 0;
    }

    /**
     * @brief 推断输出 dtype。
     *
     * 输出 dtype 与输入相同：float16。
     *
     * @param inputDtypes  输入 dtype 列表。
     * @param outputDtypes 输出 dtype 列表，调用方预分配。
     * @return 0 成功；非 0 失败。
     */
    int64_t inferDataType(const std::vector<aclDataType> &inputDtypes,
                         std::vector<aclDataType> &outputDtypes)
    {
        if (static_cast<int64_t>(inputDtypes.size()) != kInputNum) {
            std::cerr << "[AddCustom] InferDataType: 输入数量应为 " << kInputNum << std::endl;
            return -1;
        }
        // 校验输入 dtype 均为 float16
        for (size_t i = 0; i < inputDtypes.size(); ++i) {
            if (inputDtypes[i] != kSupportDtype) {
                std::cerr << "[AddCustom] InferDataType: 输入[" << i << "] dtype 应为 float16"
                          << std::endl;
                return -1;
            }
        }
        outputDtypes.assign(1, kSupportDtype);
        return 0;
    }

    /**
     * @brief 校验输入合法性（维度、dtype、shape 一致性、ND 格式）。
     *
     * @param inputShapes  输入 shape。
     * @param inputDtypes  输入 dtype。
     * @param inputFormats 输入格式（应为 ND）。
     * @return 0 合法；非 0 非法。
     */
    int64_t checkInput(const std::vector<std::vector<int64_t>> &inputShapes,
                      const std::vector<aclDataType> &inputDtypes,
                      const std::vector<aclFormat> &inputFormats)
    {
        if (static_cast<int64_t>(inputShapes.size()) != kInputNum) {
            return -1;
        }
        // shape 一致性
        if (inputShapes[0] != inputShapes[1]) {
            std::cerr << "[AddCustom] CheckInput: x 与 y shape 不一致" << std::endl;
            return -1;
        }
        // 维度为 2
        if (inputShapes[0].size() != 2 || inputShapes[1].size() != 2) {
            std::cerr << "[AddCustom] CheckInput: 维度应为 2" << std::endl;
            return -1;
        }
        // dtype 为 float16
        for (auto dt : inputDtypes) {
            if (dt != kSupportDtype) {
                std::cerr << "[AddCustom] CheckInput: dtype 应为 float16" << std::endl;
                return -1;
            }
        }
        // 格式为 ND
        for (auto fmt : inputFormats) {
            if (fmt != ACL_FORMAT_ND) {
                std::cerr << "[AddCustom] CheckInput: 格式应为 ND" << std::endl;
                return -1;
            }
        }
        return 0;
    }

    /**
     * @brief 算子信息描述结构体（供框架注册使用）。
     */
    struct OpInfo {
        std::string opName;       // 算子名称：AddCustom
        std::string opImplName;   // 算子实现名称：AddCustomKernel
        int32_t inputNum;         // 输入数量：2
        int32_t outputNum;        // 输出数量：1
        aclDataType dtype;        // 数据类型：float16
        aclFormat format;        // 数据格式：ND
        std::string formula;     // 数学公式：z = x + y
    };

    /**
     * @brief 获取算子信息。
     */
    inline OpInfo getOpInfo()
    {
        OpInfo info;
        info.opName = kOpName;
        info.opImplName = kOpImplName;
        info.inputNum = kInputNum;
        info.outputNum = kOutputNum;
        info.dtype = kSupportDtype;
        info.format = ACL_FORMAT_ND;
        info.formula = "z = x + y";
        return info;
    }

    /**
     * @brief 算子执行入口（Host 侧调度）。
     *
     * 流程：
     *   1. 校验输入；
     *   2. 推断输出 shape / dtype；
     *   3. 调用 tiling 函数计算切分参数；
     *   4. 调度 Kernel 执行（实际调度由框架完成，此处仅示意）。
     *
     * @param inputAddrs  输入设备地址（x、y）。
     * @param outputAddrs 输出设备地址（z）。
     * @param shape        输入 shape [N2, N1]。
     * @param availableCores 可用核数上限。
     * @return 0 成功；非 0 失败。
     */
    int64_t execute(uint64_t *inputAddrs, uint64_t *outputAddrs,
                   const int64_t *shape, uint32_t availableCores)
    {
        // 1. 构造 shape 向量用于校验
        std::vector<std::vector<int64_t>> inputShapes = {
            {shape[0], shape[1]},
            {shape[0], shape[1]}
        };
        std::vector<aclDataType> inputDtypes = {kSupportDtype, kSupportDtype};
        std::vector<aclFormat> inputFormats = {ACL_FORMAT_ND, ACL_FORMAT_ND};

        if (checkInput(inputShapes, inputDtypes, inputFormats) != 0) {
            return -1;
        }

        // 2. 推断输出
        std::vector<std::vector<int64_t>> outputShapes;
        if (inferShape(inputShapes, outputShapes) != 0) {
            return -1;
        }
        std::vector<aclDataType> outputDtypes;
        if (inferDataType(inputDtypes, outputDtypes) != 0) {
            return -1;
        }

        // 3. 计算 tiling 参数（序列化到临时缓冲区）
        uint8_t tilingBuffer[64];  // 足够容纳序列化后的 tiling 数据
        int64_t tilingSize = AddCustomTiling::addCustomTilingFunc(
            shape, 2, availableCores, tilingBuffer, sizeof(tilingBuffer));
        if (tilingSize <= 0) {
            std::cerr << "[AddCustom] execute: tiling 计算失败" << std::endl;
            return -1;
        }

        // 4. 调度 Kernel（实际工程中由框架根据 tiling 参数调度多核执行，
        //    此处仅示意：Kernel 入口为 extern "C" __global__ __aicore__ void add_custom(...)）
        //    示例调度（伪代码）：
        //    aclrtLaunchKernel(addCustomKernel, grid, block, args);
        (void)inputAddrs;
        (void)outputAddrs;
        (void)tilingBuffer;

        return 0;
    }

} // namespace AddCustom

/**
 * @brief C 接口封装：供外部（如 Python / 框架）调用。
 */
extern "C" {

    /**
     * @brief 算子执行 C 接口。
     *
     * @param xAddr    输入 x 设备地址。
     * @param yAddr    输入 y 设备地址。
     * @param zAddr    输出 z 设备地址。
     * @param shape    输入 shape [N2, N1]。
     * @param coreNum  可用核数上限。
     * @return 0 成功；非 0 失败。
     */
    int64_t add_custom_run(uint64_t xAddr, uint64_t yAddr, uint64_t zAddr,
                          const int64_t *shape, uint32_t coreNum)
    {
        uint64_t inputAddrs[2] = {xAddr, yAddr};
        uint64_t outputAddrs[1] = {zAddr};
        return AddCustom::execute(inputAddrs, outputAddrs, shape, coreNum);
    }

    /**
     * @brief 获取算子信息（JSON 字符串，静态分配）。
     *
     * @return JSON 字符串指针（静态存储，调用方无需释放）。
     */
    const char *add_custom_get_info()
    {
        static const char *info = R"({
  "op_type": "AddCustom",
  "op_impl": "AddCustomKernel",
  "input": ["x", "y"],
  "output": ["z"],
  "dtype": "float16",
  "format": "ND",
  "shape": "[N2, N1]",
  "formula": "z = x + y"
})";
        return info;
    }

} // extern "C"
