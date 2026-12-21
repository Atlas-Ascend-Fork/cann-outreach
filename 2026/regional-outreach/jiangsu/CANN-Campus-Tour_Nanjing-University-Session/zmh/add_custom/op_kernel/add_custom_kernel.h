/**
 * @file add_custom_kernel.h
 * @brief add_custom 算子 Kernel 侧类定义（Ascend C）。
 *
 * 算子功能：z = x + y（逐元素加法）
 *   - 输入 x: [N2, N1] float16 ND
 *   - 输入 y: [N2, N1] float16 ND
 *   - 输出 z: [N2, N1] float16 ND
 *
 * 说明：
 *   - Kernel 在 NPU AI Core 上执行，使用 Ascend C 编程语言。
 *   - 本文件定义 KernelAddCustom 类，封装数据搬运与计算逻辑。
 *   - 依赖 Ascend C 头文件（kernel_operator.h / tensor.h 等，随 CANN toolkit 提供）。
 */

#ifndef ADD_CUSTOM_KERNEL_H
#define ADD_CUSTOM_KERNEL_H

#include "kernel_operator.h"      // Ascend C 核心头文件（lib/cann/... 提供）
#include "lib/tensor.h"          // Tensor 相关接口
#include "add_custom_tiling.h"   // tiling 参数定义（Host 与 Kernel 共享）

namespace AddCustom {

    /**
     * @brief KernelAddCustom 类：封装逐元素加法核函数逻辑。
     *
     * 执行流程（每核）：
     *   1. 根据 blockIdx 计算本核处理的数据偏移；
     *   2. 循环处理每个 block（blockFactor 个元素）；
     *   3. 每次循环：
     *      a. 从 GM（Global Memory）搬运 x、y 数据到 UB（Unified Buffer）；
     *      b. 在 UB 中执行逐元素加法（x + y -> z）；
     *      c. 将结果从 UB 搬运回 GM。
     *
     * 数据类型：float16（half）。
     * 数据格式：ND（连续存储）。
     */
    class KernelAddCustom {
    public:
        /**
         * @brief 构造函数。
         */
        __aicore__ inline KernelAddCustom() {}

        /**
         * @brief 初始化 Kernel，绑定 GM 地址与 tiling 参数。
         *
         * @param xGm   输入 x 的 GM 地址。
         * @param yGm   输入 y 的 GM 地址。
         * @param zGm   输出 z 的 GM 地址。
         * @param tiling tiling 参数（由 Host 侧计算并传入）。
         */
        __aicore__ inline void Init(__gm__ half *xGm, __gm__ half *yGm, __gm__ half *zGm,
                                   const AddCustomTiling::TilingData &tiling)
        {
            // 保存 GM 地址与 tiling 参数
            xGlobal_ = xGm;
            yGlobal_ = yGm;
            zGlobal_ = zGm;
            tiling_ = tiling;

            // 计算本核偏移
            uint32_t coreIdx = GetBlockIdx();
            if (coreIdx >= tiling.usedCoreNum) {
                // 超出实际使用核数的 core 直接返回（不处理数据）
                validCore_ = false;
                return;
            }
            validCore_ = true;

            // 本核起始偏移（元素索引）
            coreOffset_ = static_cast<uint64_t>(coreIdx) * ((tiling.totalLength + tiling.usedCoreNum - 1) / tiling.usedCoreNum);
            // 按 ALIGN_SIZE 对齐（避免跨块边界）
            coreOffset_ = AddCustomTiling::alignUp(coreOffset_, AddCustomTiling::ALIGN_SIZE);
            if (coreOffset_ >= tiling.totalLength) {
                validCore_ = false;
            }

            // 初始化 Tensor（用于 UB 数据管理）
            xTensor_.SetGlobalBuffer(xGm + coreOffset_, tiling.blockFactor);
            yTensor_.SetGlobalBuffer(yGm + coreOffset_, tiling.blockFactor);
            zTensor_.SetGlobalBuffer(zGm + coreOffset_, tiling.blockFactor);

            // 分配 UB 队列（double buffer 提升吞吐）
            xQueue_.InitBuffer(xFifo_, 2, tiling.blockFactor * sizeof(half));
            yQueue_.InitBuffer(yFifo_, 2, tiling.blockFactor * sizeof(half));
            zQueue_.InitBuffer(zFifo_, 2, tiling.blockFactor * sizeof(half));
        }

        /**
         * @brief 执行核函数：逐元素加法。
         *
         * 流程：
         *   - 循环处理每个 block（blockNum 个 block，最后一个可能是 tail）；
         *   - 每次循环搬运 x、y 到 UB，执行加法，搬运结果到 GM。
         */
        __aicore__ inline void Process()
        {
            if (!validCore_) {
                return;  // 非有效 core，直接返回
            }

            uint32_t blockNum = tiling_.blockNum;
            uint64_t blockFactor = tiling_.blockFactor;
            uint64_t tailLength = tiling_.tailLength;

            // 循环处理每个 block
            for (uint32_t i = 0; i < blockNum; ++i) {
                uint64_t currentOffset = coreOffset_ + static_cast<uint64_t>(i) * blockFactor;

                // 判断当前 block 是否为尾块
                uint64_t currentLength = blockFactor;
                if (i == blockNum - 1 && tailLength > 0) {
                    currentLength = tailLength;
                }
                // 防止越界
                if (currentOffset + currentLength > tiling_.totalLength) {
                    currentLength = tiling_.totalLength - currentOffset;
                }
                if (currentLength == 0) {
                    break;
                }

                // 1. 搬运 x、y 数据到 UB
                CopyIn(currentOffset, currentLength);

                // 2. 执行逐元素加法
                Compute(currentLength);

                // 3. 搬运结果到 GM
                CopyOut(currentOffset, currentLength);
            }
        }

    private:
        /**
         * @brief 从 GM 搬运数据到 UB。
         *
         * @param offset  GM 起始偏移（元素索引）。
         * @param length  搬运元素数。
         */
        __aicore__ inline void CopyIn(uint64_t offset, uint64_t length)
        {
            // 获取输入队列的读写位置
            LocalTensor<half> xLocal = xQueue_.AllocTensor<half>();
            LocalTensor<half> yLocal = yQueue_.AllocTensor<half>();

            // 设置 Tensor 的 GM 地址与长度
            xTensor_.SetGlobalBuffer(xGlobal_ + offset, length);
            yTensor_.SetGlobalBuffer(yGlobal_ + offset, length);

            // 从 GM 搬运到 UB（DataCopy 接口）
            DataCopy(xLocal, xTensor_, length);
            DataCopy(yLocal, yTensor_, length);

            // 标记输入队列已写入
            xQueue_.EnQueue(xLocal);
            yQueue_.EnQueue(yLocal);
        }

        /**
         * @brief 在 UB 中执行逐元素加法。
         *
         * @param length 计算元素数。
         */
        __aicore__ inline void Compute(uint64_t length)
        {
            // 从队列读取输入
            LocalTensor<half> xLocal = xQueue_.DeQueue<half>();
            LocalTensor<half> yLocal = yQueue_.DeQueue<half>();

            // 分配输出队列
            LocalTensor<half> zLocal = zQueue_.AllocTensor<half>();

            // 执行逐元素加法：z = x + y
            // Ascend C 提供 Add 接口（或自定义循环）
            Add(zLocal, xLocal, yLocal, length);

            // 标记输出队列已写入
            zQueue_.EnQueue(zLocal);
        }

        /**
         * @brief 将结果从 UB 搬运到 GM。
         *
         * @param offset  GM 起始偏移（元素索引）。
         * @param length  搬运元素数。
         */
        __aicore__ inline void CopyOut(uint64_t offset, uint64_t length)
        {
            // 从队列读取输出
            LocalTensor<half> zLocal = zQueue_.DeQueue<half>();

            // 设置 Tensor 的 GM 地址与长度
            zTensor_.SetGlobalBuffer(zGlobal_ + offset, length);

            // 从 UB 搬运到 GM（DataCopy 接口）
            DataCopy(zTensor_, zLocal, length);

            // 标记输出队列已读取
            zQueue_.FreeTensor(zLocal);
        }

    private:
        // GM 地址（输入 x、y，输出 z）
        __gm__ half *xGlobal_;
        __gm__ half *yGlobal_;
        __gm__ half *zGlobal_;

        // tiling 参数
        AddCustomTiling::TilingData tiling_;

        // 本核信息
        uint32_t coreIdx_;         // 当前 core 索引
        uint64_t coreOffset_;    // 本核起始偏移（元素索引）
        bool validCore_;         // 是否为有效 core（参与计算）

        // Tensor（用于 GM 与 UB 数据管理）
        Tensor xTensor_;
        Tensor yTensor_;
        Tensor zTensor_;

        // 队列（double buffer 提升吞吐）
        // 说明：Ascend C 的 Queue 接口用于管理 UB 中的多 buffer 数据流。
        TQue<TPosition::VECCALC, 2> xQueue_;  // 输入 x 队列（2 buffer）
        TQue<TPosition::VECCALC, 2> yQueue_;  // 输入 y 队列（2 buffer）
        TQue<TPosition::VECCALC, 2> zQueue_;  // 输出 z 队列（2 buffer）

        // FIFO（底层存储）
        TPos<TPosition::VECCALC> xFifo_;
        TPos<TPosition::VECCALC> yFifo_;
        TPos<TPosition::VECCALC> zFifo_;
    };

} // namespace AddCustom

#endif // ADD_CUSTOM_KERNEL_H
