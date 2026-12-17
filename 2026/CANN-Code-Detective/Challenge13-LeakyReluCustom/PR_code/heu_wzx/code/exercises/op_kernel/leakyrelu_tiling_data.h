/*!
 * \file leakyrelu_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LEAKYRELU_TILING_DATA_H_
#define _LEAKYRELU_TILING_DATA_H_

struct LeakyreluTilingData {
    int64_t totalNum = 0;        // 总元素数量
    int64_t perCoreBlocks = 0;   // 每个核均分得到的 32B block 数
    int64_t tailBlocks = 0;      // 均分后剩余 block 数，前 tailBlocks 个核各多拿 1 个
    int64_t elemsPerBlock = 0;   // 一个 32B block 容纳的元素数（float: 8, half: 16）
    int64_t ubFactor = 0;        // 每次 UB 循环处理的元素数量（32B 对齐）
    float negative_slope = 0.01; // 负半轴斜率
};

// template<typename U, typename V>
// std::ostream& operator << (std::ostream & out, std::pair<U,V> p) {
//     out << "[" << p.first << "] = " << p.second;
//     return out;
// }

// template<typename T>
// std::ostream& operator << (std::ostream & out, std::vector<T> p) {
//     for(auto &t: p) {
//         out << t << std::endl;
//     }
//     return out;
// }

// std::ostream& operator << (std::ostream & out, LeakyreluTilingData data) {
//     std::vector<std::pair<std::string, int>> ve = {
//         std::make_pair("totalNum", data.totalNum),
//         std::make_pair("blockFactor", data.blockFactor),
//         std::make_pair("ubFactor", data.ubFactor)
//     };
//     out << ve;
//     return out;
// }
#endif
