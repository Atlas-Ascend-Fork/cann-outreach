/*!
 * ile addcmul.cpp
  * rief Addcmul 算子 kernel 入口
   */

   #include "addcmul.h"

   // 评测编译框框架会以 addcmul<字面量> 的形式调用本入口（模板参数为非类型值），
   // 因此入口使用非类型模板参数 schMode，再在函数体内按 schMode 分发到具体 dtype。
   template <uint32_t schMode>
   __global__ __aicore__ void addcmul(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
   {
   REGISTER_TILING_DEFAULT(AddcmulTilingData);
   GET_TILING_DATA_WITH_STRUCT(AddcmulTilingData, tilingData, tiling);
   if constexpr (schMode == ADDCMUL_TPL_SCH_MODE_0) {
   NsAddcmul::Addcmul<float> op;
   op.Init(input, x1, x2, y, &tilingData);
   op.Process();
   }
   if constexpr (schMode == ADDCMUL_TPL_SCH_MODE_1) {
   NsAddcmul::Addcmul<half> op;
   op.Init(input, x1, x2, y, &tilingData);
   op.Process();
   }
   }
   