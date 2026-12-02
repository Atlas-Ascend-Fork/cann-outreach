/*!
 * ile addcmul_def.cpp
  * rief Addcmul 算子定义（三输入 + 标量属性 value）
   */
   #include "register/op_def_registry.h"

   namespace ops {
   class Addcmul : public OpDef {
   public:
   explicit Addcmul(const char* name) : OpDef(name)
   {
   this->Input("input")
   .ParamType(REQUIRED)
   .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
   .Format({ge::FORMAT_ND, ge::FORMAT_ND})
   .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
   .AutoContiguous();
   this->Input("x1")
   .ParamType(REQUIRED)
   .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
   .Format({ge::FORMAT_ND, ge::FORMAT_ND})
   .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
   .AutoContiguous();
   this->Input("x2")
   .ParamType(REQUIRED)
   .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
   .Format({ge::FORMAT_ND, ge::FORMAT_ND})
   .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
   .AutoContiguous();
   this->Output("y")
   .ParamType(REQUIRED)
   .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
   .Format({ge::FORMAT_ND, ge::FORMAT_ND})
   .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
   .AutoContiguous();

   this->Attr("value")
   .AttrType(REQUIRED)
   .Float();

   this->AICore().AddConfig("ascend910b");
   }
   };
   OP_ADD(Addcmul);
   } // namespace ops
   