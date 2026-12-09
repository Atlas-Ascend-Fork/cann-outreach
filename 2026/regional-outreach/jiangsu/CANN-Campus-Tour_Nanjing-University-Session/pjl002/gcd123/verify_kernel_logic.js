/**
 * gcd123 核函数逻辑本地校验（Node.js）
 *
 * 用途：在没有 CANN/NPU 的机器上，对 op_kernel/gcd123.cpp 的
 *      “广播索引映射 + 欧几里得 GCD”逻辑做独立复算验证。
 *      runKernel 与 C++ 核函数公式逐行对应；
 *      reference 用完全不同的实现方式（显式 4D 坐标遍历 + 试除法 gcd）。
 *
 * 运行：node verify_kernel_logic.js
 */
"use strict";

const MAX_DIM = 4;
const BLOCK_NUM = 8; // 与 op_host BLOCK_DIM 一致

/* ---------------- 与 C++ 核函数逐行对应的实现 ---------------- */

function shapeProduct(sh) {
  let p = 1;
  for (let k = 0; k < MAX_DIM; k++) p *= sh[k];
  return p;
}

// C++: static_cast<int32_t>(static_cast<float>(v)) 后取绝对值（向零截断）
function toAbsInt32(v) {
  let x = Math.trunc(v);
  return x < 0 ? -x : x;
}

// 欧几里得算法（与 C++ 相同）
function euclid(a, b) {
  while (b !== 0) {
    const t = a % b;
    a = b;
    b = t;
  }
  return a;
}

function runKernel(outShape4, selfShape4, otherShape4, selfData, otherData) {
  const outTotal = shapeProduct(outShape4);
  const outStride = [1, 1, 1, 1];
  const selfStride = [1, 1, 1, 1];
  const otherStride = [1, 1, 1, 1];
  for (let k = 2; k >= 0; k--) {
    outStride[k] = outStride[k + 1] * outShape4[k + 1];
    selfStride[k] = selfStride[k + 1] * selfShape4[k + 1];
    otherStride[k] = otherStride[k + 1] * otherShape4[k + 1];
  }
  const out = new Array(outTotal).fill(NaN);
  for (let blockIdx = 0; blockIdx < BLOCK_NUM; blockIdx++) {
    const perCore = Math.ceil(outTotal / BLOCK_NUM);
    const start = blockIdx * perCore;
    const remain = outTotal - start;
    const coreTotal = remain > perCore ? perCore : remain > 0 ? remain : 0;
    for (let i = 0; i < coreTotal; i++) {
      const gi = start + i;
      const c0 = Math.floor(gi / outStride[0]);
      const r1 = gi % outStride[0];
      const c1 = Math.floor(r1 / outStride[1]);
      const r2 = r1 % outStride[1];
      const c2 = Math.floor(r2 / outStride[2]);
      const c3 = r2 % outStride[2];
      const si = (c0 % selfShape4[0]) * selfStride[0]
               + (c1 % selfShape4[1]) * selfStride[1]
               + (c2 % selfShape4[2]) * selfStride[2]
               + (c3 % selfShape4[3]) * selfStride[3];
      const oi = (c0 % otherShape4[0]) * otherStride[0]
               + (c1 % otherShape4[1]) * otherStride[1]
               + (c2 % otherShape4[2]) * otherStride[2]
               + (c3 % otherShape4[3]) * otherStride[3];
      const a = toAbsInt32(selfData[si]);
      const b = toAbsInt32(otherData[oi]);
      out[gi] = euclid(a, b);
    }
  }
  return out;
}

/* ---------------- 独立参考实现（完全不同结构） ---------------- */

// 试除法 gcd（仅用于小值域交叉验证）
function gcdBrute(a, b) {
  if (a === 0 && b === 0) return 0;
  const m = Math.max(a, b);
  for (let d = m; d >= 1; d--) {
    if (a % d === 0 && b % d === 0) return d;
  }
  return 1;
}

// 显式 4D 坐标遍历；广播规则：shape_k==1 取坐标 0，否则坐标相同
function reference(outShape4, selfShape4, otherShape4, selfData, otherData) {
  const out = new Array(shapeProduct(outShape4)).fill(NaN);
  let idx = 0;
  for (let i0 = 0; i0 < outShape4[0]; i0++)
    for (let i1 = 0; i1 < outShape4[1]; i1++)
      for (let i2 = 0; i2 < outShape4[2]; i2++)
        for (let i3 = 0; i3 < outShape4[3]; i3++) {
          const coord = [i0, i1, i2, i3];
          const sIdx = linearIdx(coord, selfShape4);
          const oIdx = linearIdx(coord, otherShape4);
          const a = toAbsInt32(selfData[sIdx]);
          const b = toAbsInt32(otherData[oIdx]);
          out[idx++] = a <= 2000 && b <= 2000 ? gcdBrute(a, b) : euclid(a, b);
        }
  return out;
}

function linearIdx(coord, shape4) {
  let p = 1;
  let lin = 0;
  for (let k = MAX_DIM - 1; k >= 0; k--) {
    const c = shape4[k] === 1 ? 0 : coord[k];
    lin += c * p;
    p *= shape4[k];
  }
  return lin;
}

/* ---------------- 测试驱动 ---------------- */

let seed = 20261122;
function rnd() {
  // LCG，保证可复现
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 4294967296;
}
function randInt(lo, hi) {
  return lo + Math.floor(rnd() * (hi - lo + 1));
}

// 生成 fp16 可精确表示的随机值（整数 0..2000 精确；.5 小数 < 2048 精确）
function randFp16Value() {
  const r = rnd();
  if (r < 0.05) return 0;
  if (r < 0.15) return randInt(1, 2000) * (rnd() < 0.5 ? 1 : -1); // 负数
  if (r < 0.3) return randInt(0, 2000) + 0.5;                     // 小数（测试截断）
  if (r < 0.35) return 65504;                                     // fp16 最大有限值
  if (r < 0.4) return randInt(2048, 65504) & ~1;                  // 偶数（>2047 时偶数可精确表示）
  return randInt(0, 2000);
}

// 原始（未补全）输入 shape 列表：4D / 2D / 1D 混合
const SHAPE_POOL = [
  [2, 4, 8, 16],
  [2, 1, 8, 16],
  [1, 4, 1, 16],
  [1, 1, 1, 1],
  [1, 1, 1, 16],
  [2, 4, 8, 1],
  [4, 16],
  [16],
  [1, 1, 2, 5],
  [1, 1, 1, 3],
  [3, 4],
];

// 右侧对齐补全到 4 维（前导补 1）
function pad4(shape) {
  const p = [1, 1, 1, 1];
  for (let i = 0; i < shape.length; i++) p[4 - shape.length + i] = shape[i];
  return p;
}

// numpy 风格广播（用于验证 InferShape 规则与 shape 组合合法性）
function broadcast(a, b) {
  const na = pad4(a);
  const nb = pad4(b);
  const out = [];
  for (let k = 0; k < MAX_DIM; k++) {
    if (na[k] === 1) out.push(nb[k]);
    else if (nb[k] === 1) out.push(na[k]);
    else if (na[k] === nb[k]) out.push(na[k]);
    else return null;
  }
  return out;
}

function arraysEqual(x, y) {
  if (x.length !== y.length) return false;
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
}

function main() {
  const ROUNDS = 300;
  let cases = 0;
  for (let round = 0; round < ROUNDS; round++) {
    const sa = SHAPE_POOL[randInt(0, SHAPE_POOL.length - 1)];
    const sb = SHAPE_POOL[randInt(0, SHAPE_POOL.length - 1)];
    const outShape = broadcast(sa, sb);
    if (outShape === null) continue; // 不可广播的组合（InferShape 也会拒绝）
    const selfShape4 = pad4(sa);
    const otherShape4 = pad4(sb);
    const selfData = Array.from({ length: shapeProduct(selfShape4) }, randFp16Value);
    const otherData = Array.from({ length: shapeProduct(otherShape4) }, randFp16Value);
    const got = runKernel(outShape, selfShape4, otherShape4, selfData, otherData);
    const exp = reference(outShape, selfShape4, otherShape4, selfData, otherData);
    if (!arraysEqual(got, exp)) {
      console.error(
        `FAIL: self${JSON.stringify(sa)} x other${JSON.stringify(sb)} -> out${JSON.stringify(outShape)}`
      );
      for (let i = 0; i < got.length; i++) {
        if (got[i] !== exp[i]) {
          console.error(`  first mismatch @${i}: got=${got[i]} exp=${exp[i]}`);
          break;
        }
      }
      process.exit(1);
    }
    cases++;
  }
  // 定向边界用例（与 test/test_gcd123.py 一致）
  const bs = [0, 0, -12, 65504, 3, -5];
  const bo = [7, 0, 20, 65504, -7, 15];
  const gout = runKernel([1, 1, 1, 6], [1, 1, 1, 6], [1, 1, 1, 6], bs, bo);
  const bexp = [7, 0, 4, 65504, 1, 5]; // gcd(0,7)=7, gcd(0,0)=0, gcd(12,20)=4, gcd(3,7)=1, gcd(5,15)=5
  if (!arraysEqual(gout, bexp)) {
    console.error(`FAIL 边界用例: got=${JSON.stringify(gout)} exp=${JSON.stringify(bexp)}`);
    process.exit(1);
  }
  // 欧几里得 vs 试除法 交叉验证（小值域）
  for (let t = 0; t < 5000; t++) {
    const a = randInt(0, 500);
    const b = randInt(0, 500);
    if (euclid(a, b) !== gcdBrute(a, b)) {
      console.error(`FAIL gcd 交叉验证: a=${a} b=${b}`);
      process.exit(1);
    }
  }
  console.log(`OK: ${cases} 组随机 Shape/值全量比对通过 + 边界用例 + 5000 组 gcd 交叉验证通过`);
}

main();
