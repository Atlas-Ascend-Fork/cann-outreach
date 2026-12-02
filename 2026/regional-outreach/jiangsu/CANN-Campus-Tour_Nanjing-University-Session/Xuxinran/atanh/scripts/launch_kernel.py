#!/usr/bin/env python3
"""加载编译好的 AscendC 核函数并在昇腾设备上运行（KernelLaunch 方式）。

流程:
  1. 读取输入二进制文件（float16）
  2. 使用 acl 向设备拷入数据
  3. 加载 .o 核函数并拉起 atanh(x, y, tiling)
  4. 将输出拷回并保存为二进制文件

依赖: 已安装 CANN Toolkit 与 NNAE，环境变量已 source set_env.sh。

用法:
    python3 launch_kernel.py --kernel ./dist/atanh_ascend910b3.o \
                             --input ./data/x.bin --output ./data/y.bin \
                             --shape 4 8 8 8
"""
import argparse
import struct
import numpy as np
import acl

ASCEND_DEVICE_ID = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_MEM_MALLOC_NORMAL_ONLY = 0


def build_tiling(shape):
    """与 op_host/atanh.cpp 的 tiling 逻辑保持一致（Host 侧下发内容）。"""
    total_length = int(np.prod(shape))
    block_dim = 8
    block_length = (total_length + block_dim - 1) // block_dim
    align = 16
    tile_num_per_core = 8
    tile_length = ((block_length + tile_num_per_core - 1) // tile_num_per_core + align - 1) // align * align
    last_tile_length = block_length % tile_length or tile_length
    tile_num = (block_length + tile_length - 1) // tile_length
    # 6 个 uint32 字段
    return struct.pack("6I", total_length, block_dim, block_length,
                       tile_num, tile_length, last_tile_length), block_dim


def main():
    parser = argparse.ArgumentParser(description="Launch atanh kernel on device")
    parser.add_argument("--kernel", type=str, required=True, help="kernel .o file path")
    parser.add_argument("--input", type=str, required=True, help="input x.bin path")
    parser.add_argument("--output", type=str, required=True, help="output y.bin path")
    parser.add_argument("--shape", type=int, nargs=4, default=[4, 8, 8, 8],
                        help="4-dim shape [N4, N3, N2, N1]")
    args = parser.parse_args()

    ret = acl.init()
    assert ret == 0, f"acl.init failed, ret={ret}"
    ret = acl.set_device(ASCEND_DEVICE_ID)
    assert ret == 0, f"acl.set_device failed, ret={ret}"
    context, ret = acl.rt.create_context(ASCEND_DEVICE_ID)
    assert ret == 0, "acl.rt.create_context failed"
    stream, ret = acl.rt.create_stream()
    assert ret == 0, "acl.rt.create_stream failed"

    count = int(np.prod(args.shape))
    x_host = np.fromfile(args.input, dtype=np.float16, count=count)
    assert x_host.size == count, f"input element count mismatch: {x_host.size} != {count}"
    x_bytes = x_host.tobytes()
    y_host = np.empty(count, dtype=np.float16)

    tiling_host, block_dim = build_tiling(args.shape)

    # 申请设备内存
    x_dev, ret = acl.rt.malloc(len(x_bytes), ACL_MEM_MALLOC_NORMAL_ONLY)
    y_dev, ret = acl.rt.malloc(len(y_bytes := y_host.tobytes()), ACL_MEM_MALLOC_NORMAL_ONLY)
    tiling_dev, ret = acl.rt.malloc(len(tiling_host), ACL_MEM_MALLOC_NORMAL_ONLY)
    assert ret == 0, "acl.rt.malloc failed"

    acl.rt.memcpy(x_dev, len(x_bytes), x_bytes, len(x_bytes), ACL_MEMCPY_HOST_TO_DEVICE)
    acl.rt.memcpy(tiling_dev, len(tiling_host), tiling_host, len(tiling_host), ACL_MEMCPY_HOST_TO_DEVICE)

    # 加载核函数
    kernel_handle, ret = acl.rt.load_binary(args.kernel)
    assert ret == 0, f"load kernel failed: {args.kernel}"

    for _ in range(block_dim):
        ret = acl.rt.launch_kernel(
            kernel_handle, block_dim, None,
            [x_dev, y_dev, tiling_dev], None, stream)
        assert ret == 0, f"launch kernel failed, ret={ret}"

    acl.rt.synchronize_stream(stream)

    acl.rt.memcpy(y_host, y_host.nbytes, y_dev, y_host.nbytes, ACL_MEMCPY_DEVICE_TO_HOST)
    y_host.tofile(args.output)
    print(f"output saved to {args.output}")

    acl.rt.unload_binary(kernel_handle)
    acl.rt.free(x_dev)
    acl.rt.free(y_dev)
    acl.rt.free(tiling_dev)
    acl.rt.destroy_stream(stream)
    acl.rt.destroy_context(context)
    acl.rt.reset_device(ASCEND_DEVICE_ID)
    acl.finalize()


if __name__ == "__main__":
    main()
