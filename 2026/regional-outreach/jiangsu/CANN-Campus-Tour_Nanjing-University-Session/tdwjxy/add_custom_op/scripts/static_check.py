"""CPU-only checks. Does not compile or run the NPU operator."""
from pathlib import Path
import json
from struct import pack

root = Path(__file__).resolve().parents[1]
assert {p.name for p in root.iterdir()} == {
    'op_host', 'op_kernel', 'scripts', 'CMakeLists.txt', 'build.sh', 'README.md'}
spec, = json.loads((root/'scripts/add_custom_op.json').read_text())
assert spec['op'] == 'AddCustom'
assert [d['name'] for d in spec['input_desc'] + spec['output_desc']] == ['x','y','z']
for x, y, bits in [(1,2,0x4200),(-1,0.5,0xb800),(0,1,0x3c00),(2,2,0x4400)]:
    assert pack('<e',x+y) == pack('<H',bits)
cases = 0
for n in [1, 15, 16, 17, 2047, 2048, 2049, 4095, 4096, 4097, 129*2049, 2**32-1]:
    tiles = (n+2047)//2048
    for available in [1, 2, 7, 32, 64, 128]:
        cores = min(tiles, available, 64)
        base, extra = divmod(tiles, cores)
        cursor = 0
        for i in range(cores):
            first = i*base + min(i, extra)
            end = first + base + int(i < extra)
            assert first*2048 == cursor
            stop = n if end == tiles else end*2048
            assert cursor < stop <= n
            assert stop == n or stop % 2048 == 0
            cursor = stop
        assert cursor == n
        cases += 1
print(f'CPU checks passed: {cases} partition cases and 4 FP16 references')
