import glob

files = glob.glob(r'C:/Users/l/Downloads/daima1/inplace_rsqrt/**/*.cpp', recursive=True)
files += glob.glob(r'C:/Users/l/Downloads/daima1/inplace_rsqrt/**/*.h', recursive=True)

print('files checked:', len(files))
ok = True
for f in files:
    t = open(f, encoding='utf-8').read()
    # 去掉 // 注释后再统计括号（粗粒度快检）
    t2 = '\n'.join(line.split('//')[0] for line in t.splitlines())
    pairs = {'{': '}', '(': ')', '[': ']'}
    for o, c in pairs.items():
        n_o, n_c = t2.count(o), t2.count(c)
        if n_o != n_c:
            print(f'MISMATCH {o}{c} in {f}: {n_o} vs {n_c}')
            ok = False
    if 'PLACEHOLDER' in t:
        print(f'LEFTOVER placeholder in {f}')
        ok = False
print('SYNTAX-SANITY', 'OK' if ok else 'FAIL')
