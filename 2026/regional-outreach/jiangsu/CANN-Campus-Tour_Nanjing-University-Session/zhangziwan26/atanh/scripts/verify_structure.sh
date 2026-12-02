# scripts/verify_structure.sh
#
# 辅助脚本：校验 atanh 工程目录结构是否符合交付要求。
#
# 要求：
#   - 工程根目录只包含 6 项：op_host/ op_kernel/ scripts/ build.sh CMakeLists.txt README.md
#   - 交付目录及子目录不包含 .git/ 等 Git 元数据、缓存、编译产物、日志、压缩包等无关文件
#
# 用法：
#   bash scripts/verify_structure.sh [工程根目录]
#   # 不传参时默认为本脚本所在目录的上一级（即工程根目录）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${1:-$(dirname "${SCRIPT_DIR}")}"

echo "[verify] 工程根目录: ${ROOT_DIR}"
cd "${ROOT_DIR}"

fail=0

# 1. 根目录条目校验
expected=(
    "op_host"
    "op_kernel"
    "scripts"
    "build.sh"
    "CMakeLists.txt"
    "README.md"
)

echo "[verify] --- 根目录条目 ---"
actual=()
while IFS= read -r entry; do
    actual+=("${entry}")
done < <(ls -1A | grep -vE '^\.(atomcode|DS_Store)$' || true)

for e in "${expected[@]}"; do
    if [[ " ${actual[*]} " == *" ${e} "* ]]; then
        echo "  [OK]   ${e}"
    else
        echo "  [MISS] ${e} 缺失"
        fail=1
    fi
done

for a in "${actual[@]}"; do
    is_expected=0
    for e in "${expected[@]}"; do
        if [[ "${a}" == "${e}" ]]; then
            is_expected=1
            break
        fi
    done
    if [[ "${is_expected}" -eq 0 ]]; then
        echo "  [EXTRA] 多余条目: ${a}"
        fail=1
    fi
done

# 2. 无关 / 元数据文件校验
echo "[verify] --- 无关文件检查 ---"
pattern='\.(git|gitignore|gitattributes|gitmodules|gitkeep)$|(^|/)\.git/|__pycache__|\.pyc$|\.log$|\.o$|\.so$|build/|\.zip$|\.tar\.gz$'
while IFS= read -r bad; do
    echo "  [BAD]  ${bad}"
    fail=1
done < <(find . -mindepth 1 \( -path './build' -prune \) -o -regextype posix-extended -regex ".*/\.[^.]*git.*" -print 2>/dev/null | while read -r p; do
    base="$(basename "${p}")"
    if [[ "${base}" =~ ^\.git$ || "${base}" == .gitignore || "${base}" == .gitattributes || "${base}" == .gitmodules || "${base}" == .gitkeep ]]; then
        echo "${p}"
    fi
done)

# 3. Git 仓库检查（交付目录不应包含 .git）
if [[ -d ".git" ]]; then
    echo "  [BAD]  检测到 .git/ 目录，交付目录不应包含 Git 仓库"
    fail=1
fi

echo "[verify] 结果: $([ "${fail}" -eq 0 ] && echo '结构符合交付要求' || echo '结构不符合交付要求')"
exit "${fail}"
