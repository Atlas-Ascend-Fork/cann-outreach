#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Challenge18 Gelu 判题机提交（wisdom_qq，走 webbridge 浏览器登录态）。

流程：
  check   : 拉 contests/problems/template，映射可编辑文件，dry-run 不提交
  submit  : POST /api/submissions/submit，轮询结果，落盘 JSON
  result  : 查询指定 submissionId

所有 HTTP 经 webbridge (127.0.0.1:10086) 在 cannjudge.cn 页面内 fetch（credentials:include）。
"""
import json, sys, time, urllib.request, os

WB = "http://127.0.0.1:10086/command"
SESSION = "hidev-skill"
CONTEST = "6b1f5ad285ad43bbe008cda4"
USER_ID = "6ad854ea193e507d8e4dab55"   # wisdom_qq cannjudge UID
LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code", "exercises")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge_result.json")

# 本地实现文件（basename → 相对路径）
LOCAL_FILES = {
    "gelu_def.cpp":        "op_host/gelu_def.cpp",
    "gelu_infershape.cpp": "op_host/gelu_infershape.cpp",
    "gelu_tiling.cpp":     "op_host/gelu_tiling.cpp",
    "gelu.cpp":            "op_kernel/gelu.cpp",
    "gelu.h":              "op_kernel/gelu.h",
    "gelu_tiling_data.h":  "op_kernel/gelu_tiling_data.h",
    "gelu_tiling_key.h":   "op_kernel/gelu_tiling_key.h",
}


def wb(code, timeout=30):
    body = {"action": "evaluate", "args": {"code": code}, "session": SESSION}
    req = urllib.request.Request(WB, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    if not d.get("ok"):
        raise RuntimeError("webbridge error: " + str(d.get("error"))[:300])
    return (d.get("data") or {}).get("value")


def fetch_json(path, payload=None, timeout=60):
    """在 cannjudge.cn 页面内 fetch；payload=None 时 GET。"""
    slot = "__cj_r%d" % int(time.time() * 1000 % 100000)
    if payload is None:
        expr = ("fetch('%s',{credentials:'include'}).then(r=>r.text()).then(t=>{window.%s=t});'ok'"
                % (path, slot))
    else:
        # 大 payload 分块注入 window 变量，body 引用变量（单表达式>16KB 会挂起）
        ptext = json.dumps(payload, ensure_ascii=True)
        wb("window.__pb=null", 15)
        CH = 1800
        for i in range(0, len(ptext), CH):
            chunk = ptext[i:i + CH]
            lit = "'" + chunk.replace("\\", "\\\\").replace("'", "\\'") + "'"
            wb("window.__pb=(window.__pb===null?'':window.__pb)+" + lit, 20)
        assert wb("window.__pb.length", 20) == len(ptext), "payload inject mismatch"
        expr = ("fetch('%s',{method:'POST',credentials:'include',"
                "headers:{'Content-Type':'application/json'},body:window.__pb})"
                ".then(r=>r.text()).then(t=>{window.%s=t});'ok'" % (path, slot))
    wb(expr, timeout)
    raw = None
    for _ in range(10):
        time.sleep(1.5)
        try:
            raw = wb("window.%s" % slot, timeout)
        except Exception:
            raw = None
        if raw:
            break
    try:
        wb("window.%s=null" % slot, 10)
    except Exception:
        pass
    if not raw:
        raise RuntimeError("empty response for " + path)
    return json.loads(raw)


def pick(d, *keys):
    # /api/submissions/{id} 直接返回顶层对象，无 data 包装
    if isinstance(d, dict) and not any(k in d for k in keys) and "_id" in d:
        return d
    for k in keys:
        if isinstance(d, dict) and k in d:
            return d[k]
    return d


def get_problem_id():
    data = fetch_json("/api/problems/contest/" + CONTEST)
    arr = pick(data, "data")
    if isinstance(arr, dict):
        arr = arr.get("list", arr.get("problems", []))
    if not isinstance(arr, list) or not arr:
        raise RuntimeError("contest problems unavailable: " + str(data)[:300])
    p = arr[0]
    pid = p.get("_id") or p.get("problemId")
    print("problem:", pid, "|", p.get("name") or p.get("title"))
    return pid


def load_template(pid):
    data = fetch_json("/api/problems/%s/template?userId=%s" % (pid, USER_ID))
    files = pick(data, "data")
    if isinstance(files, dict):
        files = files.get("files", files.get("list", []))
    if not isinstance(files, list):
        raise RuntimeError("template unavailable: " + str(data)[:300])
    return files


def map_files(files):
    """按 basename 把本地实现映射到平台可编辑文件。返回 [(path, content)]。"""
    out = []
    unmatched_tpl = []
    for f in files:
        if f.get("editable") is False:
            continue
        path = f.get("path") or f.get("name")
        base = path.rsplit("/", 1)[-1]
        if base in LOCAL_FILES:
            content = open(os.path.join(LOCAL, LOCAL_FILES[base]), encoding="utf-8").read()
            out.append({"path": path, "content": content})
        else:
            unmatched_tpl.append(path)
    if unmatched_tpl:
        print("WARN: 平台可编辑文件未匹配到本地实现:", unmatched_tpl)
    if len(out) < len(LOCAL_FILES):
        have = {o["path"].rsplit("/", 1)[-1] for o in out}
        missing = [b for b in LOCAL_FILES if b not in have]
        raise RuntimeError("本地实现有文件未在平台模板中匹配: " + str(missing))
    return out


def submit():
    pid = get_problem_id()
    files = map_files(load_template(pid))
    print("editable files:", [f["path"] for f in files])
    payload = {"problemId": pid, "userId": USER_ID, "files": files}
    data = fetch_json("/api/submissions/submit", payload)
    sid = (pick(data, "data") or {}).get("submissionId") if isinstance(pick(data, "data"), dict) else None
    if not sid:
        sid = data.get("submissionId") or data.get("data")
    print("submissionId:", sid, "| raw:", str(data)[:200])
    result = poll_result(sid)
    json.dump({"submissionId": sid, "result": result}, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2)[:2000])


def poll_result(sid, minutes=12):
    deadline = time.time() + minutes * 60
    last = None
    while time.time() < deadline:
        time.sleep(15)
        try:
            data = fetch_json("/api/submissions/%s?userId=%s" % (sid, USER_ID))
            s = pick(data, "data")
            last = s if isinstance(s, dict) else data
            st = str(last.get("status", "")).upper()
            print("  poll:", st or str(last)[:120])
            if st in ("PASS", "ACCEPTED", "FINISHED", "WA", "WRONG_ANSWER",
                      "FAILED", "COMPILE_ERROR", "ERROR", "RE", "TLE", "FINISHED_FAILED"):
                return last
            if "pass" in str(last).lower()[:80]:
                return last
        except Exception as e:
            print("  poll error:", str(e)[:120])
    return last or {"status": "TIMEOUT"}


def result_of(sid):
    data = fetch_json("/api/submissions/%s?userId=%s" % (sid, USER_ID))
    print(json.dumps(pick(data, "data"), ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        pid = get_problem_id()
        files = load_template(pid)
        editable = [f.get("path") for f in files if f.get("editable") is not False]
        print("editable:", editable)
        mapped = map_files(files)
        print("mapped:", [(f["path"], len(f["content"])) for f in mapped])
    elif cmd == "submit":
        submit()
    elif cmd == "result":
        result_of(sys.argv[2])
    else:
        print(__doc__)
