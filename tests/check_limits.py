"""Every kernel fits WebGPU's default limits, read from the WGSL alone (no GPU, no packages).

A phone or an older Mac may offer nothing above the defaults, and a big desktop GPU hides it: a
kernel over them builds there and fails on the smaller device. Checked per entry point, through
every function it calls:

  storage buffers        at most 8    (maxStorageBuffersPerShaderStage)
  invocations            at most 256  (maxComputeInvocationsPerWorkgroup, and 256 per dimension)
  workgroup memory       at most 16 KB (maxComputeWorkgroupStorageSize; the FFT kernels size
                                       themselves to the device's own limit, src/fft.zig)

    python tests/check_limits.py
"""
import re
import sys
from pathlib import Path

MAX_STORAGE_BUFFERS, MAX_INVOCATIONS, MAX_WORKGROUP_BYTES = 8, 256, 16384
ROOT = Path(__file__).resolve().parent.parent
SH = ROOT / "shaders"


def read(*names):
    return "\n".join((SH / n).read_text(encoding="utf-8") for n in names)


MODULES = {
    "climb": read("climb.wgsl"), "smi": read("smi.wgsl", "copula.wgsl"), "sweep": read("sweep.wgsl", "copula.wgsl"),
    "ncc": read("ncc.wgsl"), "ffd": read("ffd.wgsl"), "gls_mift": read("gls_mift.wgsl"), "pos_gift": read("pos_gift.wgsl"), "overlay": read("overlay.wgsl"),
}
SIZES = {"f32": 4, "u32": 4, "i32": 4, "f16": 2, "bool": 4, "vec2": 8, "vec3": 16, "vec4": 16, "mat3x3": 48, "mat4x4": 64}
# The engine rewrites these constants from its settings (src/gls.zig, src/posgift.zig): the largest
# value each can take, so the check covers every structure a user can choose.
# (N_SIGMA goes to 5, but to 4 on a default-limits device: src/gls.zig maxSigma.)
LARGEST = {"N_SIGMA": 4, "N_ANGLE": 8, "N_R": 4, "N_TAN": 16, "DES_DIM": 16 * 4 * 8, "NQ_KC": 9, "NN_KC": 4}


def strip_comments(code):
    return re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", code), flags=re.S)


def value(expr, consts):
    """A constant WGSL u32 expression (literals, known constants, + - * /), or None."""
    e = re.sub(r"\b(\d+)u\b", r"\1", expr)
    e = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: str(consts.get(m[0], "?")), e)
    return eval(e.replace("/", "//")) if re.fullmatch(r"[\d\s+*()/-]+", e) else None


def type_bytes(t, consts):
    t = t.strip()
    m = re.fullmatch(r"array<(.+),\s*([^,<>]+)>", t)
    if m:
        n = value(m[2], consts)
        inner = type_bytes(m[1], consts)
        return None if n is None or inner is None else n * inner
    m = re.fullmatch(r"atomic<(.+)>", t)
    if m:
        return type_bytes(m[1], consts)
    for name, size in SIZES.items():
        if t == name or re.fullmatch(name + r"(?:[fiuh]|<\w+>)", t):
            return size
    return None


def check(name, code):
    code = strip_comments(code)
    consts = {k: int(v) for k, v in re.findall(r"const\s+(\w+)(?:\s*:\s*u32)?\s*=\s*(\d+)u?\s*;", code)}
    for k, v in LARGEST.items():
        consts[k] = max(v, consts.get(k, 0))
    storage = re.findall(r"@binding\(\d+\)\s*var<storage[^>]*>\s*(\w+)", code)
    shared = dict(re.findall(r"var<workgroup>\s*(\w+)\s*:\s*([^;]+);", code))
    fns = {}
    for m in re.finditer(r"((?:@\w+(?:\([^)]*\))?\s*)*)fn\s+(\w+)\s*\(", code):
        i = code.index("{", m.end())
        j, depth = i + 1, 1
        while depth:
            depth += {"{": 1, "}": -1}.get(code[j], 0)
            j += 1
        fns[m[2]] = (m[1], code[i:j])

    def reach(f, seen):
        if f not in seen:
            seen.add(f)
            for g in set(re.findall(r"\b(\w+)\s*\(", fns[f][1])) & fns.keys():
                reach(g, seen)
        return seen

    bad, most = [], [0, 0, 0]
    entries = [f for f, (attr, _) in fns.items() if "@compute" in attr]
    for f in entries:
        words = {w for g in reach(f, set()) for w in re.findall(r"\b\w+\b", fns[g][1])}
        used = [v for v in storage if v in words]
        dims = [value(d, consts) for d in re.search(r"workgroup_size\(([^)]*)\)", fns[f][0])[1].split(",") if d.strip()]
        inv = 1
        for d in dims:
            inv *= d
        sizes = {v: type_bytes(t, consts) for v, t in shared.items() if v in words}
        unknown = [v for v, s in sizes.items() if s is None]
        mem = sum(s or 0 for s in sizes.values())
        most = [max(a, b) for a, b in zip(most, (len(used), inv, mem))]
        if len(used) > MAX_STORAGE_BUFFERS:
            bad.append(f"{name}/{f}: {len(used)} storage buffers ({', '.join(used)})")
        if inv > MAX_INVOCATIONS or max(dims) > 256:
            bad.append(f"{name}/{f}: {inv} invocations")
        if mem > MAX_WORKGROUP_BYTES:
            bad.append(f"{name}/{f}: {mem} bytes of workgroup memory")
        if unknown:
            bad.append(f"{name}/{f}: workgroup array of unknown length ({', '.join(f'{v}: {shared[v]}' for v in unknown)}); add it to LARGEST")
    print(f"{name}: {len(entries)} kernels; most storage buffers {most[0]}, invocations {most[1]}, workgroup memory {most[2]} B")
    return bad


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    bad = [b for name, code in MODULES.items() for b in check(name, code)]
    print("\n".join(f"FAIL {b}" for b in bad) or "limits OK")
    sys.exit(1 if bad else 0)
