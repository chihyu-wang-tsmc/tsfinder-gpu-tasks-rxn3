"""核對 refine_rxn3.py 算完的結果。只讀 out/，不做 DFT，不用顯示卡，也不影響正在跑的工作，幾秒鐘就好。

用跑 refine_rxn3.py 的同一個 Python 執行，KIT 是這個檔案所在的資料夾：

    python KIT/check_results.py                   逐項核對，再把 s0、s4、reactant 的數字排在一起，一個畫面放得下
    python KIT/check_results.py --out 路徑/out     out/ 不在這個檔案旁邊的時候

除了 numpy，不需要別的套件，也沒有用到 refine_rxn3.py 的程式：能量和受力從存檔重新讀，虛頻用存下來的曲率重新數，
兩側用停下來那個結構的鍵長重新判斷。兩邊算出來一樣，才會印「相符」。畫面上不會出現電腦名稱、帳號或路徑。
"""
import argparse
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ITEMS = ("s0", "s4", "reactant")
LEVEL = dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)
PACKAGES = {"pyscf": "2.13.1", "gpu4pyscf-cuda12x": "1.7.4", "cupy-cuda12x": "14.1.1"}     # uv.lock of tsfinder
E_PROJECT = -4233.377576046228                  # Ha, the project's reactant complex (tsfinder, data/endpoints)
SAME_EV = 0.002                                 # further from our numbers for the old structures, something differs
SETTLED, TO_GAIN, SOFT = 0.0005, 0.0005, 0.001  # Ha/A; eV that relaxing further could still gain; Ha/A^2
APART = 0.3                                     # A; two structures closer than this may be the same transition state
RADIUS = {"H": 0.31, "C": 0.76, "O": 0.66, "Si": 1.11, "Cl": 1.02}      # covalent, A
MASS = {"H": 1.008, "C": 12.011, "O": 15.999, "Si": 28.085, "Cl": 35.45}
EV, CM = 27.211386245988, 521.47                # Ha -> eV; sqrt(eV / A^2 / amu) -> cm^-1
WORD = {"pass": "通過", "fail": "不通過", None: "沒有結論"}
BOTH = ["反應物側", "產物側"]


# --- reading what is on the disk ----------------------------------------------------------------

def read_xyz(name):
    lines = (HERE / "start" / f"{name}.xyz").read_text(encoding="utf-8").split("\n")
    rows = [line.split() for line in lines[2:2 + int(lines[0])]]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows]).ravel()


class Item:
    def __init__(self, name, out):
        self.name, self.folder = name, out / name
        self.symbols, self.relaxed = read_xyz(f"{name}_relaxed")
        f = self.folder / "result.json"
        r = self.result = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        self.done, self.verdict = bool(r.get("finished")), r.get("verdict")
        self.ts, self.sides = r.get("refined"), r.get("sides", {})
        self.state = WORD[self.verdict] if self.done else "中途出錯" if "error" in r else "算到一半" if r else "還沒開始"

    def stored(self, kind, x):
        """What refine_rxn3.py kept for exactly this structure, or None. The name is a hash of level, atoms and x."""
        salt = (json.dumps(LEVEL, sort_keys=True) + " ".join(self.symbols)).encode()
        same = (np.round(np.asarray(x, float), 9) + 0.0).tobytes()
        f = self.folder / "store" / f"{kind}_{hashlib.sha1(salt + same).hexdigest()[:20]}.npz"
        return np.load(f) if f.exists() else None


# --- the same quantities, worked out again ------------------------------------------------------

def modes(symbols, x, H):
    """(curvatures in Ha/A^2, their directions, frequencies in cm^-1), lowest first, without the motion of the molecule
    as a whole: taken out of the plain Hessian for the curvatures and of the mass-weighted one for the frequencies."""
    m, p, H = np.array([MASS[s] for s in symbols]), np.asarray(x, float).reshape(-1, 3), (H + H.T) / 2

    def inner(weight, centre):                  # an orthonormal basis of everything but shifts and turns
        shifts = [np.tile(e, (len(p), 1)) for e in np.eye(3)]
        turns = [np.cross(e, p - centre) for e in np.eye(3)]
        whole = np.array([(weight[:, None] * v).ravel() for v in shifts + turns]).T
        return np.linalg.svd(whole, full_matrices=True)[0][:, 6:]

    Q = inner(np.ones(len(p)), p.mean(0))
    curvature, V = np.linalg.eigh(Q.T @ H @ Q)
    P, w = inner(np.sqrt(m), m @ p / m.sum()), np.repeat(m, 3) ** -0.5
    lam = np.linalg.eigvalsh(P.T @ (H * EV * np.outer(w, w)) @ P)
    return curvature, Q @ V, np.sign(lam) * CM * np.sqrt(np.abs(lam))


def side(bonds):
    """'反應物側', '產物側' or '都不是', from the four bonds alone: the first two break, the last two form."""
    stretch = [d / sum(RADIUS[atom.rstrip("0123456789")] for atom in name.split("-")) for name, d in bonds.items()]
    old, new = stretch[:2], stretch[2:]
    if max(old) < 1.25 and max(new) > 1.30:
        return "反應物側"
    if max(new) < 1.25 and max(old) > 1.30:
        return "產物側"
    return "都不是"


def apart(a, b):
    """RMSD in A between two structures of the same molecule after the best fit, every atom to itself."""
    a, b = (np.asarray(q, float).reshape(-1, 3) for q in (a, b))
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(((a @ turn - b) ** 2).sum(1).mean()))


def again(c):
    """What result.json says about a finished item, recomputed from the store. None if the files are not there."""
    top, curved = c.stored("gradient", c.ts["x"]), c.stored("hessian", c.ts["x"])
    ends = {name: c.stored("gradient", s["x"]) for name, s in c.sides.items()}
    if top is None or curved is None or None in ends.values():
        return None
    E, g = float(top["e"]), top["g"]
    lam, U, cm = modes(c.symbols, c.ts["x"], curved["H"])
    a = dict(E=E, fmax=float(np.linalg.norm(g.reshape(-1, 3), axis=1).max()), n=int((cm < 0).sum()), cm=cm,
             left=float(((U.T @ g) ** 2 / np.maximum(np.abs(lam), SOFT)).sum()) / 2 * EV)
    if c.name == "reactant":
        a["pass"] = a["n"] == 0 and side(c.ts["bonds"]) == "反應物側"
    else:
        a["pass"] = (a["n"] == 1 and sorted(side(s["bonds"]) for s in c.sides.values()) == BOTH
                     and all(float(end["e"]) < E for end in ends.values()))
    return a


# --- printing -----------------------------------------------------------------------------------

def row(*cells):
    """(text, width) pairs, a Chinese character being two wide; a negative width aligns to the right."""
    out = []
    for text, width in cells:
        gap = " " * (abs(width) - sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text))
        out.append(text + gap if width > 0 else gap + text)
    print("  ".join(out).rstrip())


def item(title, checked, good, bad="不符"):
    """One line of the list. `checked` maps an item to True, False or None (nothing stored to compare with).

    `good` is what the line says if all agree; the names of those that do not are put in front of a `good` that ends
    in a bracket, because that one holds the numbers."""
    wrong = [n for n, ok in checked.items() if ok is False]
    lost = [n for n, ok in checked.items() if ok is None]
    named = "、".join(wrong[:6]) + (f" 等 {len(wrong)} 個" if len(wrong) > 6 else "")
    word, text = (bad, f"{named}：{good}" if good.endswith("）") else named) if wrong else ("相符", good)
    if len(lost) == len(checked):
        word, text = "還不能查", "找不到存檔（out/<項目>/store）" if checked else "要查的還沒算完"
    elif lost:
        word, text = word if wrong else "沒查完", text + f"（{'、'.join(lost)} 找不到存檔）"
    row((title, 12), (word, 8), (text, 1))
    return not wrong and not lost


def checks(done, r):
    """The list, one line each. True if everything that should agree does."""
    def each(test, among):
        return {c.name: bool(test(c, r[c.name])) if r[c.name] else None for c in among}

    known = json.loads((HERE / "known.json").read_text(encoding="utf-8"))
    off = {c.name: (c.result["start"]["E_Ha"] - known[c.name]["E_Ha"]) * EV for c in done}
    begun = {c.name: all(c.stored("gradient", x) is not None for x in
                         [c.relaxed] + ([] if c.name == "reactant" else [read_xyz(c.name)[1]])) for c in done}
    settled, refined = [c for c in done if c.verdict], {c.name: c.ts["x"] for c in done}
    fine = [
        item("DFT 設定", {c.name: c.result["dft"] == LEVEL for c in done}, "都是 wB97X + D3(BJ) / 6-311+G(d,p)"),
        item("起點結構", begun, "都從任務包附的結構開始算"),
        item("舊的結構", {name: abs(eV) <= SAME_EV for name, eV in off.items()},
             "和我們算的只差 " + "、".join(f"{eV:+.5f}" for eV in off.values()) + " eV"),
        item("能量和受力", each(lambda c, a: max(abs(a["E"] - c.ts["E_Ha"]), abs(a["fmax"] - c.ts["fmax"])) < 1e-7, done),
             "用存檔重算，和紀錄一樣"),
        item("虛頻個數", each(lambda c, a: a["n"] == c.ts["n_negative"]
                          and np.abs(a["cm"][:6] - c.ts["lowest_cm"][:6]).max() < 0.5, done),
             "用存下來的曲率重新數，和紀錄一樣"),
        item("放鬆到底", each(lambda c, a: a["fmax"] < SETTLED and a["left"] < TO_GAIN, settled),
             f"受力小於 {SETTLED} Ha/Å，估計再放鬆也低不到 {TO_GAIN} eV"),
        item("通過或不通過", each(lambda c, a: a["pass"] == (c.verdict == "pass"), settled),
             "用虛頻和鍵長重新判斷，和紀錄一樣")]
    if {"s0", "s4"} <= set(refined):
        gap = apart(refined["s0"], refined["s4"])
        fine.append(item("s0 不是 s4", {f"只差 {gap:.2f} Å，可能是同一個過渡態": gap > APART}, f"兩個結構差 {gap:.2f} Å"))
    locked = tuple(PACKAGES.values())
    used = {c.name: tuple(c.result["versions"].get(p, "沒有") for p in PACKAGES) for c in done}
    item("套件版本", {name: v == locked for name, v in used.items()},
         "pyscf {}、gpu4pyscf {}、cupy {}".format(*locked), bad="不同")
    for v in sorted(set(used.values()) - {locked}):
        print("              用的是 pyscf {}、gpu4pyscf {}、cupy {}。不一定有問題，請一起告訴我們".format(*v))
    return all(fine)


def table(some):
    """One column per item."""
    def line(title, cell, form="{}"):
        cells = []
        for c in some:
            try:
                value = cell(c)
            except (KeyError, IndexError, TypeError):
                value = None
            cells.append(("" if value is None else form.format(value), -20))
        if any(text for text, _ in cells):
            row((title, 24), *cells)

    def four(values):
        return " ".join(f"{v:.0f}" for v in values[:4])

    line("", lambda c: c.name)
    line("判定", lambda c: c.state)
    line("能量，Ha", lambda c: c.ts["E_Ha"], "{:.6f}")
    line("比舊的低，eV", lambda c: c.ts["below_start_eV"], "{:.4f}")
    line("受力，Ha/Å", lambda c: c.ts["fmax"], "{:.5f}")
    line("虛頻個數", lambda c: c.ts["n_negative"])
    line("最低 4 個頻率", lambda c: four(c.ts["lowest_cm"]))
    line("更密的格點", lambda c: four(c.result["denser_grid"]["lowest_cm"]))
    line("和起點差多少，Å", lambda c: apart(c.relaxed, c.ts["x"]), "{:.2f}")
    for k in range(4):
        name = next((list(c.ts["bonds"])[k] for c in some if c.ts), "")
        line(name, lambda c: list(c.ts["bonds"].values())[k], "{:.3f}")
    for name in ("fwd", "rev"):
        line(f"{name} 停在", lambda c: side(c.sides[name]["bonds"]))
        line("  比過渡態低，eV", lambda c: c.sides[name]["below_TS_eV"], "{:.3f}")
        line("  能量，Ha", lambda c: c.sides[name]["E_Ha"], "{:.6f}")
        line("  最低 4 個頻率", lambda c: four(c.sides[name]["lowest_cm"]))


def remarks(some, done, r):
    for c in some:
        if c.state != "通過" and (why := c.result.get("error") or c.result.get("why")):
            print(f"{c.name} {c.state}：{why}"[:150])
        for step in c.result.get("error_trail", [])[-3:]:
            print(f"    {step}")
        if "error" in (c.result.get("denser_grid") or {}):
            print(f"{c.name} 更密的格點沒算成，不影響結論：{c.result['denser_grid']['error']}"[:150])
    top = {c.name: c.ts["E_Ha"] for c in done if c.verdict == "pass"}
    ends = [s["E_Ha"] for c in done for s in c.sides.values() if side(s["bonds"]) == "反應物側"]
    starts = {"專案附的反應物": E_PROJECT}
    if "reactant" in top:
        starts["放鬆到底的反應物"] = top["reactant"]
    if ends:
        starts["兩側走到的最低反應物"] = min(ends)
    for title, E in starts.items():
        barriers = [f"{name} {(top[name] - E) * EV:.3f} eV" for name in ("s0", "s4") if name in top]
        if barriers:
            print(f"能障，從{title}（{E:.6f} Ha）算起：{'、'.join(barriers)}")
    if {"s0", "s4"} <= set(top):
        gap = (top["s4"] - top["s0"]) * EV
        print(f"{'s0' if gap > 0 else 's4'} 比較低，低 {abs(gap):.3f} eV")
    costs = [c.result.get("cost_this_start", {}) for c in some]
    n, s, m, t = (sum(cost.get(what, 0) for cost in costs)
                  for what in ("gradients", "gradient_s", "hessians", "hessian_s"))
    if n and m:
        print(f"平均一次受力 {s / n:.0f} 秒，一次曲率 {t / m:.0f} 秒，顯示卡記憶體最多用了 "
              f"{max(cost.get('hessian_GB', 0) for cost in costs):.0f} GB")


def main() -> int:
    ap = argparse.ArgumentParser(description="核對 refine_rxn3.py 的結果，說明在檔案開頭")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果在哪裡，預設是這個檔案旁邊的 out/")
    a = ap.parse_args()
    if not (HERE / "start").is_dir():
        ap.error("旁邊沒有 start 資料夾。請把這個檔案留在任務包裡執行，結果在別的地方就用 --out 指過去")
    some = [Item(name, a.out) for name in ITEMS]
    if not any(c.result for c in some):
        ap.error("找不到結果。請用 --out 指到 refine_rxn3.py 存結果的那個 out 資料夾")
    done = [c for c in some if c.done and c.ts]
    r = {c.name: again(c) for c in done}
    cards = sorted({c.result["versions"].get("gpu", "unknown") for c in some if c.result})
    print(f"rxn3 精修核對　{time.strftime('%m-%d %H:%M')}　算完 {len(done)} 項，共 {len(some)} 項　{'、'.join(cards)}")
    good = checks(done, r)
    print()
    table(some)
    print()
    remarks(some, done, r)
    left = len(some) - len(done)
    print("結論：" + ("還沒有算完的，看不出來" if not done else "有「不符」或查不到的，請把整個畫面告訴我們" if not good else
                    "該相符的都相符" + (f"，還有 {left} 項沒算完" if left else "")))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
