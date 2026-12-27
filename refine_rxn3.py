"""用 DFT 把 rxn3 的兩個過渡態 s0、s4 精修到底，靠在一起的反應物也放鬆到底，能障才能公平比較。

在 tsfinder 資料夾裡執行，KIT 是這個檔案所在的資料夾：

    python KIT/refine_rxn3.py --check           核對檔案，不做 DFT，幾秒鐘
    python KIT/refine_rxn3.py s0                算 s0，用一張顯示卡
    python KIT/refine_rxn3.py s4 reactant       依序算這兩項
    python KIT/refine_rxn3.py --list            每一項算到哪裡、結果是什麼

中斷了就再執行同一行。每次受力和曲率都存在 out/<項目>/store/，算過的不會重算。算曲率很吃顯示卡記憶體，請用 80 GB 的卡。

s0 和 s4 各做五件事：

  1. 重現。在舊的結構（start/<項目>.xyz）算一次能量和受力，要和我們算的相符，不符就停。
  2. 精修。從模型放鬆過的結構（start/<項目>_relaxed.xyz）開始，只沿反應的方向往上爬，其他方向全部往下放鬆，
     包括往下彎的弱方向。停下來的條件是受力小於 0.0005 Ha/Å，而且估計再放鬆也低不到 0.0005 eV。tsfind 的精修
     停在 0.005，而且每個往下彎的方向都往上爬，所以不能直接用。
  3. 數虛頻。在停下來的地方算曲率，負的頻率全部算，不設門檻。多出來的方向就推開再精修，最多三輪。
  4. 兩側。沿反應的方向往兩邊各推 0.30 Å 再放鬆，看各到哪裡，和 `tsfind certify --irc always` 相同，但是放鬆得更徹底。
     反應物那一側會放鬆到底，看從那裡算起的能障是多少。
  5. 更密的格點。DFT 裡用格點做的積分全部換成更密的格點，把虛頻再數一次。這一步沒算成也不影響結論。

判定規則事先定好：第 2 步停了，剛好 1 個虛頻，一側是反應物側、另一側是產物側，才算通過。

reactant 是專案附的反應物，兩個分子靠在一起，舊的能障從它算起。它用同樣的標準放鬆，因為它如果沒有放鬆到底，
算出來的能障會偏低。
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np

try:
    import tsfind  # noqa: F401
except ImportError:
    sys.path.insert(0, os.getcwd())

HERE = Path(__file__).resolve().parent
RXN = "rxn3_ring6_elim_33"
LEVEL = dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)      # what the project certifies at
SAME_ENERGY, SAME_FORCE = 0.002, 0.0003         # eV and Ha/A; further off from our numbers, something is different
SETTLED, TO_GAIN = 0.0005, 0.0005               # Ha/A; eV that the quadratic model still sees below
SOFT, UP, DOWN, MOST = 0.001, 0.10, 0.20, 80    # Ha/A^2; A that an atom moves at most in one step; steps
RENEW = 10                                      # steps on one exact Hessian
PUSHES, PUSH = 3, 0.25                          # rounds; A
EXPECTED = 0.003                                # Ha/A that the forces may be off after a step of full length
SIDE_STEP, SIDE_FMAX, SIDE_STEPS = 0.30, 0.002, 300     # A, Ha/A, steps; tsfind.certify.irc stops at 0.006
NEAR, APART = 0.10, 0.50                        # A, and
BONDED, INTACT, OPEN = 1.25, 1.10, 1.30         # multiples of the summed covalent radii; see side_of()
SIDES = {"reactant": "是反應物", "reactant_adduct": "在反應物側（氧已經靠到矽旁邊，鍵還沒換）",
         "product": "是產物", "product_adduct": "在產物側（鍵已經換好，離開的那一端還靠在矽旁邊）",
         None: "還不是反應物側，也不是產物側"}
WORDS = {"pass": "通過", "fail": "不通過", None: "沒有結論"}
ITEMS = ("s0", "s4", "reactant")
CM = 521.47                                     # sqrt(eV / A^2 / amu) -> cm^-1


class Arrived(Exception):
    """A side has come to the reactant or the product: the bonds say so, and there is nothing left to follow."""


# --- the reaction and the structures to start from ----------------------------------------------

def lengths(job, x):
    p = np.asarray(x, float).reshape(-1, 3)
    return [float(np.linalg.norm(p[a - 1] - p[b - 1])) for a, b in job["rx"].changing]


def bonded(rx, x):
    """Every pair of atoms closer than 1.25 times the sum of their covalent radii."""
    p = np.asarray(x, float).reshape(-1, 3)
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    return {frozenset((i, j)) for i in range(1, len(p) + 1) for j in range(i + 1, len(p) + 1)
            if d[i - 1, j - 1] < BONDED * rx.bond_scale((i, j))}


def side_of(job, x):
    """Where this structure is: 'reactant', 'reactant_adduct', 'product_adduct', 'product' or None.

    At either end the two bonds that exist must be within 0.10 A of the known end, the two that do not must be at least
    0.50 A longer than at the end where they do, and every pair of atoms must be bonded as that end says. An adduct is
    an end with the other partner still leaning on the silicon: both bonds that should exist are intact (below 1.10
    times the covalent sum) and at least one of the other two is wide open (above 1.30 times).
    tsfind's own test (_side_class) is much looser: a transition state can pass it as "reactant".
    """
    rx, d, k = job["rx"], lengths(job, x), len(job["rx"].breaking)
    broken, formed = range(k), range(k, len(d))
    scale, pairs = [rx.bond_scale(pair) for pair in rx.changing], bonded(rx, x)
    for end, other, kept, gone in (("reactant", "product", broken, formed), ("product", "reactant", formed, broken)):
        here, there = job["ends"][end], job["ends"][other]
        wrong = pairs ^ job["bonds"][end]
        if (all(abs(d[i] - here[i]) <= NEAR for i in kept) and all(d[i] >= there[i] + APART for i in gone)
                and not wrong):
            return end
        if (all(d[i] < INTACT * scale[i] for i in kept) and any(d[i] > OPEN * scale[i] for i in gone)
                and not wrong - {frozenset(rx.changing[i]) for i in gone}):
            return f"{end}_adduct"
    return None


def load(name):
    """One item: the old structure `x`, the one that a model relaxed further, `relaxed`, and the reaction with its two
    ends. Files only; raises ValueError if they disagree."""
    from tsfind import reactions as R
    from tsfind.geometry import read_xyz
    from tsfind.reactions import _bond_map
    from tsfind.surfaces import REFERENCE_LEVEL

    if REFERENCE_LEVEL != LEVEL:
        raise ValueError(f"這份 tsfinder 的 DFT 設定是 {REFERENCE_LEVEL}，不是現在用的 {LEVEL}，請先換成 master")

    rx = R.load(RXN)
    ends = np.load(R.REPO_ROOT / "data" / "endpoints" / f"{rx.name}.npz")
    whole = {end: np.asarray(ends[key], float).reshape(-1)
             for end, key in (("reactant", "x_react"), ("product", "x_prod"))}
    known = json.loads((HERE / "known.json").read_text(encoding="utf-8"))
    job = dict(name=name, rx=rx, known=known[name], E_project=float(ends["e_react"]),
               labels=["-".join(f"{rx.symbols[i - 1]}{i}" for i in pair) for pair in rx.changing],
               bonds={end: set(_bond_map(side)[0]) for end, side in zip(whole, rx.smiles.split(">>"))})
    job["ends"] = {end: lengths(job, y) for end, y in whole.items()}
    for end, y in whole.items():
        if side_of(job, y) != end:
            raise ValueError(f"專案附的 {end} 沒有被認出來")

    def start(file):
        symbols, x = read_xyz(HERE / "start" / f"{file}.xyz")
        if tuple(symbols) != tuple(rx.symbols):
            raise ValueError(f"{file}：原子的種類或順序和 {rx.name} 不同")
        if (odd := (bonded(rx, x) ^ job["bonds"]["reactant"]) - {frozenset(p) for p in rx.changing}):
            raise ValueError(f"{file}：有 {len(odd)} 對原子的鍵和反應物不同，順序可能錯了")
        return np.asarray(x, float).reshape(-1)

    return dict(job, x=whole["reactant"] if name == "reactant" else start(name), relaxed=start(f"{name}_relaxed"))


# --- DFT, remembered on disk -------------------------------------------------------------------

def dft_surface(symbols):
    from tsfind.surfaces import make_surface

    return make_surface("dft", symbols)


@contextmanager
def denser_grid():
    """Every calculation started inside uses grid level 5 instead of 3, and for the response part of the Hessian level 3
    instead of the small SG1 grid."""
    from gpu4pyscf.dft import rks

    plain = rks.KohnShamDFT.__init__

    def denser(self, *args, **kwargs):
        plain(self, *args, **kwargs)
        self.grids.level = 5
        self.cphf_grids.prune, self.cphf_grids.atom_grid, self.cphf_grids.level = self.grids.prune, {}, 3

    rks.KohnShamDFT.__init__ = denser
    try:
        yield
    finally:
        rks.KohnShamDFT.__init__ = plain


class CardMemory:
    """The most GPU memory in use on this card, in GB, while the block runs. It is looked up five times a second."""

    def __enter__(self):
        self.most, self.over = 0.0, threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()
        return self

    def _watch(self):
        try:
            import cupy

            while not self.over.wait(0.2):
                free, total = cupy.cuda.runtime.memGetInfo()
                self.most = max(self.most, (total - free) / 1024 ** 3)
        except Exception:                       # only a number for planning, never a reason to stop
            pass

    def __exit__(self, *error):
        self.over.set()
        self.thread.join()


class Stored:
    """A surface that writes every result to disk and reads it back when the same structure is asked for again."""

    def __init__(self, symbols, level, folder, note, count, around=None):
        self.raw, self.folder, self.note, self.count, self.around = dft_surface(symbols), folder, note, count, around
        self.salt = (json.dumps(level, sort_keys=True) + " ".join(symbols)).encode()
        folder.mkdir(parents=True, exist_ok=True)

    def _file(self, kind, x):
        # Rounded to 1e-9 A, so that a run picked up on another kind of CPU still finds what is stored; + 0.0 drops -0.
        same = (np.round(np.asarray(x, float), 9) + 0.0).tobytes()
        return self.folder / f"{kind}_{hashlib.sha1(self.salt + same).hexdigest()[:20]}.npz"

    def _run(self, kind, x, compute):
        path, t = self._file(kind, x), time.time()
        if path.exists():
            self.count["reused"] += 1
        else:
            if self.around:
                with self.around():
                    found = compute()
            else:
                found = compute()
            part = path.with_name(path.stem + ".part.npz")          # never leave a half-written file behind
            np.savez(part, x=np.asarray(x, float), **found)
            os.replace(part, path)
            self.count[f"{kind}s"] += 1
            self.count[f"{kind}_s"] += time.time() - t
        return np.load(path)

    def _get(self, x):
        d = self._run("gradient", x, lambda: dict(
            e=float(self.raw.energy(x)), g=np.asarray(self.raw.gradient(x), float).reshape(-1)))
        return float(d["e"]), d["g"]

    def energy(self, x):
        return self._get(x)[0]

    def gradient(self, x):
        return self._get(x)[1].copy()

    def hessian(self, x):
        def compute():
            self.note("  算曲率…")
            t = time.time()
            try:
                with CardMemory() as card:
                    H = np.asarray(self.raw.hessian(x), float)
            finally:
                self.count["hessian_GB"] = round(max(self.count["hessian_GB"], card.most), 1)
            self.note(f"  曲率算完，{time.time() - t:.0f} 秒，顯示卡最多用了 {card.most:.1f} GB")
            return dict(H=H)

        return self._run("hessian", x, compute)["H"]


# --- directions ----------------------------------------------------------------------------------

def largest_force(g):
    return float(np.linalg.norm(np.asarray(g).reshape(-1, 3), axis=1).max())


def directions(H, x):
    """(curvature, direction) of every way to change the shape, from the most downward one up; directions in columns."""
    from atomistic_foundation.saddle.refine import _projected_modes

    lam, V, Q = _projected_modes(H, x)
    return lam, Q @ V


def frequencies(H, x, symbols):
    """All vibrations in cm^-1, imaginary ones as negative numbers. Mass-weighted, without translation and rotation."""
    from ase.data import atomic_masses, atomic_numbers

    from tsfind.geometry import EV

    mass = np.array([atomic_masses[atomic_numbers[s]] for s in symbols])
    p, m = np.asarray(x, float).reshape(-1, 3), np.repeat(mass, 3) ** 0.5
    p = p - mass @ p / mass.sum()
    whole = np.array([np.tile(e, len(p)) for e in np.eye(3)] + [np.cross(e, p).reshape(-1) for e in np.eye(3)])
    rest = np.linalg.svd((whole * m).T)[0][:, 6:]
    w = np.linalg.eigvalsh(rest.T @ (H * EV / np.outer(m, m)) @ rest)
    return np.sign(w) * CM * np.sqrt(np.abs(w))


def bond_changes(job, x, v):
    """How much each of the four changing bonds grows per A along v: a direction, or directions in columns."""
    pairs = np.array(job["rx"].changing) - 1
    return stretch(x, pairs)[1] @ v


def reaction_in(job, x, U):
    """How much of the reaction is in each direction, A per A: bonds that break grow while those that form shrink."""
    k = len(job["rx"].breaking)
    change = bond_changes(job, x, U)
    return np.abs(change[:k].sum(0) - change[k:].sum(0))


def stretch(x, pairs):
    """The distances of these pairs of atoms, and the matrix that turns a small step into the change of each."""
    p, (i, j), rows = np.asarray(x, float).reshape(-1, 3), pairs.T, np.arange(len(pairs))
    d = np.linalg.norm(p[i] - p[j], axis=1)
    B = np.zeros((len(pairs), len(p), 3))
    B[rows, i], B[rows, j] = (p[i] - p[j]) / d[:, None], (p[j] - p[i]) / d[:, None]
    return d, B.reshape(len(pairs), -1)


def fixed_pairs(job):
    """Pairs of atoms that are bonded at either end, or bonded to the same atom: their distances are stiff."""
    near = {frozenset(p) for p in job["bonds"]["reactant"] | job["bonds"]["product"]}
    near |= {a ^ b for a in near for b in near if len(a & b) == 1}
    return np.array(sorted(map(sorted, near))) - 1


def along_arcs(job, x, s):
    """x + s, with the parts of the molecule that turn going along arcs.

    On a straight line their bonds would stretch, and the stiff forces from that would drown the weak ones that matter
    here. So every distance between two atoms that are bonded, or bonded to the same atom, changes by what s means to
    first order and by nothing more.
    """
    pairs = fixed_pairs(job)
    d, B = stretch(x, pairs)
    want, y = d + B @ s, x + s
    for _ in range(30):
        d, B = stretch(y, pairs)
        fix = np.linalg.pinv(B, rcond=0.03) @ (want - d)
        y = y + fix
        if np.abs(fix).max() < 1e-7:
            break
    return y


def felt(job, H, g, x):
    """The curvature that steps along arcs feel: H without the part that comes from bonds under force turning."""
    pairs, p, H = fixed_pairs(job), np.asarray(x, float).reshape(-1, 3), H.copy()
    d, B = stretch(x, pairs)
    force = np.linalg.pinv(B, rcond=0.03).T @ g
    for (i, j), r, f in zip(pairs, d, force):
        u = (p[i] - p[j]) / r
        turn, a, b = f / r * (np.eye(3) - np.outer(u, u)), slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
        H[a, a] -= turn
        H[b, b] -= turn
        H[a, b] += turn
        H[b, a] += turn
    return H


# --- down to the bottom, or up to the saddle point itself -----------------------------------------

def tighten(pes, job, x, climbing, note, enough=lambda x: False):
    """Relax completely: down along every direction, except up along the reaction's own one if `climbing`.

    Whenever there is an exact Hessian, that is the direction with most of the reaction in it among those that curve
    downward; between two of them it is the one that continues the last. All others go down, also where the surface
    curves downward. A refinement that goes up along every downward curve would climb to a higher kind of saddle point
    here. A small force is not enough where the molecule is soft, so it also asks how much the quadratic model could
    still gain. An exact Hessian every RENEW steps and at the end, Bofill updates from the forces in between; the
    steps get shorter when the forces are not what the quadratic model said. It also ends where `enough(x)` is true.
    Returns (x, the reaction's direction there, steps, whether it settled).
    """
    from atomistic_foundation.saddle.refine import _bofill_update
    from tsfind.geometry import EV

    x = np.asarray(x, float).copy()
    (e, g), H, age, reach, step, follow = pes._get(x), pes.hessian(x), 0, 0.5, 0, None
    while True:
        lam, U = directions(felt(job, H, g, x), x)
        t, sinking = None, np.ones(len(lam), bool)
        if climbing:
            if not age:
                t = int(np.argmax(reaction_in(job, x, U[:, :max(int((lam < 0).sum()), 1)])))
            else:
                t = int(np.argmax(np.abs(U.T @ follow)))
            follow, sinking[t] = U[:, t], False
        q, k = U.T @ g, np.maximum(np.abs(lam), SOFT)
        left = float((q ** 2 / k).sum()) / 2 * EV
        if largest_force(g) < SETTLED and left < TO_GAIN and (t is None or lam[t] < 0):
            if not age:
                return x, follow, step, True
            H, age = pes.hessian(x), 0
            continue
        if step == MOST:
            return x, follow, step, False
        sink = U[:, sinking] @ (-q[sinking] / k[sinking])
        sink *= min(1.0, reach * DOWN / max(largest_force(sink), 1e-12))
        climb = np.zeros_like(x) if t is None else follow * (q[t] / k[t])
        climb *= min(1.0, reach * UP / max(largest_force(climb), 1e-12))
        x1, step = along_arcs(job, x, sink + climb), step + 1
        s, (e1, g1) = x1 - x, pes._get(x1)
        climb = np.zeros_like(x) if t is None else follow * (follow @ s)
        got, off = (g + g1) @ (s - climb) / 2 * EV, largest_force(g1 - g - H @ s)
        note(f"  第 {step} 步：{(e1 - e) * EV:+.4f} eV，fmax {largest_force(g1):.5f}，走之前估計還有 {left:.4f} eV"
             + ("" if t is None else f"，反應方向的曲率 {lam[t]:+.4f}"))
        H = _bofill_update(H, s, g1 - g)
        shrink = min(1.5, max(0.5, (EXPECTED / max(off, 1e-12)) ** 0.5))
        if got > 5e-4:                          # it went up where it should go down: go back, a bit wiser
            reach *= 0.5
            if age > 1:
                H, age = pes.hessian(x), 0
            continue
        reach = min(1.0, reach * shrink)
        x, e, g, age = x1, e1, g1, age + 1
        if enough(x):
            return x, follow, step, True
        if age == RENEW:
            H, age = pes.hessian(x), 0


def moved(a, b):
    """RMSD in A between two structures of the same molecule after the best fit, every atom to itself."""
    a, b = (np.asarray(q, float).reshape(-1, 3) for q in (a, b))
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(((a @ turn - b) ** 2).sum(1).mean()))


def look(pes, job, x, follow, note):
    """The Hessian at x: every imaginary mode there is, how far from the top, and what is left to gain."""
    from tsfind.geometry import EV

    H, (e, g) = pes.hessian(x), pes._get(x)
    lam, U = directions(H, x)
    q, cm = U.T @ g, frequencies(H, x, job["rx"].symbols)
    found = dict(E_Ha=e, below_start_eV=(job["known"]["E_Ha"] - e) * EV,
                 above_project_reactant_eV=(e - job["E_project"]) * EV, fmax=largest_force(g),
                 left_eV=float((q ** 2 / np.maximum(np.abs(lam), SOFT)).sum()) / 2 * EV,
                 n_negative=int((cm < 0).sum()), lowest_cm=cm[:8].tolist(), lowest_Ha_A2=lam[:8].tolist(),
                 slopes_Ha_A=q[:8].tolist(), moved_from_start_A=moved(job["x"], x),
                 bonds=dict(zip(job["labels"], lengths(job, x))), x=np.asarray(x).tolist())
    extra = [i for i in range(len(lam)) if lam[i] < 0]
    if follow is not None:
        t = int(np.argmax(np.abs(U.T @ follow)))
        extra, follow = [i for i in extra if i != t], U[:, t]
        found.update(distance_from_top_A=float(-q[t] / lam[t]),
                     bond_changes_per_A=dict(zip(job["labels"], bond_changes(job, x, follow).tolist())))
    note(f"  虛頻 {found['n_negative']} 個，最低的 6 個頻率 {np.array2string(cm[:6], precision=1)} cm-1；fmax {found['fmax']:.5f}；"
         f"比舊的低 {found['below_start_eV']:.4f} eV")
    return found, follow, U[:, extra].T


def refine(pes, job, x, climbing, report):
    """Tighten, count, push away from the imaginary modes that should not be there, and again."""
    for turn in range(PUSHES + 1):
        x, follow, steps, settled = tighten(pes, job, x, climbing, report.note)
        found, follow, extra = look(pes, job, x, follow, report.note)
        report.result["rounds"].append(dict(steps=steps, settled=settled, **found))
        report.keep(refined=found, settled=settled)
        if not settled or not len(extra) or turn == PUSHES:
            return x, follow, found, settled
        report.note(f"  有 {len(extra)} 個和反應無關的方向還往下彎，推開再精修，第 {turn + 1} 輪")
        for v in extra:
            v = v * PUSH / largest_force(v)
            x = min((x + v, x - v), key=pes.energy)


# --- the two sides -------------------------------------------------------------------------------

class Recorded:
    """The surface, writing one line and one frame per structure the minimiser asks about."""

    def __init__(self, pes, job, side, folder, note):
        self.pes, self.job, self.side, self.note = pes, job, side, note
        self.rows, self.last = [], None
        self.table = open(folder / f"steps_{side}.csv", "w", newline="", encoding="utf-8")
        self.path = open(folder / f"path_{side}.xyz", "w", encoding="utf-8")
        self.write = csv.writer(self.table)
        self.write.writerow(["step", "E_Ha", "eV_vs_TS", "fmax_Ha_per_A", *job["labels"]])

    def energy(self, x):
        return self.pes.energy(x)

    def gradient(self, x):
        e, g = self.pes._get(x)
        if self.last is None or not np.array_equal(x, self.last):
            self.last = np.array(x, float)
            self._record(e, g)
        return g.copy()

    def _record(self, e, g):
        from tsfind.geometry import EV

        job, step = self.job, len(self.rows)
        row = dict(step=step, E_Ha=e, eV_vs_TS=(e - job["E_ts"]) * EV, fmax=largest_force(g),
                   bonds=dict(zip(job["labels"], lengths(job, self.last))))
        self.rows.append(row)
        self.write.writerow([step, f"{e:.8f}", f"{row['eV_vs_TS']:.4f}", f"{row['fmax']:.6f}",
                             *[f"{d:.4f}" for d in row["bonds"].values()]])
        text = (f"{self.side} {step:3d}  {row['eV_vs_TS']:+.4f} eV  fmax {row['fmax']:.5f}  "
                + "  ".join(f"{n} {d:.3f}" for n, d in row["bonds"].items()))
        self.path.write(xyz(job["rx"].symbols, self.last, text))
        self.table.flush()
        self.path.flush()
        self.note("  " + text)
        if row["eV_vs_TS"] < 0 and side_of(job, self.last) in ("reactant", "product"):
            raise Arrived

    def close(self):
        self.table.close()
        self.path.close()


def xyz(symbols, x, title):
    return f"{len(symbols)}\n{title}\n" + "".join(
        f"{s:2s} {a[0]:14.8f} {a[1]:14.8f} {a[2]:14.8f}\n" for s, a in zip(symbols, np.reshape(x, (-1, 3))))


def relax(pes, job, side, start, folder, note):
    """Follow one side down until it has arrived, and unless that is at the product, on to the bottom.

    On the reactant side the bottom gives the energy that the barrier starts from. Halfway, where the forces got small
    before the side had arrived anywhere, it shows whether this is a place of its own or only a flat stretch.
    """
    from atomistic_foundation.saddle.minimize import fire_minimize
    from tsfind.geometry import EV

    surface = Recorded(pes, job, side, folder, note)
    try:
        x = fire_minimize(surface, start, fmax_tol=SIDE_FMAX, max_iter=SIDE_STEPS).x
    except Arrived:
        x = surface.last
    surface.close()
    where, steps, settled = side_of(job, x), len(surface.rows) - 1, True
    if where != "product":
        note(f"  {side}：第 {steps} 步，{SIDES[where]}，再放鬆到底")
        x, _, more, settled = tighten(pes, job, x, False, note, enough=lambda y: side_of(job, y) == "product")
        where, steps = side_of(job, x), steps + more
    e, g = pes._get(x)
    found = dict(steps=steps, settled=settled, side_of=where, E_Ha=e, below_TS_eV=(job["E_ts"] - e) * EV,
                 above_project_reactant_eV=(e - job["E_project"]) * EV, fmax=largest_force(g),
                 bonds=dict(zip(job["labels"], lengths(job, x))), x=x.tolist())
    if settled and where != "product":
        cm = frequencies(pes.hessian(x), x, job["rx"].symbols)
        found.update(n_negative=int((cm < 0).sum()), lowest_cm=cm[:8].tolist())
    note(f"  {side}：第 {steps} 步{'' if settled else '還沒停'}，比過渡態{'低' if found['below_TS_eV'] > 0 else '高'} "
         f"{abs(found['below_TS_eV']):.3f} eV，{SIDES[where]}")
    return found


def judge(sides):
    """('pass' | 'fail' | None, reason). None means that the calculation did not settle it."""
    for side, s in sides.items():
        if s["below_TS_eV"] <= 0:
            return None, f"{side} 停下來的地方比過渡態還高"
        if not s["settled"]:
            return None, f"{side} 還沒放鬆到底"
        if s["side_of"] is None:
            return None, f"{side} 停在反應物側和產物側以外的地方"
    places = sorted(s["side_of"] for s in sides.values())
    products = sum(p.startswith("product") for p in places)
    if products == 1:
        return "pass", "一側是反應物側，一側是產物側"
    if places == ["reactant", "reactant_adduct"]:
        return None, "一側是反應物，另一側停在中間產物，還沒到產物"
    return "fail", f"兩側都是{'產物側' if products else '反應物側'}"


# --- one item from start to finish ---------------------------------------------------------------

def recount(pes, job, x, report):
    """The imaginary modes at x once more, with everything the DFT integrates numerically on a denser grid."""
    report.note("  換更密的格點，再數一次虛頻")
    dense = report.surface(job["rx"].symbols, denser=True)
    (e, g), H, usual = dense._get(x), dense.hessian(x), pes.hessian(x)
    cm, before = (frequencies(h, x, job["rx"].symbols) for h in (H, usual))
    report.note(f"  原本的格點 {np.array2string(before[:6], precision=1)} cm-1，"
                f"更密的格點 {np.array2string(cm[:6], precision=1)} cm-1")
    return dict(E_Ha=e, fmax=largest_force(g), n_negative=int((cm < 0).sum()), lowest_cm=cm[:8].tolist(),
                usual_grid_cm=before[:8].tolist())


def run(job, report):
    from tsfind.geometry import EV

    note, known, name = report.note, job["known"], job["name"]
    pes, x = report.surface(job["rx"].symbols), job["x"]
    e, g = pes._get(x)
    off = (e - known["E_Ha"]) * EV
    same = abs(off) <= SAME_ENERGY and abs(largest_force(g) - known.get("fmax", largest_force(g))) <= SAME_FORCE
    note(f"  舊的結構：{e:.6f} Ha，fmax {largest_force(g):.5f}，和我們算的{'相符' if same else '不符'}（能量差 {off:+.5f} eV）")
    report.keep(start=dict(E_Ha=e, fmax=largest_force(g), off_eV=off, same=same), rounds=[])
    if not same:
        return report.finish(None, "舊的結構算出來和我們的不符，請先停下來告訴我們")
    x = job["relaxed"]
    e, g = pes._get(x)
    off = (e - known["E_Ha"]) * EV
    note(f"  換到模型放鬆過的結構：比舊的{'低' if off < 0 else '高'} {abs(off):.3f} eV，fmax {largest_force(g):.5f}")
    x, follow, found, settled = refine(pes, job, x, name != "reactant", report)
    (report.folder / f"{name}_refined.xyz").write_text(xyz(job["rx"].symbols, x, (
        f"rxn3 {name}, {found['E_Ha']:.8f} Ha, fmax {found['fmax']:.5f} Ha/A, {found['n_negative']} imaginary")),
        encoding="utf-8")
    if not settled:
        return report.finish(None, f"走了 {MOST} 步還沒停：fmax {found['fmax']:.5f}，估計還能低 {found['left_eV']:.4f} eV")

    gone = max(abs(a - b) for a, b in zip(lengths(job, x), lengths(job, job["x"])))
    said = f"比舊的低 {found['below_start_eV']:.3f} eV，四根鍵最多變了 {gone:.2f} Å"
    if name == "reactant":
        whole = side_of(job, x) == "reactant" and not found["n_negative"]
        return report.finish("pass" if whole else None, f"{said}，虛頻 {found['n_negative']} 個，{SIDES[side_of(job, x)]}")
    said += f"，比專案的反應物高 {found['above_project_reactant_eV']:.3f} eV"

    job["E_ts"], sides = found["E_Ha"], {}
    if found["n_negative"]:
        for sign, side in ((+1.0, "fwd"), (-1.0, "rev")):
            pushed = x + sign * SIDE_STEP / largest_force(follow) * follow
            sides[side] = relax(pes, job, side, pushed, report.folder, note)
            report.keep(sides=sides)
    try:                                        # an extra; the verdict does not wait for it
        report.keep(denser_grid=recount(pes, job, x, report))
    except Exception as exc:
        report.keep(denser_grid=dict(error=clean(exc)))
        note(f"  這一步沒算成，不影響結論：{clean(exc)}")
    if found["n_negative"] != 1:
        return report.finish("fail", f"虛頻有 {found['n_negative']} 個，不是 1 個；{said}")
    verdict, why = judge(sides)
    return report.finish(verdict, f"剛好 1 個虛頻，{why}；{said}")


# --- the items one after the other ---------------------------------------------------------------

def versions():
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for package in ("pyscf", "gpu4pyscf-cuda12x", "gpu4pyscf-cuda11x", "cupy-cuda12x", "cutensor-cu12", "numpy",
                    "scipy"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            pass
    try:
        import cupy

        found["gpu"] = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
        found["gpu_GB"] = round(cupy.cuda.runtime.memGetInfo()[1] / 1024 ** 3, 1)
    except Exception:
        found["gpu"] = "unknown"
    return found


def clean(exc):
    """The error in one line, without the paths of this machine: check_results.py shows it on the screen."""
    return re.sub(r"[^\s'\"]*[/\\][^\s'\"]*", "…", " ".join(f"{type(exc).__name__}: {exc}".split()))[:300]


def trail(exc):
    """The last calls before the error, the innermost one last: file names and functions, no paths."""
    return [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(exc.__traceback__)[-14:]]


class Report:
    """The folder of one item: log.txt gets every line that is printed, result.json is rewritten after every step."""

    def __init__(self, job, folder):
        from tsfind.surfaces import REFERENCE_LEVEL

        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.level, self.began = folder, REFERENCE_LEVEL, time.time()
        self.count = dict(gradients=0, hessians=0, reused=0, gradient_s=0.0, hessian_s=0.0, hessian_GB=0.0)
        self.result = dict(item=job["name"], reaction=job["rx"].name, dft=self.level, versions=versions(),
                           finished=False, verdict=None, why="")
        self.note(f"{job['name']}（{len(job['rx'].symbols)} 個原子），{self.result['versions']}")
        self.keep()

    def surface(self, symbols, denser=False):
        level = dict(self.level, grid="denser") if denser else self.level
        return Stored(symbols, level, self.folder / "store", self.note, self.count, denser_grid if denser else None)

    def note(self, text):
        line = f"{time.strftime('%m-%d %H:%M:%S')}  {text}"
        print(line, flush=True)
        with open(self.folder / "log.txt", "a", encoding="utf-8") as log:
            print(line, file=log)

    def keep(self, **new):
        self.result.update(new, hours_this_start=round((time.time() - self.began) / 3600, 2),
                           cost_this_start=self.count)
        part = self.folder / "result.json.part"
        part.write_text(json.dumps(self.result, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(part, self.folder / "result.json")

    def finish(self, verdict, why):
        self.keep(finished=True, verdict=verdict, why=why)
        self.note(f"=== {self.result['item']} {WORDS[verdict]}：{why} ===")
        return verdict


def attempt(job, out):
    """One item. An error in it does not stop the ones after it, and what was computed stays stored."""
    report = Report(job, out / job["name"])
    try:
        return run(job, report)
    except Exception as exc:
        traceback.print_exc()                   # on the screen only: it shows the paths of this machine
        report.keep(error=clean(exc), error_trail=trail(exc))
        report.note(f"=== {job['name']} 中途出錯，先跳過：{clean(exc)} ===")
        if "out of memory" in str(exc).lower():
            report.note("  顯示卡記憶體不夠。先看卡上有沒有別的程式，沒有的話請換 80 GB 以上的卡，再執行同一行")
        return None


def state(out, name):
    """One line on how far an item has come."""
    f = out / name / "result.json"
    if not f.exists():
        return "還沒開始"
    result = json.loads(f.read_text(encoding="utf-8"))
    if result["finished"]:
        return f"{WORDS[result['verdict']]}：{result['why']}"
    return (f"中途出錯（{result['error']}）" if "error" in result else "算到一半") + "，再執行一次就會接著算"


def main() -> int:
    ap = argparse.ArgumentParser(description="把 rxn3 的 s0、s4 和反應物精修到底，說明在檔案開頭")
    ap.add_argument("names", nargs="*", metavar="項目", help=f"{'、'.join(ITEMS)}；可以一次給好幾個")
    ap.add_argument("--check", action="store_true", help="只核對檔案，不做 DFT")
    ap.add_argument("--list", action="store_true", help="每一項算到哪裡")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果放哪裡，預設是這個檔案旁邊的 out/")
    a = ap.parse_args()
    if unknown := [name for name in a.names if name not in ITEMS]:
        ap.error(f"沒有這一項：{'、'.join(unknown)}。可以用的有：{'、'.join(ITEMS)}")
    if a.list:
        for name in ITEMS:
            print(f"{name:9s} {state(a.out, name)}")
        return 0
    if not a.check and not a.names:
        ap.error("請給項目的名字，或用 --check、--list")
    jobs = [load(name) for name in (a.names or ITEMS)]
    if a.check:
        for job in jobs:
            bonds = zip(job["labels"], lengths(job, job["x"]))
            print(f"{job['name']:9s} " + "  ".join(f"{n} {d:.2f}" for n, d in bonds))
        print(f"{len(jobs)} 項的結構都核對過了")
        return 0
    return 0 if all([attempt(job, a.out) for job in jobs]) else 3


if __name__ == "__main__":
    sys.exit(main())
