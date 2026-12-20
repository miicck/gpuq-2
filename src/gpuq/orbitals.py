"""
Real atomic-orbital basis and the rotations needed for two-centre (Slater-Koster) hoppings.

Every atom carries the same list of shells (e.g. "spd" -> s, p, d = 9 orbitals). A hopping block
between shells (l1, l2) is built in the *bond frame* (bond along +z), where it is diagonal in |m|
with one free "bond integral" per |m| <= min(l1, l2) (ss-sigma, pp-sigma, pp-pi, ...). It is
rotated into the lab frame with the real-orbital rotation matrices D_l(R):

    H_lab = D_l1(R) V_bond D_l2(R)^T,      R e_z = bond direction

Because V_bond commutes with rotations about (and mirrors containing) the bond axis, the result
does not depend on how R is completed around the bond, and the whole Hamiltonian transforms
covariantly under any rotation of the crystal. Its eigenvalues are therefore exactly invariant,
and exactly equal at symmetry-equivalent k-points.

Orbital order within a shell, with (|m|, c/s) labels (c ~ cos(m phi), s ~ sin(m phi)):
    s: s(0c)
    p: x(1c) y(1s) z(0c)
    d: z2(0c) xz(1c) yz(1s) xy(2s) x2-y2(2c)
"""

import math
from dataclasses import dataclass

import torch

SHELL_L = {"s": 0, "p": 1, "d": 2}
ORBITAL_LABELS = {
    0: [(0, "c")],
    1: [(1, "c"), (1, "s"), (0, "c")],
    2: [(0, "c"), (1, "c"), (1, "s"), (2, "s"), (2, "c")],
}
ORBITAL_NAMES = {0: ["s"], 1: ["px", "py", "pz"], 2: ["dz2", "dxz", "dyz", "dxy", "dx2-y2"]}


def _d_tensors() -> torch.Tensor:
    """Frobenius-orthonormal traceless symmetric 3x3 matrices, in d-orbital order."""
    f64 = torch.float64
    t = torch.zeros(5, 3, 3, dtype=f64)
    t[0] = torch.diag(torch.tensor([-1.0, -1.0, 2.0], dtype=f64)) / math.sqrt(6)  # z2
    t[1, 0, 2] = t[1, 2, 0] = 1 / math.sqrt(2)  # xz
    t[2, 1, 2] = t[2, 2, 1] = 1 / math.sqrt(2)  # yz
    t[3, 0, 1] = t[3, 1, 0] = 1 / math.sqrt(2)  # xy
    t[4] = torch.diag(torch.tensor([1.0, -1.0, 0.0], dtype=f64)) / math.sqrt(2)  # x2-y2
    return t


D_TENSORS = _d_tensors()


@dataclass(frozen=True)
class Basis:
    """The orbital basis carried by every atom, e.g. Basis("spd") or Basis("sspd")."""

    shells: str = "spd"

    def __post_init__(self):
        if not self.shells or any(c not in SHELL_L for c in self.shells):
            raise ValueError(
                f"Basis shells must be a non-empty string of s/p/d, got {self.shells!r}"
            )

    @property
    def ls(self) -> list[int]:
        return [SHELL_L[c] for c in self.shells]

    @property
    def n_shells(self) -> int:
        return len(self.shells)

    @property
    def n_orb(self) -> int:
        return sum(2 * l + 1 for l in self.ls)

    @property
    def shell_offsets(self) -> list[int]:
        out, o = [], 0
        for l in self.ls:
            out.append(o)
            o += 2 * l + 1
        return out

    @property
    def orbital_shell(self) -> torch.Tensor:
        """Shell index of each orbital (n_orb,)."""
        return torch.tensor(
            [a for a, l in enumerate(self.ls) for _ in range(2 * l + 1)], dtype=torch.long
        )

    @property
    def orbital_names(self) -> list[str]:
        return [f"{a}{n}" for a, l in enumerate(self.ls) for n in ORBITAL_NAMES[l]]

    @property
    def n_bond_params(self) -> int:
        """Number of two-centre integrals per ordered atom pair."""
        return sum(min(la, lb) + 1 for la in self.ls for lb in self.ls)

    def _bond_param_keys(self) -> list[tuple[int, int, int]]:
        return [
            (a, b, m)
            for a, la in enumerate(self.ls)
            for b, lb in enumerate(self.ls)
            for m in range(min(la, lb) + 1)
        ]

    def bond_param_transpose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Slater-Koster parity relation between the two orderings of an atom pair:

            V_ji[b, a, m] = (-1)^(l_a + l_b) V_ij[a, b, m]

        Returns (perm, sign) with V_ji = sign * V_ij[..., perm]. A hopping model must obey this
        for the reversed bond (j -> i, -d) to equal the transpose of the forward one, which is what
        makes the Hamiltonian covariant under operations that reverse bonds (e.g. inversion).
        """
        keys = self._bond_param_keys()
        where = {k: p for p, k in enumerate(keys)}
        perm = [where[(b, a, m)] for (a, b, m) in keys]
        sign = [(-1.0) ** (self.ls[a] + self.ls[b]) for (a, b, m) in keys]
        return torch.tensor(perm, dtype=torch.long), torch.tensor(sign)

    def bond_frame_index(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Where each bond integral goes in the bond-frame block.

        Returns (flat_pos, param_idx): V.view(-1)[flat_pos] = params[param_idx]
        """
        pos, idx, p = [], [], 0
        no, offs = self.n_orb, self.shell_offsets
        for a, la in enumerate(self.ls):
            for b, lb in enumerate(self.ls):
                for m in range(min(la, lb) + 1):
                    for mu, lab_mu in enumerate(ORBITAL_LABELS[la]):
                        for nu, lab_nu in enumerate(ORBITAL_LABELS[lb]):
                            if lab_mu[0] == m and lab_mu == lab_nu:
                                pos.append((offs[a] + mu) * no + offs[b] + nu)
                                idx.append(p)
                    p += 1
        assert p == self.n_bond_params
        return torch.tensor(pos, dtype=torch.long), torch.tensor(idx, dtype=torch.long)

    def orbital_rotations(self, R: torch.Tensor) -> torch.Tensor:
        """
        Block-diagonal real-orbital rotation matrices D(R) (E, n_orb, n_orb), such that the
        lab-frame orbitals are phi_lab = D(R) phi_rotated.
        """
        E, no = R.shape[0], self.n_orb
        Dd = None
        if 2 in self.ls:
            T = D_TENSORS.to(R)
            # (R^T T_mu R)_ij, then project onto T_a
            M = torch.einsum("eki,mkl,elj->emij", R, T, R)
            Dd = torch.einsum("emij,aij->ema", M, T)
        # assembled out of place (rows of blocks), so it can be vmapped
        rows = []
        for off, l in zip(self.shell_offsets, self.ls):
            block = {0: R.new_ones(E, 1, 1), 1: R, 2: Dd}[l]
            n = block.shape[-1]
            rows.append(
                torch.cat([R.new_zeros(E, n, off), block, R.new_zeros(E, n, no - off - n)], dim=-1)
            )
        return torch.cat(rows, dim=1)


def bond_rotations(d_hat: torch.Tensor) -> torch.Tensor:
    """Proper rotations R (E, 3, 3) with R @ e_z = d_hat, for unit vectors d_hat (E, 3)."""
    use_x = d_hat[:, 0].abs() < 0.9
    e_x, e_y = d_hat.new_tensor([1.0, 0.0, 0.0]), d_hat.new_tensor([0.0, 1.0, 0.0])
    helper = torch.where(use_x.unsqueeze(-1), e_x, e_y)
    x = torch.linalg.cross(helper, d_hat)
    x = x / x.norm(dim=-1, keepdim=True)
    y = torch.linalg.cross(d_hat, x)
    return torch.stack([x, y, d_hat], dim=-1)


# Valence shells used by the "auto" per-element basis. Anything not listed gets spd: transition
# metals, alkali/alkaline-earth metals from K down (their low-lying d states matter), and the
# lanthanides/actinides (whose f states this basis cannot describe).
AUTO_SHELLS = {
    **{sym: "s" for sym in ["H", "He"]},
    **{sym: "sp" for sym in ["Li", "Be", "Na", "Mg"]},
    **{sym: "sp" for sym in ["B", "C", "N", "O", "F", "Ne"]},
    **{sym: "sp" for sym in ["Al", "Si", "P", "S", "Cl", "Ar"]},
    **{sym: "sp" for sym in ["Ga", "Ge", "As", "Se", "Br", "Kr"]},
    **{sym: "sp" for sym in ["In", "Sn", "Sb", "Te", "I", "Xe"]},
    **{sym: "sp" for sym in ["Tl", "Pb", "Bi", "Po", "At", "Rn"]},
}
AUTO_DEFAULT = "spd"


def _sorted_shells(shells: str) -> str:
    Basis(shells)  # validate
    return "".join(sorted(shells, key=lambda c: SHELL_L[c]))


MAX_Z = 100  # largest atomic number the model embeds


@dataclass(frozen=True)
class ElementBasis:
    """
    Which shells each element carries.

    spec: "auto" (AUTO_SHELLS), a uniform shell string for every element (e.g. "spd"), or either
    followed by per-element overrides, e.g. "auto,Li:spd,Cs:sp" or "sp,Fe:spd".

    All elements' shells are laid out inside one padded per-atom block (`padded`, the union of
    shells with the maximum multiplicity of each l); an element uses the first n_l shells of each
    l in that block. `orbital_mask(z)` says which padded orbitals an element really has.
    """

    spec: str = "auto"

    def _table(self) -> tuple[str, dict[int, str]]:
        from ase.data import atomic_numbers

        head, *overrides = [t.strip() for t in self.spec.split(",") if t.strip()]
        if head == "auto":
            default = AUTO_DEFAULT
            table = {atomic_numbers[s]: _sorted_shells(v) for s, v in AUTO_SHELLS.items()}
        else:
            default, table = _sorted_shells(head), {}
        for o in overrides:
            sym, _, shells = o.partition(":")
            if sym not in atomic_numbers or not shells:
                raise ValueError(f"Bad basis override {o!r} in {self.spec!r} (want e.g. 'Fe:spd')")
            table[atomic_numbers[sym]] = _sorted_shells(shells)
        return default, table

    def shells_for(self, z: int) -> str:
        default, table = self._table()
        return table.get(z, default)

    @property
    def padded(self) -> Basis:
        default, table = self._table()
        counts = {c: max(s.count(c) for s in [default, *table.values()]) for c in "spd"}
        return Basis("".join(c * counts[c] for c in "spd"))

    def valence_electrons(self, z: int) -> int | None:
        """
        Electrons that element z's shells in this basis describe: the outer s (and p) electrons,
        plus d electrons where it has a d shell for them (transition metals; the full d10 of
        p-block elements from Ga on, if they get a d shell). None where the count is ambiguous:
        lanthanides/actinides other than La, Ac, Th (their f electrons), Lu (a full 4f shell
        inside the valence window), transition metals without a d shell, and counts the shells
        could not hold.
        """
        shells = self.shells_for(z)
        has_d = "d" in shells
        # (first Z, last Z, electrons = Z - core) for each block of the periodic table
        blocks = [
            (1, 2, 0),
            (3, 10, 2),
            (11, 18, 10),
            (19, 20, 18),
            (21, 30, 18),
            (31, 36, 28),
            (37, 38, 36),
            (39, 48, 36),
            (49, 54, 46),
            (55, 56, 54),
            (57, 57, 54),
            (72, 80, 68),
            (81, 86, 78),
            (87, 88, 86),
            (89, 90, 86),
        ]
        for lo, hi, core in blocks:
            if lo <= z <= hi:
                n = z - core
                break
        else:
            return None
        transition = 21 <= z <= 29 or 39 <= z <= 47 or 72 <= z <= 79
        group12 = z in (30, 48, 80)
        post_transition = 31 <= z <= 36 or 49 <= z <= 54 or 81 <= z <= 86
        if transition and not has_d:
            return None
        if group12 and not has_d:
            n -= 10  # d10 left in the core
        if post_transition and has_d:
            n += 10  # the full d10 shell under the p-block valence
        return n if n <= 2 * Basis(shells).n_orb else None

    def valence_table(self, max_z: int) -> torch.Tensor:
        """(max_z + 1,) int64: valence_electrons of each element, -1 if unknown."""
        out = [self.valence_electrons(z) for z in range(max_z + 1)]
        return torch.tensor([-1 if n is None else n for n in out], dtype=torch.int64)

    def unsupported(self, max_z: int) -> frozenset[int]:
        """Elements 1..max_z this basis cannot describe (unknown valence electron count)."""
        table = self.valence_table(max_z)
        return frozenset(z for z in range(1, max_z + 1) if table[z] < 0)

    def orbital_mask(self, max_z: int) -> torch.Tensor:
        """(max_z + 1, n_orb of padded) bool: which padded orbitals each element has."""
        padded = self.padded
        mask = torch.zeros(max_z + 1, padded.n_orb, dtype=torch.bool)
        for z in range(max_z + 1):
            want = {c: self.shells_for(z).count(c) for c in "spd"}
            seen = {c: 0 for c in "spd"}
            for c, off in zip(padded.shells, padded.shell_offsets):
                if seen[c] < want[c]:
                    mask[z, off : off + 2 * SHELL_L[c] + 1] = True
                seen[c] += 1
        return mask
