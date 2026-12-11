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


def bond_rotations(d_hat: torch.Tensor) -> torch.Tensor:
    """Proper rotations R (E, 3, 3) with R @ e_z = d_hat, for unit vectors d_hat (E, 3)."""
    helper = torch.zeros_like(d_hat)
    use_x = d_hat[:, 0].abs() < 0.9
    helper[use_x, 0] = 1.0
    helper[~use_x, 1] = 1.0
    x = torch.linalg.cross(helper, d_hat)
    x = x / x.norm(dim=-1, keepdim=True)
    y = torch.linalg.cross(d_hat, x)
    return torch.stack([x, y, d_hat], dim=-1)


def orbital_rotations(R: torch.Tensor, basis: Basis) -> torch.Tensor:
    """
    Block-diagonal real-orbital rotation matrices D(R) (E, n_orb, n_orb), such that the
    lab-frame orbitals are phi_lab = D(R) phi_rotated.
    """
    E = R.shape[0]
    D = R.new_zeros(E, basis.n_orb, basis.n_orb)
    Dd = None
    if 2 in basis.ls:
        T = D_TENSORS.to(R)
        # (R^T T_mu R)_ij, then project onto T_a
        M = torch.einsum("eki,mkl,elj->emij", R, T, R)
        Dd = torch.einsum("emij,aij->ema", M, T)
    for off, l in zip(basis.shell_offsets, basis.ls):
        if l == 0:
            D[:, off, off] = 1.0
        elif l == 1:
            D[:, off : off + 3, off : off + 3] = R
        else:
            D[:, off : off + 5, off : off + 5] = Dd
    return D
