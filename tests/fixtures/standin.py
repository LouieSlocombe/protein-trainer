"""Software test double. Emits constant energies and zero gradients for fixtures."""

import os
import sys
from pathlib import Path

deck = Path(sys.argv[1]).read_text()
geometry = Path("geometry.xyz").read_text().splitlines()
atoms = {"H": 1, "C": 6, "N": 7, "O": 8, "Na": 11, "Cl": 17}
count = int(geometry[0])
charge, spin = map(int, deck.split("xyzfile ")[1].split()[:2])
points = []
electrons = -charge
mode = os.getenv("STANDIN_MODE")
if mode == "fail":
    sys.exit(1)
for line in geometry[2:]:
    symbol, *xyz = line.split()
    n = atoms[symbol]
    electrons += n
    coords = [float(v) / 0.529177210544 for v in xyz]
    if mode == "stale":
        coords[0] += 1
    points.append(" ".join([str(n), *map(str, coords)]))
print("TEST DOUBLE\nProgram Version 6.0.1")
print(deck)
print(f"Total Charge Charge .... {charge}")
print(f"Multiplicity Mult .... {spin}")
print(f"Number of Electrons .... {electrons}")
print("SCF NOT CONVERGED" if mode == "scf" else "SCF CONVERGED AFTER 1 CYCLES")
energy = os.getenv("STANDIN_ENERGY", "0.0")
print(f"FINAL SINGLE POINT ENERGY {energy}")
print("ORCA TERMINATED NORMALLY")
Path("orca.engrad").write_text(
    f"{count}\n{energy}\n" + "0\n" * 3 * count + "\n".join(points) + "\n"
)
