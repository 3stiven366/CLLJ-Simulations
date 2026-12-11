"""
Diagnóstico de los campos state_phys_*.nc: localiza NaN/inf, revisa formas
y el rango del eje y. Correr:  python diagnostico_nc.py /ruta/al/experimento
"""
import sys
import numpy as np
from Load_Physics_State import _list_files
import h5py

import sys

try:
    from fluiddyn.util.mpi import rank
except ImportError:
    rank = 0

if rank != 0:
    sys.exit(0)

directory = sys.argv[1] if len(sys.argv) > 1 else "."
archivos, tiempos = _list_files(directory)
print(f"{len(archivos)} archivos, t = {tiempos[0]:.0f} .. {tiempos[-1]:.0f} s "
      f"({tiempos[-1]/86400:.1f} días)\n")

# --- 1) coordenadas y forma del primer archivo ---
with h5py.File(archivos[0], "r") as f:
    x = f["state_phys"]["x"][:]
    y = f["state_phys"]["y"][:]
    ux0 = f["state_phys"]["ux"]
    print("Formas en el primer archivo:")
    print(f"  x: {x.shape}   rango [{x.min():.3e}, {x.max():.3e}]")
    print(f"  y: {y.shape}   rango [{y.min():.3e}, {y.max():.3e}]")
    print(f"  ux: {ux0.shape}  (se espera (ny, nx) = ({len(y)}, {len(x)}))")
    print(f"  y monótona creciente? {np.all(np.diff(y) > 0)}")
    lat = 5.0 + y / 111e3
    print(f"  latitud implícita: [{lat.min():.2f}, {lat.max():.2f}] °N")
print()

# --- 2) escaneo de NaN/inf en TODOS los snapshots ---
print("Escaneando NaN/inf en cada snapshot...")
malos = []
for i, (arch, t) in enumerate(zip(archivos, tiempos)):
    with h5py.File(arch, "r") as f:
        problemas = {}
        for campo in ["ux", "uy", "rot"]:
            arr = f["state_phys"][campo][:]
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            if n_nan or n_inf:
                problemas[campo] = (n_nan, n_inf)
        if problemas:
            malos.append((i, t, problemas))

if not malos:
    print("  No se encontraron NaN ni inf en ningún snapshot.")
    print("  => El problema NO es de NaN; revisar formas / coordenadas arriba.")
else:
    print(f"  {len(malos)} snapshot(s) con NaN/inf:")
    for i, t, prob in malos[:20]:
        detalle = ", ".join(f"{c}: {n[0]} NaN, {n[1]} inf" for c, n in prob.items())
        print(f"    snapshot {i:5d}  t={t/86400:7.2f} d  ->  {detalle}")
    if len(malos) > 20:
        print(f"    ... y {len(malos)-20} más")
    print(f"\n  Primer snapshot malo: índice {malos[0][0]}, t = {malos[0][1]/86400:.2f} días")
    print(f"  Último snapshot bueno antes de ese: índice {malos[0][0]-1}")
