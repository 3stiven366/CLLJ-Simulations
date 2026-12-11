from fluidsim.solvers.ns2d.solver import Simul
from fluiddyn.util.mpi import rank, comm, nb_proc
import numpy as np
import os
import json
import csv
import time

t_inicio = time.time()
# ============================================================================
#  SECTION 1 — GLOBAL CONSTANTS
# ============================================================================
#
# Cambios respecto a V2 (ver logbook):
#   1. La vorticidad de la onda ya NO se deriva a mano. Se construye psi' (con
#      el taper meridional) y se calcula zeta' = laplaciano(psi') en Fourier:
#      zeta'_fft = -K^2 psi'_fft. En V2 el término del coseno tenía el signo
#      relativo invertido, así que zeta' no era el rotacional de ningún campo.
#   2. La envolvente meridional de psi' es periódica (suma de imágenes): la
#      onda es suave en la frontera periódica en y. En V2 la Gaussiana se
#      cortaba en el borde (hasta 17 % del pico) y generaba Gibbs.
#   3. sigma_x se define como fracción de la longitud de onda
#      (SIGMA_X_OVER_LAMBDA). En V2, k*sigma_x ~ 1 y el pico espectral no caía
#      en la lambda nominal. DECISIÓN DE MODELADO: revisar.
#   4. El forzamiento se entrega directamente en Fourier
#      (monkeypatch_compute_forcing_fft_each_time).
#   5. El ruido se genera en la malla GLOBAL con semilla fija: no depende del
#      número de procesos MPI.
#   6. Normalización exacta: C = amp / max|u'| de la forma unitaria del
#      paquete (antes C = amp/k, error de hasta 26 %).
#   7. Inyección casi impulsiva (6 h) y sigma_y >= 3.5°.
#
# Convención de FluidSim (fluidfft, vecfft_from_rotfft):
#   zeta = dv/dx - du/dy,   u = -dpsi/dy,   v = dpsi/dx,   zeta = lap(psi)

ACTIVE_WAVES: bool = True        # True: ondas + jet   |   False: solo jet
ACTIVE_JET_FORCING: bool = True  # forzamiento estacionario F_jet = +D zeta_jet,
                                 # D = nu_2 K^2 + nu_4 K^4 (ver SECCIÓN 6)

PHI_REF = 15.0
M_LAT = 111e3
M_LON = 111e3 * np.cos(np.radians(PHI_REF))
OMEGA_EARTH: float = 7.292e-5           # [s^-1]
R_EARTH: float     = 6.371e6            # [m]
days: int = 90                          # Days of simulation
period: int = 86400 * days              # [s]

Lx_deg: int = 140                       # [°] dominio zonal (idealizado)
Ly_deg: int = 20                        # [°] dominio meridional (5°N - 25°N)
Nx: int    = 4096                       # Zonal points
Ny: int    = 512                        # Southern points

# beta en PHI_REF = 15°N:  beta = 2*Omega*cos(phi)/a  ≈ 2.21e-11
BETA: float = 2.0 * OMEGA_EARTH * np.cos(np.radians(PHI_REF)) / R_EARTH   # [s⁻¹ m⁻¹]

#________________________
# ── Disipación ───────────────────────────────────────────────────────────
# NU_2 = L_nu^2 / tau con L_nu = 400 km, tau = 10 d (decisión de modelado).
# OJO: con este valor el jet es linealmente estable (análisis de modos
# normales); la inestabilidad del interior se apaga entre L_nu = 300 y 400 km.
# NU_4: FluidSim integra la disipación de forma exacta (factor integrante),
# así que NO hay criterio de estabilidad difusiva; el valor se justifica por el
# tiempo de amortiguamiento en la escala de corte (decenas de Delta t).
NU_2: float = 1.85e5                    # [m²/s]  viscosidad de orden 2
NU_4: float = 1.7e11                    # [m⁴/s]  hiperviscosidad
#_________________________

LAT_MIN: float = 5.0        # [°N] borde sur del dominio (y = 0)
TAPER_DEG: float = 3.0      # [°] ancho del taper del jet en cada borde

JET_PARAMS: list[tuple] = [
    # (lat_center [°N], amplitude [m/s], sigma [°])
    ( 12.160,   -6.112,  1.380),
    ( 21.593,   -5.523,  3.480),
    ( 15.733,   -4.974,  1.940),
    ]


# ── Catálogo de eventos de onda del este ────────────────────────────────────
CATALOG_SEED       = 45      # 12345 valor usado para 20 días
EVENT_SPACING_DAYS = 7.0     # tiempo entre nacimientos consecutivos [días]
# Inyección casi impulsiva: el paquete se desplaza ~200 km << lambda durante
# la inyección, así que entra a la ventana libre con la forma y amplitud del
# catálogo (con 1.5 d se perdía ~16 % de amplitud por el arrastre). Después la
# propagación la decide el modelo: c_phase NO es un parámetro controlado.
T_INJECT_DAYS      = 0.25    # duración de la inyección (canilla abierta) [días] = 6 h
T_RAMP_DAYS        = 0.0625  # rampas suaves de subida/bajada [días] = 1.5 h

WAVE_RANGES = dict(
    wavelength = (2.5e6, 4.0e6),    # [m]   banda objetivo (se cuantiza a Lx/n)
    c_phase    = (7.0, 12.0),       # [m/s] fase hacia el oeste (solo durante la inyección)
    amp        = (3.0, 8.0),        # [m/s] alpha = max|u'| del patrón de forzamiento
                                    #       (C = alpha / max|u'| de la forma unitaria)
    lat0_deg   = (11.0, 17.0),      # [°N]
    sigma_y    = (3.5, 5.0),        # [°] mínimo 3.5° -> (k sigma_y)^2 > 1/e para toda
                                    #     lambda: el viento máximo es v' en la vaguada
)

# Ancho zonal de la envolvente como fracción de lambda. Con 0.75 el pico
# espectral cae en la lambda nominal para n = 4, 5, 6 y la envolvente vale
# <= 3e-2 en la distancia Lx/2. Rango (a, a) = valor fijo.
# Sigue consumiendo un número aleatorio en la misma posición que el antiguo
# sigma_x, así que lambda, c, amp, lat0, sigma_y y fase del catálogo son las
# mismas que en V2 para la misma semilla.
SIGMA_X_OVER_LAMBDA = (0.75, 0.75)

NOISE_SIGMA = 0.5                       # [m/s] ruido sintético en u
NOISE_SEED  = 2024                      # semilla global (independiente de MPI)


# ============================================================================
# SECTION 2 — FLUIDSIM PARAMETER CONFIGURATION
# ============================================================================

params = Simul.create_default_params()
params.oper.type_fft = "fft2d.mpi_with_fftw1d"
# Domain
params.oper.Lx = Lx_deg * M_LON  # [m]
params.oper.Ly = Ly_deg * M_LAT  # [m]
params.oper.nx = Nx
params.oper.ny = Ny
params.oper.coef_dealiasing = 2/3

# Physical parameters
params.beta = BETA
params.nu_2 = NU_2
params.nu_4 = NU_4

# Temporary integration
params.time_stepping.t_end = period
params.time_stepping.USE_CFL = True
params.time_stepping.deltat_max = float(50)     # [s]
params.time_stepping.deltat0 = float(20)        # [s]

# Velocity field initialization
params.init_fields.type = "in_script"

# Activation of the forcing with monkey-patching
params.forcing.enable = ACTIVE_WAVES or ACTIVE_JET_FORCING
params.forcing.type = "in_script"
params.forcing.key_forced = "rot_fft"

# Output  ('J' = jet sostenido con F_jet = +D zeta_jet)
_tag = f"{'W' if ACTIVE_WAVES else 'noW'}_{'J' if ACTIVE_JET_FORCING else 'noJ'}"
params.output.sub_directory = f"barotropic_cllj_{_tag}"
params.output.periods_print.print_stdout     = 3600.0       # [s]
params.output.periods_save.phys_fields       = 3600.0       # [s]
params.output.periods_save.spectra           = 3600.0       # [s]
params.output.periods_save.spatial_means     = 3600.0       # [s]
params.output.periods_save.spect_energy_budg = 3600.0       # [s]
params.output.periods_save.increments        = 3600.0       # [s]


#------------------------------------------------------------------
# SECTION 3 — PHYSICAL FUNCTIONS
#------------------------------------------------------------------

def _taper(lats: np.ndarray) -> np.ndarray:
    """Taper coseno de ancho TAPER_DEG en cada borde meridional: 0 en el borde, 1 en el interior."""
    L = Ly_deg * M_LAT
    w = TAPER_DEG * M_LAT
    t = np.ones_like(lats)
    m1 = lats < w
    t[m1] = 0.5 * (1.0 - np.cos(np.pi * lats[m1] / w))
    m2 = lats > L - w
    t[m2] = 0.5 * (1.0 - np.cos(np.pi * (L - lats[m2]) / w))
    return t


def _dtaper(lats: np.ndarray) -> np.ndarray:
    """Derivada analítica de _taper respecto a y."""
    L = Ly_deg * M_LAT
    w = TAPER_DEG * M_LAT
    d = np.zeros_like(lats)
    m1 = lats < w
    d[m1] =  0.5 * (np.pi / w) * np.sin(np.pi * lats[m1] / w)
    m2 = lats > L - w
    d[m2] = -0.5 * (np.pi / w) * np.sin(np.pi * (L - lats[m2]) / w)
    return d


def Jet_Field(lats: np.ndarray) -> np.ndarray:
    """
    Perfil zonal medio del CLLJ (superposición de Gaussianas, con taper):

        u_bar(y) = Gamma(y) * Sum A_i exp{-(y - y_i)^2 / (2 sigma_i^2)}

    lats : coordenada y del modelo [m], y = 0 en LAT_MIN.
    Devuelve u_bar [m/s] (negativo = del este).
    """
    u_bar = np.zeros(len(lats))
    for lat0, amp, sigma in JET_PARAMS:
        y0 = (lat0 - LAT_MIN) * M_LAT
        sg = sigma * M_LAT
        u_bar += amp * np.exp(-((lats - y0)**2 / (2 * sg**2)))
    return u_bar * _taper(lats)


def jet_vorticity(lats: np.ndarray) -> np.ndarray:
    """zeta_jet = -d(u_bar)/dy, derivada analítica (incluye el taper)."""
    u  = np.zeros_like(lats)
    du = np.zeros_like(lats)
    for lat_real, amp, sigma in JET_PARAMS:
        y0 = (lat_real - LAT_MIN) * M_LAT
        sg = sigma * M_LAT
        g = amp * np.exp(-((lats - y0)**2) / (2 * sg**2))
        u  += g
        du += g * (-(lats - y0) / sg**2)
    return -(du * _taper(lats) + u * _dtaper(lats))


def quantize_wavelength(lam_target, Lx):
    """Ajusta lambda a Lx/n para que la portadora cierre en el dominio periódico."""
    n = max(1, round(Lx / lam_target))
    return Lx / n, n


def write_wave_catalog(path_run):
    """Vuelca el catálogo completo de eventos a CSV. Solo rank 0, una vez."""
    if rank != 0:
        return
    p = os.path.join(path_run, "wave_catalog.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "event_id", "t_birth_days", "t_inject_days", "t_ramp_days",
            "wavelength_target_km", "wavelength_km", "n_cycles",
            "T_days", "c_phase_ms", "amp_ms", "lat0_deg",
            "sigma_y_deg", "sigma_x_km", "sigma_x_over_lambda",
            "phase_rad", "x_entry_km", "C_m2s", "C_over_amp_over_k",
        ])
        for ev in WAVE_CATALOG:
            w.writerow([
                ev['event_id'],
                round(ev['t_birth'] / 86400.0, 4),
                round(ev['t_inject'] / 86400.0, 4),
                round(ev['t_ramp'] / 86400.0, 4),
                round(ev['wavelength_target'] / 1e3, 2),
                round(ev['wavelength'] / 1e3, 2),
                ev['n_cycles'],
                round(ev['T'] / 86400.0, 4),
                round(ev['c_phase'], 4),
                round(ev['amp'], 4),
                round(ev['lat0'] / M_LAT + LAT_MIN, 4),
                round(ev['sigma_y'] / M_LAT, 4),
                round(ev['sigma_x'] / 1e3, 2),
                round(ev['sigma_x'] / ev['wavelength'], 4),
                round(ev['phase'], 6),
                round(ev['x_entry'] / 1e3, 2),
                round(ev['C'], 2),
                round(ev['C'] * (2.0 * np.pi / ev['wavelength']) / ev['amp'], 4),
            ])
    print(f"[rank 0] Catálogo escrito: {p} ({len(WAVE_CATALOG)} eventos)")


def wave_envelope(t, ev):
    """
    Envolvente temporal suave W(t) en [0, 1]: sube 0->1 (rampa coseno), se
    mantiene y baja 1->0 dentro de [t_birth, t_birth + t_inject]. Cero fuera.
    """
    s  = t - ev['t_birth']
    ti = ev['t_inject']
    tr = ev['t_ramp']
    if s < 0.0 or s > ti:
        return 0.0
    if s < tr:
        return 0.5 * (1.0 - np.cos(np.pi * s / tr))
    if s > ti - tr:
        return 0.5 * (1.0 - np.cos(np.pi * (ti - s) / tr))
    return 1.0


def easterly_wave_psi(lats, lons, t, ev, x_shift=0.0):
    """
    Función corriente psi' [m^2/s] de un evento de onda del este en el
    instante t, multiplicada por la envolvente temporal W(t):

        psi' = W(t) (amp/k) G_x(x) G_y(y) sin(k x + omega tau + phase)

    G_x: Gaussiana en la distancia zonal periódica a x_c(t).
    G_y: Gaussiana periódica en y (suma de imágenes) centrada en y_0.
    La vorticidad NO se calcula aquí: se obtiene en Fourier como
    zeta' = -K^2 psi' (SECCIÓN 6). No se usa el taper del jet: su segunda
    derivada generaba vorticidad artificial en la franja del borde.

    x_shift = U0*t: la onda se prescribe en el marco de tierra,
    x_tierra = x_modelo + U0*t (ver SECCIÓN 4).

    La distancia zonal es periódica y la lambda está cuantizada a Lx/n, así
    que la envolvente y la portadora son continuas en la costura en x.
    """
    W = wave_envelope(t, ev)
    if W == 0.0:
        return np.zeros((len(lats), len(lons)))

    Lx = Lx_deg * M_LON
    sigma_x = ev['sigma_x']
    sigma_y = ev['sigma_y']
    k     = 2.0 * np.pi / ev['wavelength']
    omega = 2.0 * np.pi / ev['T']
    tau   = t - ev['t_birth']
    x_c   = ev['x_entry'] - ev['c_phase'] * tau

    Ly = Ly_deg * M_LAT
    X, Y = np.meshgrid(lons, lats)
    X = X + x_shift                                  # coordenada de tierra
    delta_x = (X - x_c + Lx / 2.0) % Lx - Lx / 2.0   # distancia zonal periódica
    theta   = k * X + omega * tau + ev['phase']      # fase hacia el oeste

    # Envolvente meridional PERIÓDICA (suma de imágenes en y = y0 + m*Ly):
    # suave en la costura y = 0 / y = Ly, sin Gibbs. Con sigma_y <= 5° y
    # Ly = 20°, las imágenes m = -1, 0, 1 bastan.
    G_y = np.zeros_like(Y)
    for m in [-1, 0, 1]:
        delta_y = Y - ev['lat0'] - m * Ly
        G_y = G_y + np.exp(-delta_y**2 / (2 * sigma_y**2))
    G_x = np.exp(-delta_x**2 / (2 * sigma_x**2))

    C = ev['C']                       # amp / max|u'| unitario (build_wave_catalog)
    Psi = C * G_y * G_x * np.sin(theta)
    return Psi * W


def _unit_wave_speed(dx, dy, ev):
    """
    |u'| de la forma unitaria del paquete (C = 1) en coordenadas relativas al
    centro (dx = x - x_c, dy = y - y_0), con derivadas primeras analíticas:

        psi_1 = G_x(dx) G_y(dy) sin(k dx + phi0),   phi0 = k x_entry + phase
        u = -d(psi_1)/dy,   v = d(psi_1)/dx

    Como la portadora y la envolvente se mueven a la misma velocidad c, la
    forma es rígida: este máximo no depende del tiempo.
    """
    Ly = Ly_deg * M_LAT
    sx = ev['sigma_x']
    sy = ev['sigma_y']
    k = 2.0 * np.pi / ev['wavelength']
    phi0 = k * ev['x_entry'] + ev['phase']
    theta = k * dx + phi0

    G_x = np.exp(-dx**2 / (2 * sx**2))
    G_y = np.zeros_like(dy)
    dG_y = np.zeros_like(dy)
    for m in [-1, 0, 1]:
        dym = dy - m * Ly
        g = np.exp(-dym**2 / (2 * sy**2))
        G_y = G_y + g
        dG_y = dG_y + g * (-dym / sy**2)

    dpsi_dx = G_y * G_x * (-(dx / sx**2) * np.sin(theta) + k * np.cos(theta))
    dpsi_dy = dG_y * G_x * np.sin(theta)
    return np.sqrt(dpsi_dx**2 + dpsi_dy**2)


def wave_speed_max(ev, n_grid=401, n_refine=3):
    """
    max |u'| de la forma unitaria (C = 1). Búsqueda en una malla de n_grid^2
    puntos alrededor del centro y luego n_refine refinamientos locales
    (cada uno reduce el paso 20 veces). Error relativo ~ 1e-8.
    """
    Lx = Lx_deg * M_LON
    Ly = Ly_deg * M_LAT
    hx = min(4.0 * ev['sigma_x'], Lx / 2.0)
    hy = min(4.0 * ev['sigma_y'], Ly / 2.0)
    dx_c = 0.0
    dy_c = 0.0
    best = 0.0
    for it in range(n_refine + 1):
        dxs = np.linspace(dx_c - hx, dx_c + hx, n_grid)
        dys = np.linspace(dy_c - hy, dy_c + hy, n_grid)
        DX, DY = np.meshgrid(dxs, dys)
        S = _unit_wave_speed(DX, DY, ev)
        i = np.argmax(S)
        best = S.flat[i]
        dx_c = DX.flat[i]
        dy_c = DY.flat[i]
        hx = 20.0 * hx / (n_grid - 1)
        hy = 20.0 * hy / (n_grid - 1)
    return best


def active_events(t_now, catalog=None):
    """Devuelve la lista de eventos con la canilla abierta en t_now (puede ser >1)."""
    if catalog is None:
        catalog = WAVE_CATALOG
    return [ev for ev in catalog if wave_envelope(t_now, ev) > 0.0]


def global_noise(ny, nx, sigma=NOISE_SIGMA, seed=NOISE_SEED):
    """
    Ruido gaussiano de media cero en la malla GLOBAL (ny, nx). Todos los ranks
    generan el mismo arreglo, así que el resultado no depende de nb_proc.
    Nota: es ruido a escala de malla; la viscosidad lo amortigua en < 1 min.
    """
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, sigma, (ny, nx))


def build_wave_catalog(t_max, Lx, seed=CATALOG_SEED, verbose=True):
    """
    Tren secuencial de eventos de onda del este con lambda CUANTIZADA.
    Determinístico: idéntico en todos los ranks (semilla fija).

    Cada evento inyecta durante T_INJECT_DAYS con rampas coseno y luego se
    apaga, dejando una ventana de evolución libre.
    sigma_x = (fracción sorteada en SIGMA_X_OVER_LAMBDA) * lambda cuantizada.
    """
    rng = np.random.default_rng(seed)
    events, t = [], 0.0
    spacing = EVENT_SPACING_DAYS * 86400.0
    while t < t_max:
        lam_target = rng.uniform(*WAVE_RANGES['wavelength'])
        lam_q, n   = quantize_wavelength(lam_target, Lx)
        c_p        = rng.uniform(*WAVE_RANGES['c_phase'])
        x_entry    = rng.uniform(0.0, Lx)
        amp        = rng.uniform(*WAVE_RANGES['amp'])
        lat0       = (rng.uniform(*WAVE_RANGES['lat0_deg']) - LAT_MIN) * M_LAT
        sigma_y    = rng.uniform(*WAVE_RANGES['sigma_y']) * M_LAT
        sx_frac    = rng.uniform(*SIGMA_X_OVER_LAMBDA)   # misma posición que el antiguo sigma_x
        phase      = rng.uniform(0.0, 2.0 * np.pi)
        events.append(dict(
            event_id   = len(events),
            t_birth    = t,
            wavelength_target = lam_target,      # sorteado (para el reporte)
            wavelength = lam_q,                  # cuantizado (el que se usa)
            n_cycles   = n,
            c_phase    = c_p,
            T          = lam_q / c_p,            # [s] período
            x_entry    = x_entry,
            amp        = amp,
            lat0       = lat0,
            sigma_y    = sigma_y,
            sigma_x    = sx_frac * lam_q,
            phase      = phase,
            t_inject   = T_INJECT_DAYS * 86400.0,
            t_ramp     = T_RAMP_DAYS   * 86400.0,
            W_integral = (T_INJECT_DAYS - T_RAMP_DAYS) * 86400.0,
        ))
        # Normalización exacta: max|u'| = amp  ->  C = amp / max|u'|_(C=1)
        ev_new = events[-1]
        ev_new['speed_max_unit'] = wave_speed_max(ev_new)
        ev_new['C'] = ev_new['amp'] / ev_new['speed_max_unit']
        t += spacing

    if verbose and rank == 0:
        print(f"\n{'='*80}")
        print(f"Catálogo de ondas: {len(events)} eventos  (λ cuantizada a Lx/n)")
        print(f"{'id':>3} {'nace(d)':>8} {'λ_sorteada':>11} {'n':>3} "
              f"{'λ_real':>9} {'cambio':>8} {'c(m/s)':>7} {'T(d)':>6} {'σx(km)':>7}")
        for ev in events:
            lt, lq = ev['wavelength_target'], ev['wavelength']
            print(f"{ev['event_id']:>3} {ev['t_birth']/86400:>8.1f} "
                  f"{lt/1e3:>9.0f}km {ev['n_cycles']:>3} {lq/1e3:>7.0f}km "
                  f"{(lq-lt)/lt*100:>+7.1f}% {ev['c_phase']:>7.1f} "
                  f"{ev['T']/86400:>6.2f} {ev['sigma_x']/1e3:>7.0f}")
        print(f"{'='*80}\n")

    return events


#---------------------------------------------------------------------------
# SECTION 4 — SIMULATION INITIALISATION
#
# A partir de aquí el dominio está repartido entre los ranks MPI:
# sim.oper.x y sim.oper.y contienen SOLO las coordenadas locales.
#---------------------------------------------------------------------------

WAVE_CATALOG = build_wave_catalog(period, Lx_deg * M_LON)
if rank == 0:
    print(f"Catálogo: {len(WAVE_CATALOG)} eventos de onda")

sim = Simul(params)
oper = sim.oper
if rank == 0:
    print("FFT backend =", oper.type_fft)

x = sim.oper.x
y = sim.oper.y

# ── Flujo medio uniforme U0 (modo k = 0) ────────────────────────────────
# ns2d solo evoluciona zeta; la inversión zeta -> (u, v) descarta el modo
# k = 0, así que el modelo representa u_bar(y) - <u_bar>_y. Como f no depende
# de x, el U0 uniforme se elimina exactamente con x_modelo = x_tierra - U0*t.
# Velocidad de tierra = u_modelo + U0. Las ondas forzadas se trasladan con
# x_shift = U0*t y el post-proceso suma U0.
# U0 se calcula en la malla GLOBAL de y (oper.y es local en cada rank).
_dy = (Ly_deg * M_LAT) / Ny
_dx = (Lx_deg * M_LON) / Nx
_y_global = np.arange(Ny) * _dy
U0: float = float(np.mean(Jet_Field(_y_global)))
if rank == 0:
    print(f"U0 (media meridional del jet, marco del modelo) = {U0:.3f} m/s")

# ── Condición inicial: vorticidad analítica del jet + ruido ────────────
ZETA_JET_TARGET = jet_vorticity(y)                       # (ny_local,)
ZETA_JET_2D = np.tile(ZETA_JET_TARGET[:, None], (1, len(x)))

# Ruido en u (sigma = NOISE_SIGMA): se genera en la malla global y cada rank
# toma sus filas/columnas locales -> independiente de nb_proc.
_noise_global = global_noise(Ny, Nx)
_iy = np.rint(np.asarray(y) / _dy).astype(int) % Ny
_ix = np.rint(np.asarray(x) / _dx).astype(int) % Nx
U_noise = _noise_global[np.ix_(_iy, _ix)]
del _noise_global
noise_fft = -1j * oper.KY * oper.fft2(U_noise)           # zeta = -du/dy

omega = oper.fft2(ZETA_JET_2D) + noise_fft
oper.dealiasing(omega)
sim.state.init_from_rotfft(omega)

DENOM = float(np.sum(ZETA_JET_TARGET**2))
if nb_proc > 1:
    DENOM = comm.allreduce(DENOM)

# ── Operadores espectrales para el forzamiento ─────────────────────────
K2 = oper.KX**2 + oper.KY**2

# Forzamiento estacionario del jet: F_jet = +(nu_2 K^2 + nu_4 K^4) zeta_jet.
# El jet zonal es solución estacionaria del sistema inviscido en el plano
# beta (J(psi_bar, zeta_bar) = 0, v_bar = 0); este término repone exactamente
# lo que quita la disipación. Decisión de modelado (documentada en logbook).
F_JET_FFT = (NU_2 * K2 + NU_4 * K2**2) * oper.fft2(ZETA_JET_2D)


# ─────────────────────────────────────────────────────────────────────────
# SECTION 5 — DIAGNOSTIC LOGGING
# ─────────────────────────────────────────────────────────────────────────

LOG_EVERY_S   = 600.0      # cadencia de registro de series temporales [s]
FLUSH_EVERY_N = 200        # filas en buffer antes de volcar a disco

_diag_rows  = []
_last_log_t = [-np.inf]    # lista de 1 elemento: mutable desde el closure
_diag_path  = [None]


def global_mean(field_local):
    """Media global de un campo distribuido en y (slab decomposition)."""
    s = float(field_local.sum())
    n = int(field_local.size)
    if nb_proc > 1:
        s = comm.allreduce(s)
        n = comm.allreduce(n)
    return s / n


def init_diagnostics(path_run):
    """Crea el CSV de series temporales con su encabezado. Solo rank 0."""
    if rank != 0:
        return
    _diag_path[0] = os.path.join(path_run, "jet_diagnostics.csv")
    with open(_diag_path[0], "w", newline="") as f:
        csv.writer(f).writerow([
            "t_days", "A_jet", "event_id", "n_active",
            "KE_zonal", "KE_eddy", "F_jet_rate",
        ])


def flush_diagnostics():
    """Vuelca el buffer de filas al CSV. Solo rank 0."""
    if rank != 0 or not _diag_rows:
        return
    with open(_diag_path[0], "a", newline="") as f:
        csv.writer(f).writerows(_diag_rows)
    _diag_rows.clear()


def split_kinetic_energy():
    """Separa la EC en flujo medio zonal vs eddies. Colectivo (todos los ranks)."""
    ux = sim.state.get_var('ux') + U0      # velocidad de tierra
    uy = sim.state.get_var('uy')
    ux_bar = ux.mean(axis=1, keepdims=True)
    uy_bar = uy.mean(axis=1, keepdims=True)
    ke_zon = 0.5 * global_mean(np.broadcast_to(ux_bar**2 + uy_bar**2, ux.shape))
    ke_edd = 0.5 * global_mean((ux - ux_bar)**2 + (uy - uy_bar)**2)
    return ke_zon, ke_edd


def write_run_path(path_run):
    """Escribe el directorio de la corrida en un archivo (RUN_PATH_FILE). Solo rank 0."""
    if rank != 0:
        return
    out_file = os.environ.get("RUN_PATH_FILE", "last_run_path.txt")
    abs_path = os.path.abspath(path_run)
    with open(out_file, "w") as f:
        f.write(abs_path + "\n")
    print(f"[rank 0] Directorio de la corrida escrito en {os.path.abspath(out_file)}: {abs_path}")


def write_config(path_run):
    """Vuelca las constantes propias del experimento a JSON. Solo rank 0."""
    if rank != 0:
        return
    cfg = {
        "VERSION": "V3",
        "WAVE_VORTICITY": "spectral: zeta' = -K^2 fft(psi'), periodic Gaussian in y",
        "ACTIVE_WAVES": ACTIVE_WAVES,
        "ACTIVE_JET_FORCING": ACTIVE_JET_FORCING,
        "JET_PARAMS": JET_PARAMS,
        "U0_frame_ms": U0,   # sumar a ux en post-proceso; x_tierra = x + U0*t
        "BETA": BETA,
        "NU_2": NU_2,
        "NU_4": NU_4,
        "NOISE_SIGMA": NOISE_SIGMA,
        "NOISE_SEED": NOISE_SEED,
        "TAPER_DEG": TAPER_DEG,
        "LAT_MIN": LAT_MIN,
        "PHI_REF": PHI_REF,
        "EVENT_SPACING_DAYS": EVENT_SPACING_DAYS,
        "T_INJECT_DAYS": T_INJECT_DAYS,
        "T_RAMP_DAYS": T_RAMP_DAYS,
        "WAVE_RANGES": WAVE_RANGES,
        "SIGMA_X_OVER_LAMBDA": SIGMA_X_OVER_LAMBDA,
        "CATALOG_SEED": CATALOG_SEED,
    }
    out = os.path.join(path_run, "config_experimento.json")
    with open(out, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"[rank 0] Config escrita en {out}")


# ─────────────────────────────────────────────────────────────────────────
# SECTION 6 — TIME-DEPENDENT FORCING
#
# FluidSim suma este forzamiento a la tendencia d(zeta)/dt, así que se entrega
# como TASA de inyección de vorticidad [s^-2], directamente en Fourier.
#
# Dos contribuciones:
#   1. Ondas del este: se suman las psi' de los eventos activos (cada una
#      normalizada por W_integral, de modo que la vorticidad total inyectada
#      por evento es la nominal) y se calcula zeta' = -K^2 psi'_fft.
#   2. Jet: F_jet = +(nu_2 K^2 + nu_4 K^4) zeta_jet, constante en el tiempo.
#
# El diagnóstico A(t) (proyección de zeta_bar sobre zeta_jet) se calcula aquí
# solo como registro; no actúa sobre el forzamiento.
# ─────────────────────────────────────────────────────────────────────────

if params.forcing.enable:
    forcing_maker = sim.forcing.forcing_maker

    def compute_forcing_fft_each_time(self):
        t_now = sim.time_stepping.t
        F_fft = np.zeros_like(F_JET_FFT)

        # --- Ondas del este activas (solo si ACTIVE_WAVES) ---
        event_id = -1
        n_active = 0
        if ACTIVE_WAVES:
            evs = active_events(t_now)
            n_active = len(evs)
            if n_active > 0:
                event_id = evs[0]['event_id']
                psi_total = np.zeros((len(y), len(x)))
                for ev in evs:
                    psi_ev = easterly_wave_psi(y, x, t_now, ev, x_shift=U0 * t_now)
                    psi_total = psi_total + psi_ev / ev['W_integral']
                F_fft = F_fft - K2 * oper.fft2(psi_total)     # zeta' = lap(psi')

        # --- Jet: forzamiento estacionario que equilibra la disipación ---
        if ACTIVE_JET_FORCING:
            F_fft = F_fft + F_JET_FFT

        oper.dealiasing(F_fft)

        # --- Registro de diagnósticos ---
        if t_now - _last_log_t[0] >= LOG_EVERY_S:
            _last_log_t[0] = t_now
            rot_now  = sim.oper.ifft2(sim.state.state_spect.get_var('rot_fft'))
            zeta_bar = rot_now.mean(axis=1)
            num = float(np.sum(zeta_bar * ZETA_JET_TARGET))
            if nb_proc > 1:
                num = comm.allreduce(num)
            A = num / DENOM
            F_rate = 0.0   # columna conservada por compatibilidad del CSV
            ke_z, ke_e = split_kinetic_energy()
            if rank == 0:
                _diag_rows.append([
                    round(t_now / 86400.0, 6), round(A, 8), event_id, n_active,
                    round(ke_z, 8), round(ke_e, 8), F_rate,
                ])
                if len(_diag_rows) >= FLUSH_EVERY_N:
                    flush_diagnostics()

        return {"rot_fft": F_fft}

    forcing_maker.monkeypatch_compute_forcing_fft_each_time(compute_forcing_fft_each_time)


# ─────────────────────────────────────────────────────────────
# SECTION 7 — RUN
# ─────────────────────────────────────────────────────────────
# Comprobación con el campo REAL del modelo (no con Jet_Field): ū + U0
_ubar_model = sim.state.get_var('ux').mean(axis=1) + U0
_umin, _umax = float(_ubar_model.min()), float(_ubar_model.max())
if nb_proc > 1:
    from mpi4py import MPI
    _umin = comm.allreduce(_umin, op=MPI.MIN)
    _umax = comm.allreduce(_umax, op=MPI.MAX)
_ue = Jet_Field(_y_global)
if rank == 0:
    print(f"Objetivo  ū (Jet_Field) min/max: {_ue.min():.2f} / {_ue.max():.2f} m/s")
    print(f"Modelo    ū + U0        min/max: {_umin:.2f} / {_umax:.2f} m/s "
          "(incluye ruido de 0.5 m/s promediado zonalmente)")

write_wave_catalog(sim.output.path_run)
init_diagnostics(sim.output.path_run)
write_run_path(sim.output.path_run)
write_config(sim.output.path_run)

sim.time_stepping.start()

flush_diagnostics()      # volcar lo que quede en buffer al terminar

if rank == 0:
    t_final = time.time()
    t_total = t_final - t_inicio
    print(f"Simulation time: {t_total/60:.2f} minutes")

if rank == 0:
    print(
        "\nTo display a video of this simulation, you can do:\n"
        f"cd {sim.output.path_run}; fluidsim-ipy-load"
        + """

# then in ipython (copy the line in the terminal):

sim.output.phys_fields.animate('rot', dt_frame_in_sec=0.1, dt_equations=0.1)
"""
    )
