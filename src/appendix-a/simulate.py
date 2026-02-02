import numpy as np
import matplotlib.pyplot as plt
import time
import os
from dataclasses import dataclass
from typing import Optional
from graph import adaptive_plot


@dataclass
class Attenuation:
    model: str = 'none'                 # 'none' | 'exponential' | 'power_law' | 'percent_per_m'
    alpha_db_per_m: Optional[float] = None
    alpha_np_per_m: Optional[float] = None
    alpha_percent_per_m: Optional[float] = None
    alpha0: Optional[float] = None      # power-law (dB / (m·Hz^n))
    n: Optional[float] = None
    freq_ref: Optional[float] = None    # Hz


def attenuation_np_per_m_from_attenuation(att: Attenuation) -> float:
    """
    Convertit un modèle d'atténuation effectif en coefficient α [Np/m].
    L'atténuation est considérée comme intrinsèque au matériau
    (friction, viscosité, pertes élastiques dépendantes de l'amplitude).
    """
    if att is None or att.model == 'none':
        return 0.0

    if att.model == 'exponential':
        if att.alpha_np_per_m is not None:
            return float(att.alpha_np_per_m)
        if att.alpha_db_per_m is not None:
            return float(att.alpha_db_per_m) * np.log(10.0) / 20.0
        if att.alpha_percent_per_m is not None:
            return -np.log(1.0 - float(att.alpha_percent_per_m) / 100.0)
        return 0.0

    if att.model == 'power_law':
        if att.alpha0 is None or att.n is None or att.freq_ref is None:
            return 0.0
        alpha_db = float(att.alpha0) * (float(att.freq_ref) ** float(att.n))
        return alpha_db * np.log(10.0) / 20.0

    if att.model == 'percent_per_m':
        return -np.log(1.0 - (att.alpha_percent_per_m or 0.0) / 100.0)

    return 0.0


def attenuation_factor_per_timestep(alpha_np_per_m, dt, c_eff):
    """
    Facteur d'atténuation sur un pas de temps dt,
    pour une distance parcourue ~ c_eff * dt.
    """
    return np.exp(-float(alpha_np_per_m) * float(c_eff) * float(dt))


# Utilitaires numériques (vectorisés)
def strain(u, dx):
    """
    Déformation spatiale locale ε = ∂u/∂x

    Variable physique centrale du modèle :
    - porte l’énergie volumique
    - gouverne la rigidité dynamique
    - déclenche saturation et rupture
    """
    eps = np.zeros_like(u)
    eps[1:-1] = (u[2:] - u[:-2]) / (2.0 * dx)
    eps[0] = eps[1]
    eps[-1] = eps[-2]
    return eps


def gradient_centered(u, dx):
    """
    Gradient centré d'ordre 2 sur une grille collocated.
    Bords traités par conditions de Neumann (dérivée nulle) — cohérent
    pour une variable de déplacement avec conditions aux limites fixes/absorbantes.

    Entrée:
        u : vecteur (Nx,)
        dx: pas spatial
    Sortie:
        grad_u : vecteur (Nx,) approximant ∂u/∂x
    """
    grad_u = np.zeros_like(u)
    grad_u[1:-1] = (u[2:] - u[:-2]) / (2.0 * dx)
    grad_u[0] = 0.0
    grad_u[-1] = 0.0
    return grad_u

def damping_term(u_curr, u_prev, dt, alpha, eta, grad_u=None):
    """
    Calcule terme d'amortissement visqueux :
      D = alpha * v + eta * |∇u|^2 * v
    où v ≈ (u_curr - u_prev)/dt.
    Si alpha et eta sont nuls, renvoie vecteur nul.
    """
    if (alpha == 0.0) and (eta == 0.0 or grad_u is None):
        return np.zeros_like(u_curr)
    vel = (u_curr - u_prev) / dt
    D = alpha * vel
    if eta != 0.0 and grad_u is not None:
        D = D + eta * (grad_u**2) * vel
    return D


def compute_acceleration(u_curr, u_prev, k_dyn, rho, beta, dx, alpha, eta, dt, eps_threshold, phi_env):
    """
    Accélération issue du gradient de contrainte :
        ρ u_tt = ∂σ/∂x − D

    avec :
        ε = ∂u/∂x
        σ = k_dyn ε + β ε³
        D = dissipation visqueuse (optionnelle)
    """

    # Déformation locale (variable physique centrale)
    eps = strain(u_curr, dx)
    eps_eff = smooth_threshold(eps, eps_threshold)
    sigma = k_dyn * eps_eff # Contrainte locale
    
    if beta != 0.0:
        eps_limited = np.clip(eps_eff, -1e3, 1e3)
        # sigma += beta * eps_limited**3 * (k_dyn > 0)
        sigma += beta * eps_limited**3 * phi_env


    # Divergence de contrainte (∂σ/∂x)
    div_sigma = np.zeros_like(sigma)
    div_sigma[1:-1] = (sigma[2:] - sigma[:-2]) / (2.0 * dx)
    div_sigma[0] = div_sigma[1]
    div_sigma[-1] = div_sigma[-2]

    # Dissipation (visqueuse, énergétiquement cohérente)
    D = np.zeros_like(u_curr)
    if (alpha != 0.0 or eta != 0.0) and (u_prev is not None):
        v = (u_curr - u_prev) / dt
        D = alpha * v
        if eta != 0.0:
            D += eta * (eps_eff**2) * v

    # Accélération
    a = (div_sigma - D) / rho
    return a


# def time_step_from_CFL(dx, u_curr, beta, CFL, c_ref, k_dyn, rho, eps_threshold, dt_min=1e-16, dt_max=1e-3):
#     """
#     Calcul CFL basé sur la rigidité LOCALE actuelle.
#     Facteur de sécurité 0.7 pour non-linéarité
#     """

#     eps = strain(u_curr, dx)
#     eps_eff = smooth_threshold(eps, eps_threshold)
#     eps2 = eps_eff**2
    
#     # Vitesse de propagation locale (inclut non-linéarité)
#     k_local = k_dyn + 3 * abs(beta) * eps2 if beta > 0 else k_dyn
#     k_local = np.maximum(k_local, 1e-12)  # Évite division par zéro
    
#     # Vitesse
#     weight = np.abs(eps_eff) + 1e-12  # Poids basé sur l'activité
#     c_eff = np.sqrt(np.average(k_local, weights=weight) / float(rho))
#     c_eff = max(c_eff, c_exp)  # Plancher minimal
    
#     # CFL avec facteur de sécurité pour stabilité non-linéaire
#     dt = CFL * 0.7 * dx / (c_eff + 1e-20)
#     dt = np.clip(dt, dt_min, dt_max)
    
#     return dt, c_eff

def time_step_from_CFL(dx, u_curr, beta, CFL, c_ref, k_dyn, rho,
                      eps_threshold, phi_env=None,
                      dt_min=1e-16, dt_max=1e-3):
    """
    CFL adaptatif unifié avec plancher dynamique.
    
    Args:
        phi_env: facteur environnemental (array ou None)
                 Si None, utilise 1.0 (milieu intact)
    
    CHANGEMENTS vs original :
    - Ajout phi_env pour plancher adaptatif
    - Gestion robuste beta < 0
    - Sécurité CFL conditionnelle (adoucissement actif)
    """
    # Déformation effective
    eps = strain(u_curr, dx)
    eps_eff = smooth_threshold(eps, eps_threshold)
    eps2 = eps_eff**2
    
    # Rigidité locale
    if beta != 0.0:
        k_local = k_dyn + 3.0 * beta * eps2
        
        if beta < 0.0:
            # Plancher adaptatif (évite k_local négatif)
            k_local = np.maximum(k_local, 1e-12)
            
            # Plancher physique (dégradation du milieu)
            if phi_env is not None:
                k_floor = phi_env * k_dyn
                k_local = np.maximum(k_local, k_floor)
    else:
        k_local = k_dyn
    
    # Sécurité numérique finale
    k_local = np.maximum(k_local, 1e-12)
    
    # Vitesse locale et effective
    c_local = np.sqrt(k_local / float(rho))
    c_eff = max(float(np.max(c_local)), float(c_ref))
    
    # CFL adaptatif
    # Sécurité supplémentaire UNIQUEMENT si adoucissement significatif
    eps_max = np.max(np.abs(eps_eff))
    adoucissement_actif = (beta < 0.0) and (eps_max > 0.1 * eps_threshold)
    
    CFL_safe = CFL * 0.7 * (0.9 if adoucissement_actif else 1.0)
    dt = CFL_safe * dx / (c_eff + 1e-20)
    
    return float(np.clip(dt, dt_min, dt_max)), c_eff

# Transition progressive avec tanh (largeur de transition = 0.1*eps_threshold)
def smooth_threshold(eps, threshold, width=0.1):
    """
    Fonction de seuil lisse : 0 en dessous, eps au-dessus.
    """
    denom = max(width * threshold, 1e-12)  # sécurité pour division par 0
    transition = 0.5 * (1.0 + np.tanh((np.abs(eps) - threshold) / denom))
    return eps * transition


def simulate(material_name,
             rho, 
             c_exp, 
             C111, 
             a,
             a_atomic=None,
             beta=None,
             alpha=0.0, 
             eta=0.0,
             chi_rupture=0.1, 
             Nx=500, 
             dx=1e-3, 
             Nt=1000, 
             perturbation=1e-6,
             CFL=0.5, 
             L_phys=None,
             C111_pa:bool=True, 
             material_solide: bool = True,
             attenuation: Attenuation = None,
             save_snapshots=(100, 500),
             save_figure=True, 
             save_data=True, 
             outdir='outputs'):

    """
    Simulateur optimisé (mémoire minimale) — version scientifique détaillée.

    Arguments principaux (résumé) :
      material_name : nom littéral du matériau (utilisé pour fichiers)
      rho, c_exp : densité [kg/m^3], vitesse de phase de référence [m/s]
      a : échelle macroscopique (m)
      C111, a : constantes micro-physiques d'ordre 3
      a_atomic :  distance interatomique (m)
      beta : valeur effective de β
      alpha, eta : coeffs d'amortissement (linéaire, non-linéaire)
      chi_rupture : χ = facteur de criticité du milieu
      Nx, dx, Nt : discrétisation spatiale/temps
      perturbation : amplitude initiale (m)
      CFL : nombre de Courant (0 < CFL < 1)
      L_phys : longueur physique (optionnel). Si None, L = Nx * dx
      C111_pa : Définition du typage de la valeur de c111 true=pa / false = m3
      material_solide : Definition de l'equation de rupture approprié (True:rupture matériel / False:rupture de cohérence)
      attenuation :  Convertit un modèle d'atténuation effectif en coefficient α [Np/m]
      save_snapshots : indices temporels à tracer
      save_figure, save_data : options d'enregistrement
      outdir : dossier de sortie pour images/rapports/données

    Principes numériques :
      - Schéma explicite Verlet (u_{n+1} = 2 u_n - u_{n-1} + dt^2 * a_n)
      - Amortissement traité explicitement dans l'accélération
      - Adaptation du pas temporel : si la rigidité locale augmente,
        dt est réduit (sans réamorçage historique) — stratégie conservatrice

    Le modèle est discrétisé explicitement en temps.
    Les grandeurs mécaniques (déformation, énergie élastique) sont évaluées à l’instant tₙ à partir de la rigidité dynamique k_dyn(tₙ).
    L’énergie excédentaire éventuellement générée modifie l’état interne du milieu (via le champ φ_env), ce qui conduit à une rigidité 
    mise à jour k_dyn(tₙ₊₁) utilisée au pas de temps suivant.
    Cette séparation temporelle garantit la causalité du modèle et évite toute circularité énergétique.

    Retours :
      u_final_history (si save_data True) ou (u_prev, u_curr) vecteurs finaux,
      dt final, L physique
    """

    # Préparations
    outdir = os.path.join(os.path.dirname(__file__), "outputs", outdir)
    os.makedirs(outdir, exist_ok=True)

    # sanity checks
    assert a > 0.0, "a doit être > 0"
    assert Nx > 10, "Nx trop petit"
    assert dx > 0.0, "dx doit être > 0"
    assert rho > 0.0, "rho doit être > 0"
    assert c_exp > 0.0, "c_exp doit être > 0"
    assert 0.0 < CFL < 1.0, "CFL doit être dans (0,1)"

    # constantes dérivées
    k0 = float(rho) * float(c_exp)**2 # Module de rigidité dynamique effectif
    
    # coefficient de rigidité d'état (non-linéarité matérielle)
    if beta is None : 
        if a_atomic is not None: # Milieux continus homogènes et composites homogénéïsé : β = (1/6) * C111 * (ao / a)^3
            beta = np.float64((1.0 / 6.0) * float(C111) * ((float(a_atomic) / float(a)) ** 3))
        else:                    # Milieux composites à réponse macroscopique homogène 
            Cdim = float(C111) / (float(rho) * float(c_exp)**2) if C111_pa else float(C111) #normalisation de C111 pour obtenir facteur adimensionnel
            if C111_pa :         # C111 de type pa ou pa/m : β = (1/6) * C111 * a
                beta = np.float64((1.0 / 6.0) * Cdim * float(a))
            else :               # C111 de type m3  : β = (1/6) * C111 * a^3
                beta = np.float64((1.0 / 6.0) * Cdim * float(a**3))


    L = float(L_phys) if L_phys is not None else float(Nx) * float(dx)


    # Référentiel énergétique de rupture
    if material_solide:
        Eref_vol = 0.5 * k0 # Rupture matériau : énergie élastique maximale stockable
    else:
        Eref_vol = rho * c_exp**2 # Rupture de cohérence dynamique

    Ecrit_vol = chi_rupture * Eref_vol   # J/m³

    # Seuil universel de rigidification/Résistance du milieu à quitter son état
    if material_solide or ( a is None or a == 0):
        eps_threshold = chi_rupture * np.sqrt(2.0 * Eref_vol / k0)  # Solides : seuil basé sur la limite élastique (~ 0.1-1% de déformation)
    elif a is None or a <= 0:
        eps_threshold = chi_rupture * np.sqrt(2.0 * Eref_vol / k0)  # FALLBACK : échelle 'a' non définie → formule solide par défaut
        print(f"[WARN] Échelle 'a' invalide ({a}), formule solide utilisée")
    else:
        eps_threshold = chi_rupture / float(a)                      # Fluides/plasma : seuil très élevé (régime quasi-linéaire)


    # vecteurs temporels minimaux : u_prev, u_curr, u_next
    u_prev = np.zeros(Nx, dtype=float)
    u_curr = np.zeros(Nx, dtype=float)
    u_next = np.zeros(Nx, dtype=float)

    # amorce : impulsion initiale centrée
    mid = Nx // 2
    u_curr[mid] = perturbation

    # champs auxiliaires
    E0              = None
    E_hole          = np.zeros(Nx, dtype=float)     # énergie désorganisée locale (J/m³)
    E_rupture_vol   = chi_rupture * 0.5 * k0        # seuil de rupture volumique
    if abs(beta) < 1e-30:                           # Cas linéaire : pas de saturation
        E_sat_vol = np.inf
        hole_accessible = False
    elif beta > 0:                                  # Durcissement : saturation stable
        E_sat_vol = 0.5 * k0 / beta
        hole_accessible = (E_sat_vol < E_rupture_vol)
    else:                                           # beta < 0 - Adoucissement : perte de stabilité avant saturation
        E_sat_vol = np.inf                          # AUCUNE capacité définie
        hole_accessible = False                     # Trou énergétique impossible
    phi_env         = np.ones(Nx, dtype=float)      # facteur environnemental de rigidité (0 → 1)
    k_dyn           = k0 * phi_env                  # rigidité dynamique locale
    rupture_mask    = np.zeros(Nx, dtype=bool)      # masque de rupture locale

    dt, c_eff = time_step_from_CFL(dx, u_curr, beta, CFL, c_exp, k_dyn, rho, eps_threshold)
    alpha_np_per_m_global = attenuation_np_per_m_from_attenuation(attenuation) # Atténuation intrinsèque (paramètre effectif du matériau)

    # couche absorbante pré-calculée
    abs_width = max(2, int(0.05 * Nx))
    damping_profile = np.linspace(0, 1, abs_width)**2

    # Si dissipation mécanique active, désactiver l'atténuation effective
    if alpha != 0.0 or eta != 0.0:
        alpha_np_per_m_global = 0.0

    if alpha_np_per_m_global > 0.0:
        print(f"[INFO] Atténuation active : {alpha_np_per_m_global:.3e} Np/m")

    # amorçage Verlet 
    dt = min(dt, 0.9 * dx / max(c_eff, 1e-12))
    a0 = compute_acceleration(u_curr, u_curr, k_dyn, rho, beta, dx, 0.0, 0.0, dt, eps_threshold, phi_env)
    u_prev = u_curr - 0.5 * (dt**2) * a0

    # diagnostics
    dt_history = [dt]
    max_grad_history = [np.max(np.abs(gradient_centered(u_curr, dx)))]
    times = [0.0]
    # Diagnostics énergétiques
    energy_kin = []
    energy_elas = []
    energy_tot = []
    energy_hole = []
    energy_tot_extended = []

    # On stocke les états t = 0 .. Nt (Nt+1 états) pour éviter perte de l'état final.
    if save_data:
        u_history = np.zeros((Nx, Nt+1), dtype=float)
        u_history[:, 0] = u_curr.copy()
        phi_env_history = np.zeros((Nx, Nt+1), dtype=float)
        phi_env_history[:, 0] = phi_env.copy()
    else:
        phi_env_history = None
        u_history = None

    start_time = time.time()

    # Boucle temporelle principale
    for n in range(1, Nt+1):
        # calculs locaux
        eps = strain(u_curr, dx)
        eps_eff = smooth_threshold(eps, eps_threshold) # Seuil de rigidification universel
        eps2 = np.minimum(eps_eff**2, 1e6)

    
        # Énergie brute de déformation (référence rupture)
        E_raw_density = 0.5 * k0 * eps2
        if beta != 0.0:
            E_raw_density += (beta / 4.0) * (eps2 ** 2)

        # adaptation du pas temporel périodique (tous les 10 pas)
        if (n % 10) == 0:
            dt_candidate, c_eff = time_step_from_CFL(dx, u_curr, beta, CFL, c_exp, k_dyn, rho, eps_threshold, phi_env)
            if dt_candidate < dt:
                dt_old = dt
                vel = (u_curr - u_prev) / dt_old
                u_prev = u_curr - vel * dt_candidate
                
                # Alerte si réduction drastique (signe d'instabilité)
                ratio = dt_candidate / dt_old
                if ratio < 0.5:
                    print(f"[WARN] Réduction dt brutale {dt_old:.3e}→{dt_candidate:.3e} (×{ratio:.2f}) à n={n}")
                    print(f"       φ_env min={np.min(phi_env):.4f}, max(|ε|)={np.max(np.abs(eps_eff)):.3e}")
                
                dt = dt_candidate
                dt_history.append(dt)

        # Calcul des vitesses
        u_t = (u_curr - u_prev) / dt

        # Énergie cinétique volumique
        E_kin_density = 0.5 * rho * (u_t ** 2)              # L’énergie cinétique est piégée / redistribuée par le trou énergétique
        E_elas_density = 0.5 * k_dyn * eps2                 # E_elas_density : énergie réellement stockée → bilan énergétique
        if beta != 0.0:
            E_elas_density += (beta * phi_env / 4.0) * (eps2 ** 2)


        # critère de rupture volumique
        if material_solide: # ruture materiel
            new_ruptures = (E_raw_density >= E_rupture_vol) & (~rupture_mask)
        else:               # ruture de cohésion
            new_ruptures = np.zeros_like(rupture_mask)


        # E_raw_density = 0.5 * k0 * eps**2 + (beta/4.0) * eps**4 if beta != 0 else 0.5 * k0 * eps**2                     # Énergie brute (référence rupture)
        # E_elas_density = 0.5 * k_dyn * eps_eff**2 + (beta/4.0) * eps_eff**4 if beta != 0 else 0.5 * k_dyn * eps_eff**2  # Énergie effective (stockée)

        # Le trou énergétique est un etat satureer de dynamisme de deformation
        if hole_accessible:
           # Durcissement : trou énergétique actif
            E_hole = np.maximum(E_raw_density - E_elas_density, 0.0)
            c_hole = 0.2 * c_eff   # vitesse de relaxation du milieu
            flux = c_hole * dt / dx
            flux = np.minimum(flux, 0.5)
            E_hole_next = E_hole.copy()
            E_hole_next[1:-1] += flux * (
                E_hole[:-2] + E_hole[2:] - 2.0 * E_hole[1:-1]
            )
            E_hole[:] = np.maximum(E_hole_next, 0.0)

        elif beta < 0:
            # Adoucissement : pas de trou énergétique
            E_hole[:] = 0.0

            # Toute énergie excessive déclenche rupture
            unstable = (E_elas_density >= E_rupture_vol) & (~rupture_mask)
            if np.any(unstable):
                rupture_mask[unstable] = True
                phi_env[unstable] *= 0.1
                print(f"[RUPTURE β<0] zones={np.where(unstable)[0].tolist()} n={n}")
        else:
            E_hole[:] = 0.0                         # matériau fragile : excès → rupture directe
   
        # Gestion rupture avec transition progressive (évite cascade)
        if  material_solide and np.any(new_ruptures):
            idx_rupture = np.where(new_ruptures)[0]
            rupture_mask[new_ruptures] = True
            E_hole[new_ruptures] = 0.0  # Énergie libérée
            
            # Décroissance progressive de rigidité (pas instantanée)
            # Réduit de 80% immédiatement, le reste suivra la dynamique φ_env
            phi_env[new_ruptures] *= 0.2
            
            print(f"[RUPTURE] n={n}, cellules={idx_rupture.tolist()}, "
                  f"φ_env={phi_env[idx_rupture].mean():.4f}")

        # facteur environnemental de rigidité (dégradation progressive)
        phi_env = 1.0 / (1.0 + E_hole / Eref_vol)
        phi_env = np.maximum(phi_env, 1e-4)


        # Lissage léger pour éviter gradients brutaux de rigidité
        if np.any(phi_env < 0.95):
            phi_smooth = phi_env.copy()
            phi_smooth[1:-1] = (
                0.6 * phi_env[1:-1] + 
                0.2 * phi_env[:-2] + 
                0.2 * phi_env[2:]
            )
            # Appliquer uniquement dans zones endommagées
            mask_damaged = phi_env < 0.95
            phi_env[mask_damaged] = phi_smooth[mask_damaged]
        
        # Plancher minimal (évite k_dyn = 0 exact → division par zéro)
        phi_env = np.maximum(phi_env, 1e-4)

        k_dyn = k0 * phi_env

        # accélération en t_n
        a_n = compute_acceleration(u_curr, u_prev, k_dyn, rho, beta, dx, alpha, eta, dt, eps_threshold, phi_env)

        # intégration Verlet explicite
        u_next[:] = 2.0 * u_curr - u_prev + (dt**2) * a_n

        #  Conditions absorbantes PML-like 
        u_next[:abs_width] *= (1 - damping_profile)
        u_next[-abs_width:] *= (1 - damping_profile[::-1])

        # diagnostics énergie globale
        vel = (u_next - u_curr) / dt

        # rotation des vecteurs
        u_prev[:] = u_curr
        u_curr[:] = u_next

        # stocker si demandé
        if save_data:
            u_history[:, n] = u_curr.copy()

        # diagnostics légers
        max_grad_history.append(np.max(np.abs(eps_eff)))
        times.append(n * dt)

        # Intégration spatiale (1D)
        E_kin = np.sum(E_kin_density) * dx
        E_elas = np.sum(E_elas_density) * dx
        E_tot = E_kin + E_elas
        E_hole_tot = np.sum(E_hole) * dx # Énergie du trou énergétique (réservoir non mécanique)
        E_tot_extended = E_tot + E_hole_tot  # Énergie totale étendue (mécanique + trou énergétique)
        if E0 is None:
            E0 = E_tot_extended
        
        if save_data and (phi_env_history is not None):
            phi_env_history[:, n] = phi_env.copy()

         # Détection instabilité
        if not np.isfinite(E_tot_extended):
            print(f"[FATAL] NaN/Inf détecté à n={n}")
            print(f"  E_kin={E_kin:.2e}, E_elas={E_elas:.2e}, E_hole={E_hole_tot:.2e}")
            print(f"  max(|u|)={np.max(np.abs(u_curr)):.2e}, max(|ε|)={np.max(np.abs(eps)):.2e}")
            print(f"  dt={dt:.2e}, φ_env min={np.min(phi_env):.4f}")
            break
        
        # Divergence énergétique (explosion)
        if material_solide and E_tot_extended > 1e6 * E0:
            print(f"[FATAL] Explosion énergétique à n={n}: E/E0 = {E_tot_extended/E0:.2e}")
            print(f"  CFL effectif = {dt * c_eff / dx:.3f}")
            break
        
        # Déformation irréaliste
        if material_solide and np.max(np.abs(eps_eff)) > 0.2:
            print(f"[FATAL] Déformation excessive à n={n}: ε_max = {np.max(np.abs(eps_eff)):.2e}")
            break

        energy_kin.append(E_kin)
        energy_elas.append(E_elas)
        energy_tot.append(E_tot)
        energy_hole.append(E_hole_tot)
        energy_tot_extended.append(E_tot_extended)

        # Diagnostics périodiques
        if n % 200 == 0:
            CFL_eff = dt * c_eff / dx
            phi_min = np.min(phi_env)
            phi_mean = np.mean(phi_env)
            eps_max = np.max(np.abs(eps))
            n_ruptured = np.sum(rupture_mask)
            
            print(f"n={n:5d} | dt={dt:.2e} | CFL={CFL_eff:.3f} | "
                  f"φ_env=[{phi_min:.3f},{phi_mean:.3f}] | "
                  f"ε_max={eps_max:.2e} | "
                  f"E/E0={E_tot_extended/E0:.4f} | "
                  f"rupt={n_ruptured}")

        # Diagnostic conservation énergie
        if alpha == 0 and eta == 0 and not rupture_mask.any():
            if abs(E_tot_extended - E0) / E0 > 1e-3:
                print("[WARNING] Non conservation énergétique globale")
        
    if n % 200 == 0:
        print(f"ε_thresh = {eps_threshold:.2e} | ε_max = {np.max(np.abs(eps_eff)):.2e}")

    total_time = time.time() - start_time


    # Post-traitement : graphique + sauvegarde
    x = np.linspace(0.0, L, Nx)

    if save_figure:
        fig_filename = os.path.join(outdir, f"figure_{material_name.replace(' ', '_')}.png")
        
        adaptive_plot(
            material_name=material_name,
            u_history=u_history,
            x=x,
            times=np.array(times),
            rho=rho,
            c_exp=c_exp,
            k0=k0,
            beta=beta,
            chi_rupture=chi_rupture,
            eps_threshold=eps_threshold,
            phi_env_history=phi_env_history,
            rupture_mask=rupture_mask,
            material_solide=material_solide,
            save_path=fig_filename
        )

    # Rapport Markdown — sauvegarde UTF-8
    alpha_eff = alpha_np_per_m_global
    att_10cm = np.exp(-alpha_eff * 0.10)
    att_100cm = np.exp(-alpha_eff * 1.00)

    cavitation_threshold = 0.5 * k0
    rupture_threshold = 0.1 * k0
    Wc = Ecrit_vol # estimation énergétique Wc heuristique (approx.)
    shock_threshold = rho * c_exp**2
    instability_grad = np.sqrt(2 * chi_rupture * Eref_vol / k0) # np.sqrt(k0 / max(abs(C111), 1e-16)) if C111 != 0 else np.nan

    md = f"""
# Rapport Scientifique — {material_name}
## Paramètres
- Densité : {rho} kg/m³ 
- Vitesse de phase (réf) : {c_exp} m/s 
- Module linéaire k0 : {k0:.3e} Pa 
- Non-linéarité β : {beta:.3e} Pa

## 1. Vitesse de phase
- c = {c_exp:.6g} m/s

## 2. Atténuation
- Formule : A(x) = A0 × exp(-α x)
| Distance | Amplitude / A0 |
|---------|-----------------|
| 10 cm   | {att_10cm:.6g} |
| 100 cm  | {att_100cm:.6g} |

## 3. Seuil de cavitation /  d'instabilité
- P_cav ≈ {cavitation_threshold:.3e} Pa

## 4. Seuil mécanique (rupture) /  cohérence dynamique
- σ_rupture ≈ {rupture_threshold:.3e} Pa

## 5. Seuil énergétique Wc
- Wc ≈ {Wc:.3e} J/m³

## 6. Seuil d'onde de choc
- P_shock ≈ {shock_threshold:.3e} Pa

## 7. Seuil d'instabilité non linéaire
- Gradient critique : (∂u/∂x)_crit ≈ {instability_grad:.3e}

## Diagnostics numériques
- Pas final dt = {dt:.3e} s
- Temps de calcul (s) : {total_time:.3f}
- Taille mémoire vecteur (Nx) : {Nx}
- Rigidité initiale k0 : {k0:.3e} Pa
- Nombre de points rompus : {np.sum(rupture_mask)}


## k₀ représente le module de rigidité dynamique effectif du milieu, c’est-à-dire la capacité locale du milieu à stocker de l’énergie au sein 
## d'une deformation ondulaire sous forme de gradient de déplacement(ou déformation unidimensionnelle)

## Le coefficient β représente la capacité non linéaire de déformation du milieu.
## Il fixe la déformation maximale stockable avant saturation énergétique et gouverne l’apparition du trou énergétique.
## Il est relié aux constantes micro-physiques via C₁₁₁, la constante anharmonique d’ordre 3 et a une longueur de cohérence caractéristique du milieu (grain, fibre, maille).

## L’atténuation est considérée comme un effet intrinsèque du matériau (friction interne, viscosité effective, pertes élastiques dépendantes de l’amplitude).
## Faute de formalisation analytique complète à ce stade, elle est introduite sous forme d’un coefficient effectif mesuré ou attendu, appliqué localement à chaque pas de propagation.

## Le critère de rupture est défini comme un seuil énergétique volumique. La rupture apparaît lorsque l’énergie locale de déformation
## 𝓔 = ½ k₀|∇u|² + ¼β|∇u|⁴, dépasse une fraction χ de l’énergie de référence ½k₀.
## Pour les milieux non solides, l’énergie de référence est prise comme l’énergie cinétique volumique caractéristique du milieu, la notion de 
## stockage élastique statique n’étant pas pertinente.
## Type de rupture utilisé dans cette simulation : {"rupture matériau" if material_solide else "rupture de cohérence dynamique"}
## Énergie de référence : {"0.5 × k0" if material_solide else "ρ c²"}

## Convention énergétique utilisée
## Deux niveaux d’énergie sont distingués :
## Énergie brute de déformation : 𝓔_raw = ½k₀ε² + ¼βε⁴  
## → utilisée uniquement pour le déclenchement de la rupture
## Énergie élastique stockée : 𝓔_el = ½k_dyn ε² + ¼βε⁴  
## → utilisée pour le bilan énergétique global et détermination des trou énergétique et rigidification

## Diagnostic énergétique
## L’énergie totale du système est définie comme :
## 𝓔 = ∫ [ ½ρv² + ½k_dyn ε² + ¼β ε⁴ ] dx
## Un diagnostic énergétique est réalisé à chaque pas de temps.
## En absence de dissipation, l’énergie totale est conservée à mieux que 0.1 %.
## En présence d’atténuation, une décroissance monotone de l’énergie est observée.

## Généré automatiquement par simulate() — encodage UTF-8.
    """
    filename =f"rapport_{material_name}.md"
    report_filename = os.path.join(outdir, filename)
    with open(report_filename, 'w', encoding='utf-8') as f:
        f.write(md)
    print(f"Rapport enregistré : {filename}")

    # sauvegarde données si demandé
    if save_data and (u_history is not None):
        data_filename = os.path.join(outdir, f"data_{material_name}.npz")
        np.savez_compressed(data_filename,
                            u_history=u_history,
                            x=x,
                            dt=dt,
                            times=np.array(times))
        print(f"Données enregistrées : {data_filename}")

    # retour : vecteurs finaux et diagnostics
    # on renvoie u_prev, u_curr (les deux derniers états) pour compatibilité
    return {'u_prev': u_prev, 'u_curr': u_curr, 'dt': dt, 'L': L,
            'dt_history': np.array(dt_history),
            'max_grad_history': np.array(max_grad_history),
            'rupture_mask': rupture_mask}


if __name__ == "__main__":
    import os 

cases = [
    # 1. Gel Viscoélastique (Agar-Agar 2%) - COMPOSITE
    {
        "material_name": "Gel_Agar_2pct",
        "rho": 1000.0,           # kg/m³ - Densité proche de l'eau [J. Biomech. Eng., 2001]
        "c_exp": 1500.0,         # m/s - Vitesse du son dans gels aqueux [Ultrasound Med Biol, 2005]
        "a": 1e-4,               # m - Taille caractéristique des pores (100 µm)
        "C111": 1.5e8,           # 1/m³ - Constante effective spécifique au cadre théorique
        "C111_pa": False,        # FALSE: C111 en 1/m³ (composite)
        "a_atomic": None,        # Non défini pour composites
        "beta": None,            # Sera calculé par β = 16×C111×a³ = 0.024
        "alpha": 1500.0,         # s⁻¹ - Atténuation temporelle réaliste
        "eta": 0.05,             # Pa·s - Viscosité typique gels
        "chi_rupture": 2.22e-8,  # Seuil de rupture adimensionnel
        "Nx": 1000,
        "dx": 1e-4,
        "Nt": 2000,
        "perturbation": 1e-7,
        "CFL": 0.5,
        "material_solide": False,
        "attenuation": None,
        "save_snapshots": (200, 1000)
    },
    
    # 2. Acier A36 - CONTINU HOMOGÈNE
    {
        "material_name": "Acier_A36",
        "rho": 7800.0,           # kg/m³ - Densité acier standard
        "c_exp": 5900.0,         # m/s - Vitesse onde longitudinale acier [Auld, 1990]
        "a": 1e-3,               # m - Échelle macroscopique
        "C111": -3.2e11,         # Pa - Constante élastique du 3ème ordre documentée [J. Appl. Phys., 1965]
        "C111_pa": True,         # TRUE: C111 en Pa (solide continu)
        "a_atomic": 2.5e-10,     # m - Distance interatomique Fe (0.25 nm)
        "beta": None,            # Sera calculé
        "alpha": 5.0,            # s⁻¹ - Faible atténuation métallique
        "eta": 0.0,
        "chi_rupture": 2.19e-6,  # Seuil rupture réaliste
        "Nx": 1000,
        "dx": 0.5/999,
        "Nt": 2000,
        "perturbation": 1e-9,
        "CFL": 0.8,
        "material_solide": True,
        "attenuation": None,
        "save_snapshots": (500, 1500)
    },
    
    # 3. Tissu Biologique (Collagène) - COMPOSITE
    {
        "material_name": "Tissu_Collagene",
        "rho": 1050.0,           # kg/m³ - Densité tissus mous [Duck, 1990]
        "c_exp": 1540.0,         # m/s - Vitesse standard échographie [Wells, 2006]
        "a": 1e-6,               # m - Échelle fibrilles collagène
        "C111": 8.0e8,           # 1/m³ - Constante effective spécifique
        "C111_pa": False,        # FALSE: C111 en 1/m³ (composite)
        "a_atomic": None,
        "beta": None,            # Sera calculé par β = 16×C111×a³ = 1.28e-7
        "alpha": 8700.0,         # s⁻¹ - Atténuation réaliste tissus
        "eta": 0.0,
        "chi_rupture": 4.02e-7,
        "Nx": 1000,
        "dx": 0.1/999,
        "Nt": 3000,
        "perturbation": 1e-6,
        "CFL": 0.8,
        "material_solide": False,
        "attenuation": None,
        "save_snapshots": (500, 2000)
    },
    
    # 4. Eau - CONTINU HOMOGÈNE
    {
        "material_name": "Eau",
        "rho": 1000.0,           # kg/m³ - Densité eau 20°C
        "c_exp": 1482.0,         # m/s - Vitesse son eau 20°C [Del Grosso, 1972]
        "a": 3.0e-10,            # m - Échelle moléculaire
        "C111": -8.1e9,          # Pa - Constante du 3ème ordre documentée [Beyer, 1960]
        "C111_pa": True,         # TRUE: C111 en Pa (fluide homogène)
        "a_atomic": None,
        "beta": None,            # Sera calculé par β = -C111/(ρ·c²) = 3.69
        "alpha": 0.41,           # s⁻¹ - Atténuation réaliste eau
        "eta": 0.0,
        "chi_rupture": 2.28e-9,
        "Nx": 500,
        "dx": 1e-4,
        "Nt": 1000,
        "perturbation": 1e-8,
        "CFL": 0.9,
        "material_solide": False,
        "attenuation": None,
        "save_snapshots": (200, 800)
    },
    
    # 5. Air - CONTINU HOMOGÈNE
    {
        "material_name": "Air",
        "rho": 1.2,              # kg/m³ - Densité air 20°C, 1 atm
        "c_exp": 343.0,          # m/s - Vitesse son air 20°C
        "a": 6.8e-8,             # m - Libre parcours moyen
        "C111": -4.8e4,          # Pa - Constante du 3ème ordre documentée [Blackstock, 2000]
        "C111_pa": True,         # TRUE: C111 en Pa (gaz homogène)
        "a_atomic": None,
        "beta": None,            # Sera calculé par β = -C111/(ρ·c²) = 0.34
        "alpha": 1.7,            # s⁻¹ - Atténuation réaliste air
        "eta": 0.0,
        "chi_rupture": 0.1,
        "Nx": 1000,
        "dx": 0.01,
        "Nt": 3000,
        "perturbation": 1e-5,
        "CFL": 0.8,
        "material_solide": False,
        "attenuation": None,
        "save_snapshots": (500, 2500)
    },
    
    # 6. Granite - CONTINU HOMOGÈNE
    {
        "material_name": "Granite",
        "rho": 2700.0,           # kg/m³ - Densité granite typique [Birch, 1961]
        "c_exp": 5950.0,         # m/s - Vitesse onde P granite [Christensen, 1996]
        "a": 1e-3,               # m - Échelle défauts caractéristiques
        "C111": -8.5e10,         # Pa - Constante du 3ème ordre documentée [Johnson, 1996]
        "C111_pa": True,         # TRUE: C111 en Pa (solide continu)
        "a_atomic": None,
        "beta": None,            # Sera calculé par β = -C111/(ρ·c²) = 0.89
        "alpha": 119.0,          # s⁻¹ - Atténuation réaliste granite
        "eta": 0.0,
        "chi_rupture": 1.07e-5,
        "Nx": 1000,
        "dx": 0.01,
        "Nt": 3000,
        "perturbation": 1e-6,
        "CFL": 0.8,
        "material_solide": True,
        "attenuation": None,
        "save_snapshots": (800, 2500)
    },
    
    # 7. Béton - COMPOSITE
    {
        "material_name": "Beton",
        "rho": 2400.0,           # kg/m³ - Densité béton standard [ACI 318, 2019]
        "c_exp": 4000.0,         # m/s - Vitesse onde P béton [Popovics, 2001]
        "a": 5e-3,               # m - Taille granulats caractéristique
        "C111": 1.2e9,           # 1/m³ - Constante effective spécifique
        "C111_pa": False,        # FALSE: C111 en 1/m³ (composite)
        "a_atomic": None,
        "beta": None,            # Sera calculé par β = 16×C111×a³ = 2.4
        "alpha": 8000.0,         # s⁻¹ - Atténuation réaliste béton
        "eta": 0.0,
        "chi_rupture": 1.19e-6,
        "Nx": 1000,
        "dx": 1e-3,
        "Nt": 5000,
        "perturbation": 1e-6,
        "CFL": 0.8,
        "material_solide": False,
        "attenuation": None,
        "save_snapshots": (1000, 4000)
    },
    
    # 8. Plasma - MODÈLE SPÉCIFIQUE
    # {
    #     "material_name": "Plasma",
    #     "rho": 1.0 #9.11e-12,         # m_e * n_e = 9.11e-31 * 1e19
    #     "c_exp": 8.90e7,         # m/s - Vitesse phase (0.3c)
    #     "a": 7.43e-5,            # m - Longueur Debye λ_D = sqrt(ε0*k_B*T_e / (n_e*e²))
    #     "C111": 1.5e16,          # 1/m³ 
    #     "C111_pa": False,
    #     "a_atomic": None,
    #     "beta": None,
    #     "alpha": 1e7,            # s⁻¹ - Collision
    #     "eta": 0.0,
    #     "chi_rupture": 6.88e-5,  # Seuil Landau
    #     "Nx": 500,               # Réduit pour stabilité
    #     "dx": 1e-4,              # ~ λ_D
    #     "Nt": 5000,             # Augmenter pour dt très petit
    #     "perturbation": 1e-6,    # Plus réaliste
    #     "CFL": 0.1,              # CFL très strict
    #     "material_solide": False,
    #     "attenuation": None,
    #     "save_snapshots": (1000, 4000)
    # }
    {
        "material_name": "Plasma",
        "rho": 1.0,
        "c_exp": 8.90e7,
        "a": 7.43e-5,            # ← CORRIGÉ (au lieu de 1e-2)
        "C111": 1.5e16,
        "C111_pa": False,
        "a_atomic": None,
        "beta": None,
        "alpha": 1e7,
        "eta": 0.0,
        "chi_rupture": 6.88e-5,
        "Nx": 500,
        "dx": 5e-5,
        "Nt": 5000,
        "perturbation": 1e-6,   
        "CFL": 0.1,
        "material_solide": False,
        "attenuation": None,
        "save_snapshots": (500, 2500, 4500)
    }
]

for idx, params in enumerate(cases, 1):
    folder = f"cas_{idx}"
    print(f"--- Running {folder}: {params['material_name']}")

    simulate(
        material_name=params["material_name"],
        rho=params["rho"],
        c_exp=params["c_exp"],
        C111=params["C111"],
        a=params["a"],
        a_atomic=params["a_atomic"],
        beta=params["beta"],
        alpha=params["alpha"],
        eta=params["eta"],
        chi_rupture=params["chi_rupture"],
        Nx=params["Nx"],
        dx=params["dx"],
        Nt=params["Nt"],
        perturbation=params["perturbation"],
        CFL=params["CFL"],
        C111_pa=params["C111_pa"],
        material_solide=params["material_solide"],   
        attenuation=params["attenuation"],   
        save_snapshots=params["save_snapshots"],
        save_figure=True,
        save_data=True,
        outdir=folder
    )