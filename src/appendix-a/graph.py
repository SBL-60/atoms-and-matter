import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os
import re

def _safe_name(name):
    return re.sub(r'[^A-Za-z0-9_.-]', '_', str(name))

def _choose_scale_and_unit(max_val):
    if not np.isfinite(max_val) or max_val == 0:
        return 1.0, "m"
    a = abs(float(max_val))
    if a >= 1.0:
        return 1.0, "m"
    if a >= 1e-3:
        return 1e3, "mm"
    if a >= 1e-6:
        return 1e6, "μm"
    if a >= 1e-9:
        return 1e9, "nm"
    return 1e12, "pm"


def adaptive_plot(material_name, u_history, x, times,
                              rho, c_exp, k0, beta,
                              chi_rupture, eps_threshold,
                              phi_env_history=None, rupture_mask=None,
                              material_solide=True,
                              save_path=None,
                              save_png=True):
    """
    Affichage adaptatif INTELLIGENT qui s'ajuste à la physique réelle,
    SANS modifier les paramètres de simulation.
    
    Stratégies adaptatives :
    1. Détection automatique des instants d'intérêt (pics, transitions)
    2. Zoom sur zones actives (filtrage bruit de fond)
    3. Normalisation intelligente si amplitude trop faible/forte
    4. Multi-échelles temporelles selon dynamique
    5. Indicateurs de régime (linéaire/non-linéaire/rupture)
    """
    
    # ========================================
    # VALIDATION ET PRÉPARATION
    # ========================================
    if u_history is None:
        raise ValueError("u_history requis")
    
    Nx, Nt1 = u_history.shape
    Nt = Nt1 - 1
    times = np.asarray(times)
    dx = float(x[1] - x[0])
    L = x[-1] - x[0]
    
    # Protection NaN/Inf
    u_history = np.nan_to_num(u_history, nan=0.0, posinf=0.0, neginf=0.0)
    
    # ========================================
    # 1. DÉTECTION AUTOMATIQUE ACTIVITÉ
    # ========================================
    def compute_strain(u, dx):
        eps = np.zeros_like(u)
        eps[1:-1] = (u[2:] - u[:-2]) / (2.0 * dx)
        eps[0], eps[-1] = eps[1], eps[-2]
        return eps
    
    # Calculer activité à chaque instant
    activity = np.zeros(Nt1)
    for i in range(Nt1):
        eps = compute_strain(u_history[:, i], dx)
        activity[i] = np.max(np.abs(eps))  # Déformation max = proxy activité
    
    # Filtrer bruit (seuil dynamique)
    activity_threshold = np.percentile(activity[activity > 0], 10) if np.any(activity > 0) else 0
    significant_times = activity > max(activity_threshold, 1e-12)
    
    # ========================================
    # 2. SÉLECTION SNAPSHOTS INTELLIGENTS
    # ========================================
    if np.sum(significant_times) < 3:
        # Pas assez d'activité → snapshots uniformes
        t_indices = [0, Nt//2, Nt]
        regime = "quasi-statique"
    else:
        # Trouver pics d'activité
        active_idx = np.where(significant_times)[0]
        
        # Stratégie : début activité, pic max, fin activité
        t1 = active_idx[0]  # Premier moment significatif
        t2 = active_idx[np.argmax(activity[active_idx])]  # Pic d'activité
        t3 = active_idx[-1]  # Dernier moment significatif
        
        # Éviter doublons
        if t1 == t2:
            t2 = active_idx[len(active_idx)//2]
        if t2 == t3:
            t3 = active_idx[-1]
        
        t_indices = [t1, t2, t3]
        regime = "dynamique"
    
    print(f"[{material_name}] Régime détecté : {regime}")
    print(f"  Snapshots sélectionnés : t={times[t_indices[0]]:.2e}, "
          f"{times[t_indices[1]]:.2e}, {times[t_indices[2]]:.2e} s")
    
    # ========================================
    # 3. DÉTECTION RÉGIME PHYSIQUE
    # ========================================
    eps_max_global = np.max(activity)
    
    if eps_max_global < 0.01 * eps_threshold:
        physical_regime = "Linéaire strict"
        regime_color = 'green'
    elif eps_max_global < eps_threshold:
        physical_regime = "Transition linéaire→non-linéaire"
        regime_color = 'orange'
    elif eps_max_global < 10 * eps_threshold:
        physical_regime = "Non-linéaire actif"
        regime_color = 'red'
    else:
        physical_regime = "Régime extrême"
        regime_color = 'darkred'
    
    print(f"  Régime physique : {physical_regime}")
    print(f"  ε_max / ε_seuil = {eps_max_global / eps_threshold:.2e}")
    
    # ========================================
    # 4. DÉTECTION ZONES SPATIALES ACTIVES
    # ========================================
    # Trouver région spatiale avec activité significative
    spatial_activity = np.max(np.abs(u_history), axis=1)
    active_zone = spatial_activity > 0.1 * np.max(spatial_activity)
    
    if np.sum(active_zone) < 0.2 * Nx:
        # Activité localisée → zoom
        active_indices = np.where(active_zone)[0]
        x_min_idx = max(0, active_indices[0] - int(0.1 * Nx))
        x_max_idx = min(Nx-1, active_indices[-1] + int(0.1 * Nx))
        zoom_mode = True
        print(f"  Zone active détectée : x=[{x[x_min_idx]:.2e}, {x[x_max_idx]:.2e}] m")
    else:
        # Activité globale → pas de zoom
        x_min_idx, x_max_idx = 0, Nx-1
        zoom_mode = False
    
    # ========================================
    # 5. NORMALISATION ADAPTATIVE
    # ========================================
    u_max_global = np.max(np.abs(u_history))
    u_scale, u_unit = _choose_scale_and_unit(u_max_global)
    
    # Si amplitude TRÈS faible ET pas d'activité → normaliser
    if u_max_global < 1e-12 and regime == "quasi-statique":
        use_normalized = True
        u_display = u_history / (u_max_global + 1e-30)
        u_label = "Déplacement normalisé"
        print(f"  ⚠️ Amplitude très faible ({u_max_global:.2e} m) → normalisation activée")
    else:
        use_normalized = False
        u_display = u_history * u_scale
        u_label = f"Déplacement ({u_unit})"
    
    # Échelle spatiale
    if L >= 1.0:
        x_scale, x_unit = 1.0, "m"
    elif L >= 1e-2:
        x_scale, x_unit = 1e2, "cm"
    elif L >= 1e-3:
        x_scale, x_unit = 1e3, "mm"
    else:
        x_scale, x_unit = 1e6, "μm"
    
    # ========================================
    # 6. CALCULS OBSERVABLES
    # ========================================
    t1, t2, t3 = t_indices
    
    eps1 = compute_strain(u_history[:, t1], dx)
    eps2 = compute_strain(u_history[:, t2], dx)
    eps3 = compute_strain(u_history[:, t3], dx)
    
    E_elas1 = 0.5 * k0 * eps1**2 + (0.25 * beta * eps1**4 if beta != 0 else 0.0)
    E_elas2 = 0.5 * k0 * eps2**2 + (0.25 * beta * eps2**4 if beta != 0 else 0.0)
    E_elas3 = 0.5 * k0 * eps3**2 + (0.25 * beta * eps3**4 if beta != 0 else 0.0)
    
    # ========================================
    # 7. CRÉATION FIGURE
    # ========================================
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.35)
    
    # ========================================
    # PANEL A : DÉPLACEMENTS (avec zoom si pertinent)
    # ========================================
    ax1 = fig.add_subplot(gs[0, :])
    
    if zoom_mode:
        x_plot = x[x_min_idx:x_max_idx+1]
        u1 = u_display[x_min_idx:x_max_idx+1, t1]
        u2 = u_display[x_min_idx:x_max_idx+1, t2]
        u3 = u_display[x_min_idx:x_max_idx+1, t3]
    else:
        x_plot = x
        u1 = u_display[:, t1]
        u2 = u_display[:, t2]
        u3 = u_display[:, t3]
    
    ax1.plot(x_plot * x_scale, u1, label=f"t={times[t1]:.6g}s", linewidth=2, alpha=0.85)
    ax1.plot(x_plot * x_scale, u2, label=f"t={times[t2]:.6g}s", linewidth=2, alpha=0.85)
    ax1.plot(x_plot * x_scale, u3, label=f"t={times[t3]:.6g}s", linewidth=2, alpha=0.85)
    
    if rupture_mask is not None and np.any(rupture_mask):
        idxs = np.where(rupture_mask)[0]
        if zoom_mode:
            idxs = idxs[(idxs >= x_min_idx) & (idxs <= x_max_idx)]
        if len(idxs) > 0:
            ax1.axvspan(x[idxs[0]]*x_scale, x[idxs[-1]]*x_scale, 
                       alpha=0.18, color='red', label='Zone endommagée')
    
    ax1.set_xlabel(f"Position ({x_unit})", fontsize=11)
    ax1.set_ylabel(u_label, fontsize=11)
    title_suffix = " (zoom zone active)" if zoom_mode else ""
    ax1.set_title(f"A. Propagation dans {material_name}{title_suffix}", 
                  fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # ========================================
    # PANEL B : DÉFORMATION (échelle adaptative)
    # ========================================
    ax2 = fig.add_subplot(gs[1, 0])
    
    # Détection échelle log
    eps_list = [eps1, eps2, eps3]
    eps_max = max(np.max(np.abs(e)) for e in eps_list)
    eps_min = min(np.min(np.abs(e[e!=0])) if np.any(e!=0) else 1e-30 for e in eps_list)
    use_log_eps = (eps_max / max(eps_min, 1e-30)) > 1e3
    
    if use_log_eps:
        ax2.semilogy(x * x_scale, np.abs(eps1) + 1e-30, label=f"t={times[t1]:.6g}s", linewidth=1.5)
        ax2.semilogy(x * x_scale, np.abs(eps2) + 1e-30, label=f"t={times[t2]:.6g}s", linewidth=1.5)
        ax2.semilogy(x * x_scale, np.abs(eps3) + 1e-30, label=f"t={times[t3]:.6g}s", linewidth=1.5)
        ax2.axhline(eps_threshold, color='orange', linestyle='--', 
                   label=f"Seuil {eps_threshold:.2e}", linewidth=2)
    else:
        ax2.plot(x * x_scale, eps1, label=f"t={times[t1]:.6g}s", linewidth=1.5)
        ax2.plot(x * x_scale, eps2, label=f"t={times[t2]:.6g}s", linewidth=1.5)
        ax2.plot(x * x_scale, eps3, label=f"t={times[t3]:.6g}s", linewidth=1.5)
        ax2.axhline(eps_threshold, color='orange', linestyle='--', 
                   label=f"Seuil {eps_threshold:.2e}", linewidth=2)
        ax2.axhline(-eps_threshold, color='orange', linestyle='--', linewidth=1.5, alpha=0.5)
    
    if material_solide and not use_log_eps:
        Eref_vol = 0.5 * k0
        eps_rupture = np.sqrt(2.0 * chi_rupture * Eref_vol / (k0 + 1e-30))
        ax2.axhline(eps_rupture, color='red', linestyle='--', 
                   label=f"Rupture {eps_rupture:.2e}", linewidth=2)
    
    ax2.set_xlabel(f"Position ({x_unit})", fontsize=10)
    ax2.set_ylabel("|Déformation ε|" if use_log_eps else "Déformation ε", fontsize=10)
    ax2.set_title("B. Déformation locale", fontsize=12, fontweight='bold')
    ax2.legend(loc='best', fontsize=8)
    ax2.grid(True, alpha=0.3, which='both' if use_log_eps else 'major')
    
    # ========================================
    # PANEL C : ÉNERGIE ÉLASTIQUE
    # ========================================
    ax3 = fig.add_subplot(gs[1, 1])
    E_list = [E_elas1, E_elas2, E_elas3]
    E_max = max(np.max(e) for e in E_list)
    E_min = min(np.min(e[e>0]) if np.any(e>0) else 1e-30 for e in E_list)
    use_log_E = (E_max / max(E_min, 1e-30)) > 1e3
    
    if use_log_E:
        for E, t in zip(E_list, t_indices):
            ax3.semilogy(x * x_scale, E + 1e-30, label=f"t={times[t]:.6g}s", linewidth=1.5)
    else:
        for E, t in zip(E_list, t_indices):
            ax3.plot(x * x_scale, E, label=f"t={times[t]:.6g}s", linewidth=1.5)
    
    E_crit = chi_rupture * (0.5 * k0 if material_solide else rho * c_exp**2)
    ax3.axhline(E_crit, color='red', linestyle='--', 
               label=f"Seuil {E_crit:.2e}", linewidth=2)
    
    ax3.set_xlabel(f"Position ({x_unit})", fontsize=10)
    ax3.set_ylabel("Énergie (J/m³)", fontsize=10)
    ax3.set_title("C. Densité d'énergie élastique", fontsize=12, fontweight='bold')
    ax3.legend(loc='best', fontsize=8)
    ax3.grid(True, which='both', alpha=0.3)
    
    # ========================================
    # PANEL D : φ_env
    # ========================================
    ax4 = fig.add_subplot(gs[1, 2])
    if phi_env_history is not None:
        mid = len(x)//2
        phi_env_history = np.nan_to_num(phi_env_history, nan=1.0)
        phi_center = phi_env_history[mid, :]
        
        ax4.plot(times, phi_center, label='Centre', linewidth=2, color='tab:blue')
        ax4.fill_between(times, np.min(phi_env_history, axis=0), 
                        np.max(phi_env_history, axis=0), 
                        alpha=0.25, color='tab:blue', label='Enveloppe')
        
        dphi = np.diff(phi_center)
        drops = np.where(dphi < -0.1)[0]
        if len(drops) > 0:
            ax4.scatter(times[drops], phi_center[drops], 
                       color='red', s=50, marker='x', 
                       label='Dégradation', zorder=5)
        
        ax4.set_ylim(-0.05, 1.05)
        ax4.set_xlabel("Temps (s)", fontsize=10)
        ax4.set_ylabel("φ_env", fontsize=10)
        ax4.legend(loc='best', fontsize=8)
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, "φ_env non enregistré", 
                ha='center', va='center', transform=ax4.transAxes, fontsize=10)
    ax4.set_title("D. Facteur environnemental", fontsize=12, fontweight='bold')
    
    # ========================================
    # PANEL E : ACTIVITÉ TEMPORELLE
    # ========================================
    ax5 = fig.add_subplot(gs[2, :2])
    
    # Tracer activité (déformation max)
    ax5.plot(times, activity, 'b-', linewidth=2, label='Activité (ε_max)')
    ax5.axhline(eps_threshold, color='orange', linestyle='--', 
               label='Seuil rigidif.', linewidth=1.5)
    
    # Marquer snapshots sélectionnés
    ax5.scatter(times[t_indices], activity[t_indices], 
               color='red', s=100, marker='o', zorder=5, label='Snapshots')
    
    # Échelle adaptative
    if np.max(activity) / np.min(activity[activity>0] if np.any(activity>0) else [1]) > 1e3:
        ax5.set_yscale('log')
    
    ax5.set_xlabel("Temps (s)", fontsize=10)
    ax5.set_ylabel("Activité |ε|_max", fontsize=10)
    ax5.set_title("E. Activité temporelle (sélection snapshots)", fontsize=12, fontweight='bold')
    ax5.legend(loc='best', fontsize=8)
    ax5.grid(True, alpha=0.3, which='both')
    
    # ========================================
    # PANEL F : ESPACE PHASES (si pertinent)
    # ========================================
    ax6 = fig.add_subplot(gs[2, 2])
    
    if regime == "dynamique":
        mid = len(x)//2
        eps_center = np.array([compute_strain(u_history[:, t], dx)[mid] for t in range(Nt1)])
        dt_mean = np.mean(np.diff(times))
        eps_dot = np.gradient(eps_center, dt_mean)
        
        ax6.plot(eps_center, eps_dot, '-', linewidth=1.2, alpha=0.7, color='tab:blue')
        s = max(1, Nt1//20)
        sc = ax6.scatter(eps_center[::s], eps_dot[::s], c=times[::s], 
                        cmap='viridis', s=20, zorder=5)
        
        cbar = plt.colorbar(sc, ax=ax6, label='Temps (s)', pad=0.02)
        cbar.ax.tick_params(labelsize=8)
        
        eps_max_phase = max(abs(eps_center.min()), abs(eps_center.max()))
        if eps_threshold < 2 * eps_max_phase:
            ax6.axvline(eps_threshold, color='orange', linestyle='--', linewidth=1.5)
            ax6.axvline(-eps_threshold, color='orange', linestyle='--', linewidth=1.5)
        
        ax6.set_xlabel("Déformation ε", fontsize=10)
        ax6.set_ylabel("dε/dt (s⁻¹)", fontsize=10)
        ax6.grid(True, alpha=0.3)
    else:
        ax6.text(0.5, 0.5, f"Régime {regime}\n(espace phases non pertinent)", 
                ha='center', va='center', transform=ax6.transAxes, fontsize=10)
    
    ax6.set_title("F. Espace des phases", fontsize=12, fontweight='bold')
    
    # ========================================
    # TITRE GLOBAL AVEC DIAGNOSTIC
    # ========================================
    fig.suptitle(f"Analyse {material_name} — {physical_regime}\n"
                 f"β={beta:.2e} Pa | ε_max/ε_seuil={eps_max_global/eps_threshold:.2e}", 
                 fontsize=14, fontweight='bold', color=regime_color)
    fig.tight_layout(rect=[0, 0.0, 1, 0.97])
    
    # ========================================
    # SAUVEGARDE
    # ========================================
    saved = None
    if save_path and save_png:
        try:
            # os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Graphique sauvegardé : {save_path}")
            saved = save_path
        except Exception as e:
            print(f"[ERROR] Échec sauvegarde : {e}")
    
    plt.show()
    plt.close(fig)
    return fig, saved