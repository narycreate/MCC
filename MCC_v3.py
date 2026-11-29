import numpy as np
from scipy.integrate import solve_ivp


# Nos constantes

R     = 2.0
Ke    = 0.035
Kt    = Ke
dVb   = 0.3
f     = 2e-6      # frottement visqueux (N·m·s/rad)             -> essai de décroissance
J     = 5e-6
r     = 0.01
g     = 9.81
U_max = 10.0
N_max = 1500

# Réducteur
Z_moteur  = 10    # nombre de dents du pignon moteur
Z_tambour = 50    # nombre de dents de la roue du tambour
eta       = 0.9   # rendement des engrenages (entre 0 et 1)
J_red     = 1e-6  # inertie engrenages + tambour ramenée à l'arbre moteur (kg·m²)
                  #   J_red = J_pignon + (J_roue + J_tambour) / k²  -> NON MESURÉ
k = Z_tambour / Z_moteur   # rapport de réduction : ω_moteur = k · ω_tambour

# Valeurs théoriques, uniquement pour comparaison avec Ke mesuré
N    = 150        # spires de la bobine unique                  -> compter
B    = 0.3        # champ des aimants (T)                       -> teslamètre
S    = 0.05 * 0.06  # surface d'une spire (m²)                  -> règle
Ke_theo = (2 / np.pi) * N * B * S   # une bobine : moyenne de |sin θ| = 2/π


#Masse à soulever, tension et hauteur
M = float(input("Masse à soulever M (kg) : "))
U = float(input("Tension d'alimentation U (V) : "))
H = float(input("Hauteur maximale H (m) : "))


#affichage de nos données
print("\n Nos données: ")
print(f"Résistance induit        R      = {R} Ω")
print(f"Constante fcém           Ke     = {Ke} V·s/rad  (mesurée)")
print(f"Constante de couple      Kt     = {Kt} N·m/A    (Kt = Ke en SI)")
print(f"Ke théorique (comparaison)      = {Ke_theo:.4f} V·s/rad")
print(f"Chute aux balais         ΔVb    = {dVb} V")
print(f"Frottement               f      = {f} N·m·s/rad")
print(f"Inertie du rotor         J      = {J} kg·m²")
print(f"Rayon du tambour         r      = {r} m")
print(f"Rapport de réduction     k      = {k:.2f}  ({Z_tambour}/{Z_moteur})")
print(f"Rendement engrenages     η      = {eta}")
print(f"Masse soulevée           M      = {M} kg")
print(f"Tension appliquée        U      = {U} V")
print(f"Hauteur maximale         H      = {H} m")
print()

if U > U_max:
    print(f"Attention : tension supérieure à {U_max} V")



#démarrage
Cr = M * g * r / (k * eta)          # couple de charge ramené à l'arbre moteur (N·m)
Jt = J + J_red + M * r**2 / k**2    # inertie totale ramenée à l'arbre moteur (kg·m²)


if Kt * (U - dVb) / R <= Cr:
    print("Démarrage impossible : le couple de démarrage est inférieur au couple de la charge.")
    raise SystemExit


#modèle si démarrage possible

def modele(t, y):
    w, h = y                      # vitesse (rad/s) et hauteur (m)
    E  = Ke * w                   # force contre-électromotrice (V)
    I  = (U - dVb - E) / R        # loi des mailles (L négligée)
    C  = Kt * I                   # couple électromagnétique (N·m)
    dw = (C - Cr - f * w) / Jt    # second principe pour la rotation
    dh = r * w / k                # vitesse de montée (le tambour tourne k fois moins vite)
    return [dw, dh]

def arrivee(t, y):                # s'annule quand h atteint H
    return y[1] - H
arrivee.terminal = True

sol = solve_ivp(modele, [0, 30], [0.0, 0.0], events=arrivee,
                max_step=0.005, method="LSODA")
t_s, w_s, h_s = sol.t, sol.y[0], sol.y[1]
atteint = sol.t_events[0].size > 0


#vitesse de rotation
n_max  = w_s.max() * 60 / (2 * np.pi)
w_vide = (U - dVb) / Ke

print("\n Vitesse de rotation: ")
print(f"Vitesse maximale atteinte   : {n_max:.0f} tr/min (limite : {N_max})")
print(f"Vitesse à vide (estimation) : {w_vide * 60 / (2*np.pi):.0f} tr/min")
if n_max > N_max:
    print(f"Attention : vitesse supérieure à {N_max} tr/min")

# Solution exacte : ω(t) = ω∞ (1 - exp(-t/τ))
a = Kt * (U - dVb) / R - Cr
b = Kt * Ke / R + f
w_inf = a / b
tau = Jt / b
w_exact = w_inf * (1 - np.exp(-t_s / tau))

print(f"Vitesse finale théorique    : {w_inf * 60 / (2*np.pi):.0f} tr/min")
print(f"Constante de temps τ        : {tau:.4f} s")
print(f"Écart max solveur/exact     : {np.max(np.abs(w_s - w_exact)):.2e} rad/s")


#variation du courant

I_s = (U - dVb - Ke * w_s) / R

print("\n COURANT ")
print(f"Courant au démarrage        : {I_s[0]:.2f} A")
print(f"Courant en fin de levée     : {I_s[-1]:.2f} A")


# temps de levée

print("\nTEMPS DE LEVÉE ")
if not atteint:
    print("La charge n'atteint pas la hauteur H dans le temps simulé.")
else:
    hauteurs = np.linspace(H / 10, H, 10)
    temps = np.interp(hauteurs, h_s, t_s)
    print(f"{'Hauteur (m)':>12}  {'Temps (s)':>10}")
    for hv, tv in zip(hauteurs, temps):
        print(f"{hv:12.3f}  {tv:10.3f}")