import numpy as np
from scipy.integrate import solve_ivp


# MCC_tension.py
# Modèle inverse de MCC_v2 : quelle tension U faut-il appliquer pour soulever
# une masse M sur une hauteur H en un temps T ?
# Mêmes équations que MCC_v2, avec en plus un réducteur à engrenages.



# 1. CONSTANTES  (PLACEHOLDERS : à remplacer par vos mesures)

R     = 2.0       # résistance de l'induit (Ω)                    -> NON MESURÉ (ohmmètre)
Ke    = 0.035     # constante fcém (V·s/rad)                      -> NON MESURÉ (essai à vide)
Kt    = Ke        # constante de couple (N·m/A) ; Kt = Ke en SI
dVb   = 0.3       # chute de tension aux balais (V)               -> NON MESURÉ
f     = 2e-6      # frottement visqueux, arbre moteur (N·m·s/rad) -> NON MESURÉ
J     = 5e-6      # inertie du rotor seul (kg·m²)                 -> NON MESURÉ
r     = 0.01      # rayon du tambour (m)                          -> pied à coulisse
g     = 9.81      # pesanteur (m/s²)
U_max = 10.0      # tension maximale (V)                          -> cahier des charges
N_max = 1500      # vitesse maximale du moteur (tr/min)           -> cahier des charges

# Réducteur : pignon sur l'arbre moteur -> roue sur l'axe du tambour
Z_moteur  = 10    # nombre de dents du pignon moteur              -> compter
Z_tambour = 50    # nombre de dents de la roue du tambour         -> compter
eta       = 0.9   # rendement des engrenages (entre 0 et 1)       -> NON MESURÉ
J_red     = 1e-6  # inertie engrenages + tambour ramenée à l'arbre moteur (kg·m²)
                  #   J_red = J_pignon + (J_roue + J_tambour) / k²  -> NON MESURÉ

k = Z_tambour / Z_moteur   # rapport de réduction : ω_moteur = k · ω_tambour


# 2. MODÈLE INVERSE  (formule exacte, aucune itération)

def tension_requise(M, H, T):
    """Tension U (V) pour lever M (kg) de H (m) en T (s), départ à l'arrêt."""
    Cr  = M * g * r / (k * eta)          # couple de charge ramené à l'arbre moteur
    Jt  = J + J_red + M * r**2 / k**2    # inertie totale ramenée à l'arbre moteur
    b   = Kt * Ke / R + f                # frein électrique + frottement visqueux
    tau = Jt / b                         # constante de temps (ne dépend pas de U)

    # Hauteur atteinte : h(T) = (r/k)·ω∞·[T − τ(1 − e^(−T/τ))] = H
    D     = T - tau * (1 - np.exp(-T / tau))   # « temps utile » à pleine vitesse
    w_inf = k * H / (r * D)                    # vitesse finale nécessaire (rad/s)

    # ω∞ = a/b avec a = Kt(U − ΔVb)/R − Cr  ->  on isole U
    U = dVb + R * (b * w_inf + Cr) / Kt

    w_T = w_inf * (1 - np.exp(-T / tau))       # vitesse du moteur à l'arrivée
    return U, w_inf, w_T, tau, Cr, Jt


# 3. VÉRIFICATION PAR SIMULATION  (même modèle que MCC_v2)

def temps_simule(U, M, H, Cr, Jt):
    def modele(t, y):
        w, h = y
        E  = Ke * w                      # force contre-électromotrice
        I  = (U - dVb - E) / R           # loi des mailles (L négligée)
        C  = Kt * I                      # couple électromagnétique
        dw = (C - Cr - f * w) / Jt       # principe fondamental de la dynamique
        dh = r * w / k                   # le tambour tourne k fois moins vite
        return [dw, dh]

    def arrivee(t, y):
        return y[1] - H
    arrivee.terminal = True

    sol = solve_ivp(modele, [0, 100], [0.0, 0.0], events=arrivee,
                    max_step=0.005, method="LSODA")
    if sol.t_events[0].size == 0:
        return None
    return sol.t_events[0][0]


# 4. DONNÉES SAISIES

M = float(input("Masse à soulever M (kg) : "))
H = float(input("Hauteur à atteindre H (m) : "))
T = float(input("Temps de levée souhaité T (s) : "))

if M <= 0 or H <= 0 or T <= 0:
    raise SystemExit("M, H et T doivent être strictement positifs.")


# 5. CALCUL ET AFFICHAGE

U, w_inf, w_T, tau, Cr, Jt = tension_requise(M, H, T)
n_T     = w_T * 60 / (2 * np.pi)                 # vitesse moteur à l'arrivée (tr/min)
I_dem   = (U - dVb) / R                          # courant au démarrage (ω = 0)
I_fin   = (U - dVb - Ke * w_T) / R               # courant à l'arrivée
v_fin   = r * w_T / k                            # vitesse de montée à l'arrivée (m/s)

print("\nDONNÉES")
print(f"Rapport de réduction     k     = {k:.2f}  ({Z_tambour}/{Z_moteur})")
print(f"Rendement engrenages     η     = {eta}")
print(f"Couple de charge ramené  Cr'   = {Cr:.2e} N·m")
print(f"Inertie totale ramenée   Jt    = {Jt:.2e} kg·m²")
print(f"Constante de temps       τ     = {tau:.4f} s")

print("\nRÉSULTAT")
print(f"Tension nécessaire       U     = {U:.2f} V")
print(f"Vitesse moteur finale    n     = {n_T:.0f} tr/min (limite : {N_max})")
print(f"Vitesse de montée finale v     = {v_fin * 100:.2f} cm/s")
print(f"Courant au démarrage     I_dém = {I_dem:.2f} A")
print(f"Courant à l'arrivée      I_fin = {I_fin:.2f} A")

if U > U_max:
    print(f"Attention : U dépasse la tension maximale ({U_max} V). Temps T trop court.")
if n_T > N_max:
    print(f"Attention : la vitesse dépasse {N_max} tr/min. Augmentez k ou le temps T.")

t_sim = temps_simule(U, M, H, Cr, Jt)
if t_sim is None:
    print("Vérification : la simulation n'atteint pas H.")
else:
    print(f"Vérification (simulation) : H atteinte en {t_sim:.3f} s "
          f"(écart : {abs(t_sim - T):.2e} s)")


# 6. MODÈLE U(T) : TENSION EN FONCTION DU TEMPS DE LEVÉE (même M, même H)

print("\nMODÈLE U(T)")
print(f"{'Temps (s)':>10}  {'U (V)':>8}  {'n final (tr/min)':>17}  Remarque")
for Ti in np.linspace(T / 2, 2 * T, 7):
    Ui, _, wi, _, _, _ = tension_requise(M, H, Ti)
    ni = wi * 60 / (2 * np.pi)
    remarque = []
    if Ui > U_max:
        remarque.append("U > U_max")
    if ni > N_max:
        remarque.append("n > N_max")
    print(f"{Ti:10.2f}  {Ui:8.2f}  {ni:17.0f}  {', '.join(remarque)}")
print(f"Tension nécessaire       U     = {U:.2f} V")