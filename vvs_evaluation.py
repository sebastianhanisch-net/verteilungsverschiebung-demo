"""Kennzahlen, Verdikt-Logik und Messreihen der Demo „Verteilungsverschiebung“. Jedes Verdikt ist eine reine Funktion (Art, Text)."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import bewertung as B
import kette as K
import vvs_constants as C
from experte import einhot, experten_politik
from gang import baue_gang, stichgang_zustaende
from labyrinth import Labyrinth, lauf, neues_labyrinth
from lerner import lerne
from vvs_rng import SplitMix64


@dataclass(frozen=True)
class Settings:
    groesse: int = C.DEFAULT_GROESSE
    regal: int = C.DEFAULT_REGAL            # Prozent
    seed: int = C.DEFAULT_SEED
    rutschen: int = C.DEFAULT_RUTSCHEN      # Prozent
    laeufe: int = C.DEFAULT_LAEUFE
    lerner: int = C.DEFAULT_LERNER

    @property
    def art(self) -> str:
        return "Tabelle" if self.lerner == 0 else "1-NN" if self.lerner == 1 else "Baum"

    @property
    def tiefe(self) -> int:
        return self.lerner - 1 if self.lerner >= 2 else 0

    @property
    def lerner_name(self) -> str:
        return C.LERNER_NAMEN[self.lerner]


@dataclass(frozen=True)
class Instanz:
    """Labyrinth mit seinem Experten: ändert sich nur mit Größe, Regalanteil, Seed und Rutschen, nicht mit Lerner und Läufen."""
    lab: Labyrinth
    T: int
    aktion: np.ndarray       # a*(s)
    experte: np.ndarray      # einhot-Politik des Experten


def baue_instanz(groesse: int, regal: int, seed: int, rutschen: int) -> Instanz:
    lab = neues_labyrinth(groesse, groesse, seed, regal / 100.0, rutschen / 100.0)
    aktion = experten_politik(lab)
    return Instanz(lab, B.horizont(groesse, groesse), aktion, einhot(aktion))


def demonstrationen(inst: Instanz, seed: int, laeufe: int) -> list:
    """Paare (Zustand, Aktion) aus `laeufe` Läufen des Experten; Zufalls-Seed = Labyrinth-Seed + Versatz."""
    rng = SplitMix64(seed + C.DEMO_SEED_VERSATZ)
    daten = []
    for _ in range(laeufe):
        daten += lauf(inst.lab, inst.experte, inst.T, rng)
    return daten


# --- Verschiebung im Labyrinth ---------------------------------------------------------------------------------------------------------------

def verhaeltnis(rate_lerner: float, rate_experte: float):
    """Faktor „Fehlerrate unter der eigenen Verteilung geteilt durch die unter der Verteilung des Experten“; None, wenn die zweite 0 ist."""
    return None if rate_experte <= 1e-12 else rate_lerner / rate_experte


@dataclass(frozen=True)
class Verschiebung:
    """Alle Größen der Verteilungsverschiebung für einen Lerner in einem Labyrinth (oder Gang)."""
    besuche_experte: np.ndarray     # erwartete Zahl der Besuche je Zustand (t < T, ohne Ziel)
    besuche_lerner: np.ndarray
    rate_experte: float             # Fehler je Schritt vor dem Ziel unter der Verteilung des Experten
    rate_lerner: float              # ... unter der eigenen Verteilung des Lerners
    schritte_experte: float         # erwartete Zahl der Schritte vor dem Ziel
    schritte_lerner: float
    bew: B.Bewertung
    eps_eigen: float                # ε im Sinne von Ross et al. 2011 (Theorem 2.2): mittlerer Fehler je Zeitschritt unter der eigenen Verteilung
    u: float
    schranke: float                 # u · T · ε_eigen

    @property
    def faktor(self):
        return verhaeltnis(self.rate_lerner, self.rate_experte)

    @property
    def schranke_haelt(self) -> bool:
        return self.bew.regret <= self.schranke + 1e-9


def verschiebung(lab, politik: np.ndarray, aktion: np.ndarray, experte: np.ndarray, T: int, u: float = None) -> Verschiebung:
    be = B.vor_dem_ziel(lab, experte, T)
    bl = B.vor_dem_ziel(lab, politik, T)
    fehler = 1.0 - politik[np.arange(lab.n_zustaende), aktion]
    u = B.u_experte(lab, experte, T) if u is None else u
    eps = B.fehler_je_schritt(lab, politik, aktion, T)
    return Verschiebung(be, bl, float(be @ fehler / be.sum()), float(bl @ fehler / bl.sum()), float(be.sum()), float(bl.sum()),
                        B.bewerte(lab, politik, aktion, experte, T), eps, u, u * T * eps)


@dataclass(frozen=True)
class Analyse:
    inst: Instanz
    daten: list
    politik: np.ndarray
    v: Verschiebung


def analysiere(settings: Settings) -> Analyse:
    inst = baue_instanz(settings.groesse, settings.regal, settings.seed, settings.rutschen)
    daten = demonstrationen(inst, settings.seed, settings.laeufe)
    politik = lerne(inst.lab, daten, settings.art, settings.tiefe)
    return Analyse(inst, daten, politik, verschiebung(inst.lab, politik, inst.aktion, inst.experte, inst.T))


def vergleich(settings: Settings) -> list:
    """Zeilen für die vier Vergleichs-Lerner im selben Labyrinth mit denselben Demonstrationen: Name und Verschiebung."""
    inst = baue_instanz(settings.groesse, settings.regal, settings.seed, settings.rutschen)
    daten = demonstrationen(inst, settings.seed, settings.laeufe)
    u = B.u_experte(inst.lab, inst.experte, inst.T)
    zeilen = []
    for i in C.VERGLEICHS_LERNER:
        s = Settings(settings.groesse, settings.regal, settings.seed, settings.rutschen, settings.laeufe, i)
        politik = lerne(inst.lab, daten, s.art, s.tiefe)
        zeilen.append({"name": s.lerner_name, "v": verschiebung(inst.lab, politik, inst.aktion, inst.experte, inst.T, u)})
    return zeilen


# --- Messreihe über feste Labyrinthe ---------------------------------------------------------------------------------------------------------

def feste_instanzen(groesse: int, regal: int, rutschen: int) -> list:
    return [(seed, baue_instanz(groesse, regal, seed, rutschen)) for seed in C.SWEEP_SEEDS]


def raten_streuung(instanzen: list, lerner: int, laeufe: int) -> list:
    """Je festem Labyrinth: beide Fehlerraten, beide Schrittzahlen und der Regret. Zeilen {seed, rate_experte, rate_lerner, schritte_experte, schritte_lerner, regret}."""
    s = Settings(lerner=lerner, laeufe=laeufe)
    zeilen = []
    for seed, inst in instanzen:
        daten = demonstrationen(inst, seed, laeufe)
        politik = lerne(inst.lab, daten, s.art, s.tiefe)
        v = verschiebung(inst.lab, politik, inst.aktion, inst.experte, inst.T, u=0.0)
        zeilen.append({"seed": seed, "rate_experte": v.rate_experte, "rate_lerner": v.rate_lerner, "schritte_experte": v.schritte_experte,
                       "schritte_lerner": v.schritte_lerner, "regret": v.bew.regret})
    return zeilen


def zusammenfassung(zeilen: list) -> dict:
    """Mittel über die Labyrinthe (Verhältnis der Mittel, nicht Mittel der Verhältnisse, denn die Rate des Experten ist oft genau 0)."""
    n = len(zeilen)
    re = float(np.mean([z["rate_experte"] for z in zeilen]))
    rl = float(np.mean([z["rate_lerner"] for z in zeilen]))
    return {"n": n, "rate_experte": re, "rate_lerner": rl, "faktor": verhaeltnis(rl, re),
            "schritte_experte": float(np.mean([z["schritte_experte"] for z in zeilen])), "schritte_lerner": float(np.mean([z["schritte_lerner"] for z in zeilen])),
            "regret": float(np.mean([z["regret"] for z in zeilen])),
            "ohne_fehler_beim_experten": sum(1 for z in zeilen if z["rate_experte"] <= 1e-12),
            "lerner_hoeher": sum(1 for z in zeilen if z["rate_lerner"] > z["rate_experte"] + 1e-12)}


# --- Kette -----------------------------------------------------------------------------------------------------------------------------------

def kette_zeile(T: int, eps_prozent: float) -> dict:
    eps = eps_prozent / 100.0
    regret = K.regret_formel(T, eps)
    return {"T": T, "eps": eps, "eps_T": eps * T, "regret": regret, "schranke": K.schranke_ross(T, eps), "regret_je_eps_T2": regret / (eps * T * T),
            "linear": eps * T}


# --- Gang mit Stichgängen --------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _gang_experte(laenge: int, einbahn: bool):
    lab = baue_gang(laenge, C.GANG_P, einbahn)
    aktion = experten_politik(lab)
    experte = einhot(aktion)
    T = 6 * laenge
    return lab, aktion, experte, T, B.u_experte(lab, experte, T)


def fehlerhafter_experte(experte: np.ndarray, eps: float) -> np.ndarray:
    """Der Experte, der in jedem Zustand mit der Wahrscheinlichkeit eps eine der drei anderen Richtungen wählt (je eps/3)."""
    return (1.0 - eps) * experte + eps * (1.0 - experte) / 3.0


def gang_reihe(einbahn: bool, eps_prozent: float) -> list:
    """Für jede Länge des Hauptgangs: Regret des Experten mit Fehlerrate ε, Regret / (ε · T), Regret / (ε · T²), u und u / T."""
    eps = eps_prozent / 100.0
    zeilen = []
    for laenge in C.GANG_LAENGEN:
        lab, _aktion, experte, T, u = _gang_experte(laenge, einbahn)
        regret = B.rueckgabe(lab, experte, T) - B.rueckgabe(lab, fehlerhafter_experte(experte, eps), T)
        zeilen.append({"laenge": laenge, "T": T, "regret": regret, "je_eps_T": regret / (eps * T), "je_eps_T2": regret / (eps * T * T), "u": u, "u_je_T": u / T})
    return zeilen


@lru_cache(maxsize=None)
def gang_lerner(lerner: int) -> dict:
    """Gelernte Lerner im Gang mit Sackgassen (Länge 20, T = 120, 3 Läufe des Experten): Mittel über die 40 festen Zufalls-Seeds.
    Nur die Sackgasse; die Einbahn zeigt die App nur mit dem Experten, der mit der Fehlerrate ε Fehler macht (`gang_reihe`)."""
    lab, aktion, experte, T, u = _gang_experte(C.GANG_LERNER_LAENGE, False)
    s = Settings(lerner=lerner)
    innen = stichgang_zustaende(lab)
    zeilen = []
    for seed in C.SWEEP_SEEDS:
        rng = SplitMix64(seed + C.DEMO_SEED_VERSATZ)
        daten = []
        for _ in range(C.GANG_LERNER_LAEUFE):
            daten += lauf(lab, experte, T, rng)
        politik = lerne(lab, daten, s.art, s.tiefe)
        v = verschiebung(lab, politik, aktion, experte, T, u)
        zeit_innen = float(sum(d @ innen for d in B.verteilungen(lab, politik, T)) / T)
        zeilen.append((v.rate_experte, v.rate_lerner, v.bew.regret, zeit_innen, v.schritte_lerner))
    a = np.array(zeilen)
    re, rl = float(a[:, 0].mean()), float(a[:, 1].mean())
    return {"name": s.lerner_name, "n": len(zeilen), "rate_experte": re, "rate_lerner": rl, "faktor": verhaeltnis(rl, re),
            "regret": float(a[:, 2].mean()), "regret_max": float(a[:, 2].max()), "zeit_stichgang": float(a[:, 3].mean()),
            "rueckgabe_experte": B.rueckgabe(lab, experte, T), "u": u, "T": T}


# --- Verdikte (reine Funktionen) ---------------------------------------------------------------------------------------------------------------

def prozent(x: float) -> str:
    return f"{100.0 * x:.1f}".replace(".", ",") + " %"


def zahl(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def faktor_text(f) -> str:
    return "nicht definiert (der Experte macht unter seiner Verteilung keinen Fehler)" if f is None else f"das {zahl(f, 1)}-Fache"


def verdict_verschiebung(name: str, v: Verschiebung, rutschen: int) -> tuple:
    """Verdikt zu den zwei Besuchsverteilungen eines Labyrinths."""
    kopf = f"**{name}**, Rutschen {rutschen} %: "
    if v.rate_lerner <= 1e-12:
        return "success", (kopf + f"Der Lerner wählt auf jedem Feld, das er besucht, die Richtung des Experten (Fehlerrate je Schritt vor dem Ziel 0 unter beiden Verteilungen); "
                           f"es gibt keine Verschiebung, die etwas kosten könnte. Regret {zahl(max(v.bew.regret, 0.0))}.")
    text = (kopf + f"Fehlerrate je Schritt vor dem Ziel {prozent(v.rate_experte)} unter der Verteilung des Experten, {prozent(v.rate_lerner)} unter der eigenen des Lerners: "
            f"{faktor_text(v.faktor)}. Der Experte ist im Mittel {zahl(v.schritte_experte, 1)} Schritte vor dem Ziel, der Lerner {zahl(v.schritte_lerner, 1)}. Regret {zahl(v.bew.regret)}.")
    return ("warning" if v.bew.regret > B.AUSFALL_SCHWELLE else "info"), text


def verdict_raten(zeilen: list, name: str, laeufe: int, rutschen: int) -> tuple:
    z = zusammenfassung(zeilen)
    kopf = (f"**{name}**, {laeufe} {'Lauf' if laeufe == 1 else 'Läufe'}, Rutschen {rutschen} %, {z['n']} feste Labyrinthe: im Mittel Fehlerrate {prozent(z['rate_experte'])} unter der "
            f"Verteilung des Experten, {prozent(z['rate_lerner'])} unter der eigenen des Lerners")
    if z["faktor"] is None:
        text = kopf + f" (Faktor nicht definiert, denn der Experte macht in {z['ohne_fehler_beim_experten']} von {z['n']} Labyrinthen unter seiner Verteilung keinen Fehler)."
    else:
        text = kopf + f", also {faktor_text(z['faktor'])} (Verhältnis der Mittel). Schritte vor dem Ziel im Mittel {zahl(z['schritte_experte'], 1)} gegen {zahl(z['schritte_lerner'], 1)}."
    text += f" In {z['lerner_hoeher']} von {z['n']} Labyrinthen ist die Fehlerrate unter der eigenen Verteilung höher."
    return ("success" if z["rate_lerner"] <= 1e-12 else "info"), text


def verdict_kette(zeile: dict) -> tuple:
    kopf = (f"Kette mit T = {zeile['T']} und ε = {zahl(100 * zeile['eps'], 1)} % (ε · T = {zahl(zeile['eps_T'], 1)}): Regret {zahl(zeile['regret'])}, "
            f"Schranke T² · ε = {zahl(zeile['schranke'])}, Regret geteilt durch ε · T² = {zahl(zeile['regret_je_eps_T2'], 3)}. ")
    if zeile["eps_T"] < 1.0:
        return "info", kopf + "Weil ε · T unter 1 liegt, wächst der Regret noch ungefähr wie ε · T²/2: je mehr Schritte, desto stärker schlägt ein früher Fehler durch."
    if zeile["eps_T"] < 3.0:
        return "info", kopf + "Weil ε · T zwischen 1 und 3 liegt, ist die Falle wahrscheinlich, aber noch nicht sicher erreicht (bei ε · T = 3 zu etwa 95 %); der Regret wächst langsamer als ε · T²/2, aber noch nicht linear."
    return "info", kopf + "Weil ε · T mindestens 3 beträgt, ist die Falle zu etwa 95 % oder öfter erreicht, und der Regret wächst bei größerem T nur noch ungefähr linear (Kosten 1 je Schritt in der Falle); die Schranke ist dann sehr locker."


def verdict_gang(einbahn: bool, zeilen: list, eps_prozent: float) -> tuple:
    erste, letzte = zeilen[0], zeilen[-1]
    art = "Einbahn" if einbahn else "Sackgasse"
    text = (f"**{art}**, ε = {zahl(eps_prozent, 1)} %: Regret geteilt durch ε · T von {zahl(erste['je_eps_T'])} bei T = {erste['T']} auf {zahl(letzte['je_eps_T'])} bei T = {letzte['T']}; "
            f"u / T von {zahl(erste['u_je_T'], 2)} auf {zahl(letzte['u_je_T'], 2)}. ")
    if letzte["je_eps_T"] > 1.5 * erste["je_eps_T"]:
        return "warning", text + "Der Regret wächst deutlich schneller als ε · T: ein Fehler im Stichgang lässt sich nicht mehr gutmachen, jeder weitere Schritt kostet."
    return "info", text + "Der Regret wächst ungefähr wie ε · T, nicht schneller: ein Fehler in einem Stichgang lässt sich durch den Rückweg gutmachen."


def verdict_gang_lerner(zeilen: list) -> tuple:
    """Zusammenfassung der gelernten Lerner im Gang: je Lerner Faktor und Regret."""
    teile = []
    for z in zeilen:
        teile.append(f"{z['name']}: Fehlerrate {prozent(z['rate_experte'])} gegen {prozent(z['rate_lerner'])}, Regret {zahl(z['regret'])}")
    return "info", f"**Sackgasse**, 3 Läufe des Experten, Mittel über {zeilen[0]['n']} feste Zufalls-Seeds (Experte erzielt {zahl(zeilen[0]['rueckgabe_experte'])}): " + "; ".join(teile) + "."
