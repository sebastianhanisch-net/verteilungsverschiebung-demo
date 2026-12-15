"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

GROESSE_MIN, GROESSE_MAX, DEFAULT_GROESSE = 6, 12, 10        # Kantenlänge des quadratischen Rasters
REGAL_MIN, REGAL_MAX, DEFAULT_REGAL = 10, 35, 22              # Wahrscheinlichkeit je Feld, ein Regal zu sein, in Prozent
SEED_MAX, DEFAULT_SEED = 999999, 1
RUTSCHEN_MIN, RUTSCHEN_MAX, DEFAULT_RUTSCHEN = 0, 20, 0      # Rutschwahrscheinlichkeit p in Prozent
LAEUFE_MIN, LAEUFE_MAX, DEFAULT_LAEUFE = 1, 11, 1            # Zahl der Experten-Läufe, aus denen gelernt wird

# Lerner als Index (damit der Permalink eine Zahl ist): 0 Tabelle, 1 1-NN, 2 bis 9 Baum der Tiefe 1 bis 8
LERNER_MIN, LERNER_MAX, DEFAULT_LERNER = 0, 9, 4
LERNER_NAMEN = ("Tabelle", "1-NN") + tuple(f"Baum, Tiefe {d}" for d in range(1, 9))
VERGLEICHS_LERNER = (0, 1, 4, 6)                              # Tabelle, 1-NN, Baum Tiefe 3 und 5: die Zeilen der Schrankentabelle

EPS_MIN, EPS_MAX, DEFAULT_EPS = 0.1, 20.0, 1.0               # Fehlerrate ε der Kette und des Gangs in Prozent je Schritt
KETTE_MIN, KETTE_MAX, DEFAULT_KETTE = 5, 200, 40             # Länge T der Kette
GANG_SACKGASSE, GANG_EINBAHN = 0, 1
GANG_NAMEN = ("Sackgasse (man kommt zurück)", "Einbahn (kein Zurück)")
DEFAULT_GANG = GANG_SACKGASSE

SWEEP_SEEDS = tuple(range(100000, 100040))                    # feste Labyrinthe aller Streuungs-Messungen: nie ein einzelner Seed als Befund
DEMO_SEED_VERSATZ = 1_000_000                                 # die Demonstrationen eines Labyrinths ziehen aus Zufalls-Seed + Versatz
GANG_P = 0.05                                                 # Rutschen im Gang
GANG_LAENGEN = (8, 12, 20, 32, 48, 80)                        # Länge des Hauptgangs in den Längenreihen; T = 6 · Länge
GANG_LERNER_LAENGE = 20                                       # Gang der gelernten Lerner (T = 120)
GANG_LERNER_LAEUFE = 3                                        # Läufe des Experten für die Lerner im Gang
GANG_LERNER = (0, 1, 6)                                       # Tabelle, 1-NN, Baum Tiefe 5

COLOR_EXPERTE = "#1f3a5f"
COLOR_LERNER = "#C0392B"
COLOR_RICHTIG = "#2F6B65"
COLOR_LINE = "#4c78a8"
COLOR_SCHRANKE = "rgba(120,120,120,0.9)"
COLOR_REGAL = "#8d6e63"
COLOR_FREI = "#f4f1ea"

PRESETS = {
    "Standardfall: flacher Baum": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "laeufe": 1, "lerner": 4,
        "eps": DEFAULT_EPS, "kette": DEFAULT_KETTE, "gang": GANG_SACKGASSE,
    },
    "Mit Rutschen (10 %): Tabelle": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "laeufe": 1, "lerner": 0,
        "eps": DEFAULT_EPS, "kette": DEFAULT_KETTE, "gang": GANG_SACKGASSE,
    },
    "Lange Kette (ε · T = 8)": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "laeufe": 1, "lerner": 4,
        "eps": 4.0, "kette": 200, "gang": GANG_SACKGASSE,
    },
    "Einbahn statt Sackgasse": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "laeufe": 1, "lerner": 4,
        "eps": 3.0, "kette": DEFAULT_KETTE, "gang": GANG_EINBAHN,
    },
}
PRESET_HELP = {
    "Standardfall: flacher Baum": "Ein Entscheidungsbaum der Tiefe 3 lernt aus einem Lauf des Experten im Labyrinth ohne Rutschen. Die Karten zeigen, wo Experte und Lerner sich aufhalten.",
    "Mit Rutschen (10 %): Tabelle": "Mit Rutschen kommt auch der Experte vom Weg ab; die Tabelle wählt auf Feldern, die sie nie sah, zufällig.",
    "Lange Kette (ε · T = 8)": "Fehlerrate 4 % je Schritt, 200 Schritte: ε · T liegt weit über 1, der Regret wächst nur noch linear und bleibt weit unter der Schranke T² · ε.",
    "Einbahn statt Sackgasse": "Im Gang mit Stichgängen gibt es keinen Weg zurück (Fehlerrate 3 %): ein falscher Schritt in einen Stichgang kostet bis zum Horizont.",
}
