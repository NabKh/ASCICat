"""
Prepare the CS4 OER oxide dataset from Tran et al. (2024) Nanoscale.

Source: Tables 1-7 of the Supplementary Material for
"Rational design of nanoscale stabilized oxide catalysts for OER with OC22"
R. Tran, L. Huang, Y. Zi et al., Nanoscale 16, 17090-17101 (2024).
DOI: 10.1039/D4NR01390E   |   arXiv: 2311.00784

190 oxide materials that passed the multi-scale screening funnel
(bulk Pourbaix, surface Pourbaix, nanoscale Pourbaix, overpotential,
metastability, and cost). Sorted by E_PBX ascending.

Columns:
  formula           – oxide composition
  space_group       – crystal space group
  n_facets          – number of facets on the Wulff shape
  eta_OER           – OER overpotential η (V), lower is better
  E_PBX             – Pourbaix decomposition energy (eV/atom), lower is more stable
  E_hull            – energy above convex hull (eV/atom), metastability
                      (metadata only; not used in scoring). Three Cmmm
                      ruthenate rows are blank: their source values were
                      impossible (negative) and await re-transcription.
  cost_USD_per_kg   – composition-weighted elemental cost (USD/kg) AS REPORTED
                      IN the Tran et al. (2024) screening (prices as of March
                      2021, their refs 6-8). This column is EXTERNAL input data, like
                      eta_OER and E_PBX; it is NOT recomputed by ASCICat's
                      bundled price engine (which does not cover every element
                      here, e.g. Hg/Se/Tl). ASCICat scores this column; it does
                      not generate it.
"""

import csv, pathlib

DATA = [
    # ── Table 1 (SI p.14) – sorted by E_PBX ──
    ("HgSeO4",       "Pmn2_1",     2, 0.18, 0.00, 0.00,   65.47),
    ("Ni(BiO3)2",    "P4_2/mnm",   4, 0.36, 0.00, 0.00,   20.88),
    ("Na2Se2O7",     "P-1",        2, 0.21, 0.00, 0.00,  110.43),
    ("Ag3O4",        "P2_1/c",     4, 0.33, 0.00, 0.00,  714.77),
    ("PbO2",         "P4_2/mnm",   2, 0.33, 0.00, 0.00,    2.41),
    ("Mg(BiO3)2",    "P4_2/mnm",   3, 0.52, 0.00, 0.00,   20.41),
    ("AgO",          "Cccm",       2, 0.49, 0.00, 0.00,  745.41),
    ("AgO",          "C2/c",       2, 0.51, 0.01, 0.01,  745.41),
    ("PbO2",         "Pbcn",       2, 0.56, 0.01, 0.01,    2.41),
    ("Co(BiO3)2",    "P4_2/mnm",   2, 0.33, 0.02, 0.02,   24.34),
    ("AgO",          "P2_1/c",     3, 0.50, 0.04, 0.04,  745.41),
    ("Bi4O7",        "P-1",        2, 0.22, 0.04, 0.00,   22.67),
    ("FeCo9O20",     "P1",         4, 0.41, 0.06, 0.07,   31.63),
    ("Ag2SeO4",      "Fddd",       2, 0.40, 0.07, 0.00,  547.23),
    ("Bi3SbO7",      "P1",         6, 0.40, 0.07, 0.00,   20.85),
    ("CaBi4O9",      "P2/c",       2, 0.37, 0.07, 0.00,   21.36),
    ("Li(CoO2)8",    "P1",         4, 0.46, 0.08, 0.03,   34.60),
    ("LiSbO3",       "Pnna",       2, 0.61, 0.09, 0.00,   10.82),
    ("CoAgO3",       "R-3",        2, 0.31, 0.09, 0.09,  444.63),
    ("AgSnO3",       "Cmmm",       2, 0.49, 0.09, 0.09,  350.79),
    # ── Table 2 (SI p.15) ──
    ("Na(CoO2)3",    "C2/m",       3, 0.42, 0.10, 0.00,   51.61),
    ("Ce9YO20",      "P1",         2, 0.71, 0.10, 0.02,  266.60),
    ("Ce4SnO10",     "R-3m",       2, 0.59, 0.11, 0.07,  239.03),
    ("Ag6Mo10O33",   "P-1",        3, 0.55, 0.11, 0.02,  278.69),
    ("CdGe2O5",      "P1",         2, 0.42, 0.11, 0.01,  625.43),
    ("CuMoO4",       "P1",         6, 0.46, 0.13, 0.02,   21.29),
    ("ReAgO4",       "I4_1/a",     2, 0.49, 0.13, 0.00, 1737.20),
    ("CuMoO4",       "P1_b",       3, 0.63, 0.15, 0.04,   21.29),
    ("Ce2Mo4O15",    "P-1",        4, 0.46, 0.16, 0.02,  126.84),
    ("Ca(CuO2)2",    "Pbcm",       2, 0.60, 0.16, 0.02,    6.91),
    ("Cu3Mo2O9",     "P1",         2, 0.55, 0.18, 0.03,   19.31),
    ("Ti2CoO5",      "Cmcm",       2, 0.58, 0.19, 0.00,   18.83),
    ("TlCoO3",       "R-3",        2, 0.41, 0.19, 0.05, 3950.09),
    ("Mn(SbO3)2",    "P321",       2, 0.48, 0.20, 0.00,    9.84),
    ("CuWO4",        "P-1",        2, 0.39, 0.20, 0.08,   23.40),
    ("NiBiO3",       "Pnma",       2, 0.50, 0.21, 0.04,   20.66),
    ("Fe(Bi5O8)5",   "P23",        2, 0.70, 0.21, 0.03,   22.66),
    ("Cu3(SbO3)4",   "Im3",        2, 0.37, 0.21, 0.02,   10.76),
    ("Bi2O3",        "P2_1/c",     2, 0.52, 0.22, 0.00,   23.01),
    ("Cr2Ag2O7",     "P1",         3, 0.52, 0.22, 0.02,  430.56),
    ("Cr2Ag2O7",     "P-1",        3, 0.43, 0.22, 0.03,  430.56),
    ("AlTlO3",       "Pnma",       2, 0.55, 0.22, 0.08, 4391.10),
    ("LiAgO2",       "C2/m",       2, 0.39, 0.22, 0.02,  629.44),
    # ── Table 3 (SI p.16) ──
    ("Nb2Cu3O8",     "P1",         3, 0.36, 0.23, 0.00,   19.94),
    ("Cd(CoO2)2",    "Pmmn",       2, 0.43, 0.23, 0.00,   22.61),
    ("Bi2O3",        "Pbcn",       3, 0.40, 0.24, 0.02,   23.01),
    ("Ag2BiO3",      "Pnna",       3, 0.34, 0.24, 0.00,  401.94),
    ("K(CoO2)2",     "P2_1",       3, 0.51, 0.24, 0.00,  205.67),
    ("ZnCoO3",       "C2/c",       2, 0.49, 0.25, 0.06,   19.81),
    ("Li(Bi3O5)4",   "I23",        2, 0.47, 0.25, 0.08,   22.74),
    ("CoAgO2",       "P6_3/mmc",   2, 0.47, 0.26, 0.00,  480.17),
    ("Cu(BiO2)2",    "P4/ncc",     3, 0.41, 0.26, 0.01,   20.85),
    ("CdCoO3",       "C2/c",       2, 0.46, 0.28, 0.05,   16.08),
    ("Cd2PbO4",      "Pbam",       3, 0.22, 0.29, 0.00,    2.59),
    ("Ag2GeO3",      "P2_12_12_1", 2, 0.62, 0.29, 0.00,  862.25),
    ("MnMoO5",       "P1",         2, 0.56, 0.30, 0.00,   18.68),
    ("ScCoO3",       "P2_1/c",     2, 0.34, 0.30, 0.06, 1045.31),
    ("Mn(SeO3)2",    "P2_1/c",     4, 0.35, 0.31, 0.00,   75.94),
    ("Cr3AgO8",      "C2/m",       2, 0.62, 0.32, 0.00,  240.23),
    ("InCoO3",       "Pnma",       2, 0.58, 0.32, 0.07,  387.34),
    ("Ca(FeO2)2",    "Pm",         2, 0.59, 0.33, 0.01,    1.90),
    ("MnO2",         "Pnma",       2, 0.41, 0.33, 0.00,    2.41),
    ("TiAg2O3",      "C2/c",       2, 0.47, 0.33, 0.04,  594.55),
    ("CoPbO3",       "R3",         3, 0.36, 0.34, 0.03,   11.78),
    ("CaBiO3",       "P2_1/c",     3, 0.35, 0.34, 0.00,   18.94),
    ("Tl3Co3O8",     "P1",         2, 0.50, 0.35, 0.07, 4018.88),
    # ── Table 4 (SI p.17) ──
    ("SrBiO3",       "P2_1/c",     3, 0.39, 0.35, 0.00,   16.06),
    ("Ce11O20",      "P1",         4, 0.32, 0.35, 0.00,  290.42),
    ("NaBi5O8",      "P-1",        3, 0.52, 0.35, 0.03,   27.24),
    ("TlBiO4",       "Cmmm",       2, 0.33, 0.36, 0.00, 2580.81),
    ("Cu4Se3O10",    "P1",         2, 0.52, 0.36, 0.02,   57.57),
    ("BaBiO3",       "P2_1/c",     2, 0.63, 0.36, 0.00,   13.87),
    ("Ce2(GeO3)3",   "P-1",        2, 0.55, 0.36, 0.05,  645.52),
    ("CdSe2O5",      "C2/c",       2, 0.66, 0.36, 0.00,   67.37),
    ("AgBiO2",       "P2_1/m",     3, 0.55, 0.36, 0.00,  279.98),
    ("Zn(BiO2)2",    "P-1",        3, 0.43, 0.36, 0.07,   20.03),
    ("CuSeO3",       "P2_1/c",     4, 0.41, 0.37, 0.03,   64.44),
    ("Cu2SeO4",      "P2_1/c",     4, 0.38, 0.37, 0.03,   47.88),
    ("CdSeO3",       "Pnma",       4, 0.49, 0.37, 0.01,   50.04),
    ("FeSnO3",       "P1",         2, 0.51, 0.38, 0.00,   18.17),
    ("CoGeO3",       "C2/c",       3, 0.50, 0.38, 0.06,  604.48),
    ("Hg2MoO4",      "C2/c",       2, 0.26, 0.38, 0.01,   45.80),
    ("CdIn2O4",      "Imma",       2, 0.46, 0.38, 0.08,  408.44),
    ("BaTl2O4",      "Pnma",       3, 0.54, 0.38, 0.00, 4021.08),
    ("Cr(SbO3)2",    "Pnnm",       2, 0.39, 0.38, 0.06,   10.88),
    ("Li3BiO4",      "P2/c",       2, 0.41, 0.38, 0.00,   18.93),
    ("SrSe2O5",      "P-1",        3, 0.25, 0.39, 0.00,   71.87),
    ("Ca2Se3O8",     "P-1",        2, 0.70, 0.39, 0.00,   79.44),
    # ── Table 5 (SI p.18) ──
    ("Cd6(CoO3)5",   "R32",        2, 0.39, 0.39, 0.09,   14.84),
    ("Ag2SeO3",      "P2_1/c",     3, 0.29, 0.40, 0.00,  572.64),
    ("BaSe2O5",      "P2_1/c",     2, 0.66, 0.40, 0.00,   62.17),
    ("LuCoO3",       "Pnma",       2, 0.56, 0.40, 0.03, 4666.55),
    ("Ag4GeO4",      "P-1",        6, 0.52, 0.40, 0.01,  835.50),
    ("CuReO4",       "P1",         4, 0.33, 0.40, 0.06, 1690.40),
    ("Co11CuO16",    "P2/m",       2, 0.56, 0.40, 0.06,   36.39),
    ("CoSe2O5",      "Pbcn",       2, 0.40, 0.41, 0.00,   88.84),
    ("Co5SbO8",      "R-3m",       2, 0.49, 0.41, 0.00,   32.16),
    ("NaTlO2",       "I4_1/amd",   2, 0.49, 0.41, 0.02, 4751.26),
    ("MgIn2O4",      "Imma",       2, 0.42, 0.41, 0.02,  521.03),
    ("Li7Co5O12",    "C2/m",       4, 0.38, 0.41, 0.03,   30.17),
    ("Hg2WO4",       "C2/c",       2, 0.68, 0.42, 0.00,   43.49),
    ("CuReO4",       "P1_b",       3, 0.56, 0.42, 0.08, 1690.40),
    ("Sn2Ge2O7",     "P-1",        2, 0.55, 0.42, 0.06,  442.22),
    ("MnTlO3",       "Pnma",       5, 0.20, 0.42, 0.05, 3991.79),
    ("Ag2HgO2",      "P4_322",     3, 0.47, 0.43, 0.00,  435.93),
    ("Co2NiO4",      "Imma",       2, 0.50, 0.43, 0.09,   30.91),
    ("Ba8(Bi2O7)3",  "P-1",        6, 0.46, 0.43, 0.00,   12.29),
    ("AgSbO4",       "Cmmm",       3, 0.32, 0.44, 0.00,  320.88),
    ("MnTlO3",       "P-1",        3, 0.36, 0.44, 0.07, 3991.79),
    ("Ca(CoO2)2",    "Pnma",       2, 0.32, 0.44, 0.00,   29.47),
    ("Tl2SeO4",      "Pnma",       3, 0.58, 0.45, 0.00, 4467.30),
    ("Tl2SeO4",      "P2_12_12_1", 4, 0.52, 0.45, 0.00, 4467.30),
    ("CaSeO3",       "Pnma",       2, 0.60, 0.45, 0.01,   71.04),
    # ── Table 6 (SI p.19) ──
    ("CdCu2O3",      "Pmmn",       2, 0.50, 0.46, 0.04,    5.78),
    ("CuSbO4",       "Cmmm",       2, 0.36, 0.47, 0.00,   10.18),
    ("YMn2O5",       "Pbam",       2, 0.54, 0.47, 0.00,   11.56),
    ("Cu2W2O7",      "P1",         2, 0.43, 0.47, 0.10,   23.94),
    ("Ca3WO6",       "P2_1/c",     2, 0.49, 0.47, 0.02,   18.40),
    ("YCoO3",        "P2_1/c",     2, 0.52, 0.48, 0.01,   30.52),
    ("ZnCu2O3",      "Pmmn",       3, 0.42, 0.48, 0.10,    6.44),
    ("CuNiO2",       "C2/m",       2, 0.40, 0.49, 0.07,   11.60),
    ("MnBiO3",       "Pnma",       3, 0.51, 0.50, 0.03,   17.78),
    # ── Table 7 (SI p.20) – E_PBX > 0.5, nanoscale-stabilized ──
    ("Cr2WO6",       "P4_2/mnm",   2, 0.25, 0.52, 0.00,   20.20),
    ("TlCuO2",       "R-3m",       2, 0.43, 0.52, 0.05, 4091.65),
    ("Y(FeO2)2",     "P-1",        2, 0.53, 0.54, 0.01,   11.23),
    ("Sr2Tl2O5",     "P2_1/c",     2, 0.37, 0.55, 0.00, 3694.92),
    ("ZrCoO3",       "P1",         3, 0.46, 0.55, 0.10,   32.83),
    ("TiVO4",        "P2_1",       2, 0.58, 0.56, 0.02,  120.33),
    ("HfFeO3",       "Pnma",       2, 0.53, 0.56, 0.02,  120.33),
    ("Mn4CuO8",      "C2/m",       3, 0.39, 0.56, 0.07,    3.51),
    ("CoCu2O3",      "Pmmn",       3, 0.42, 0.57, 0.07,   18.94),
    ("MnSe2O5",      "Pbcn",       2, 0.50, 0.58, 0.00,   79.93),
    ("CrMoO4",       "Cmmm",       2, 0.42, 0.59, 0.00,   21.89),
    ("KMn2O4",       "P-1",        2, 0.47, 0.60, 0.00,  185.55),
    ("Ba2Tl2O5",     "Pnma",       2, 0.34, 0.60, 0.00, 3213.59),
    ("LuMnO3",       "Pnma",       3, 0.54, 0.61, 0.05, 4722.98),
    ("TiMnO3",       "R3",         2, 0.28, 0.62, 0.00,    5.36),
    ("KBiO2",        "C2/c",       2, 0.27, 0.62, 0.00,  158.83),
    ("Na5ReO6",      "C2/m",       2, 0.30, 0.62, 0.00, 1406.49),
    ("CuTeO4",       "Cmmm",       3, 0.54, 0.63, 0.00,  177.66),
    ("ScCrO3",       "Pnma",       2, 0.46, 0.63, 0.04, 1077.47),
    ("Ta2CrO6",      "P4_2/mnm",   2, 0.56, 0.64, 0.01,  109.26),
    ("MnSnO3",       "R3",         2, 0.43, 0.65, 0.00,   18.71),
    ("Li4PbO4",      "Cmcm",       2, 0.66, 0.65, 0.00,    2.61),
    ("VSbO4",        "Cmmm",       2, 0.44, 0.66, 0.02,   87.80),
    ("ScCuO2",       "R-3m",       2, 0.41, 0.66, 0.00, 1112.09),
    ("Mn2BeO4",      "Pnma",       3, 0.32, 0.66, 0.04,   24.36),
    ("AlCuO2",       "P6_3/mmc",   2, 0.48, 0.67, 0.00,    6.28),
    ("TiCu3O4",      "P2_1/c",     2, 0.38, 0.68, 0.07,    8.46),
    ("Ag2PbO2",      "C2/c",       3, 0.43, 0.70, 0.00,  406.97),
    ("LuCrO3",       "Pnma",       2, 0.43, 0.71, 0.00, 4774.87),
    ("VSeO4",        "P2_1/c",     2, 0.46, 0.72, 0.00,  157.65),
    ("Ag3RuO4",      "P4_122",     2, 0.60, 0.72, 0.07, 5554.14),
    ("GePb5O7",      "Pbca",       2, 0.68, 0.72, 0.01,   88.53),
    ("VCrO4",        "Cmcm",       2, 0.32, 0.73, 0.01,  116.99),
    ("TlTeO4",       "Cmmm",       2, 0.50, 0.74, 0.00, 3210.31),
    ("MnSeO3",       "P2_1/c",     2, 0.44, 0.75, 0.00,   64.79),
    ("Li3BiO3",      "P1",         2, 0.52, 0.75, 0.00,   19.85),
    ("VZn2O4",       "Imma",       2, 0.47, 0.75, 0.02,   79.05),
    ("Fe10O11",      "P-1",        3, 0.50, 0.77, 0.05,    0.88),
    # ── Table 8 (SI p.21) – E_PBX ≥ 0.80, most unstable candidates ──
    ("Tl2SnO3",      "Pnma",       2, 0.60, 0.80, 0.00, 4269.57),
    ("ScMn2O4",      "C2/m",       3, 0.29, 0.84, 0.03,  712.73),
    ("ZrMnO3",       "R3",         2, 0.50, 0.84, 0.03,   18.24),
    ("Li(CuO)2",     "Pnma",       2, 0.52, 0.85, 0.00,    8.03),
    ("Fe17O18",      "P1",         2, 0.52, 0.86, 0.04,    0.86),
    ("K6Co2O7",      "P2_1/c",     4, 0.36, 0.87, 0.00,  519.06),
    ("Cr2NiO4",      "P1",         3, 0.38, 0.88, 0.04,    9.96),
    ("YCuO2",        "P6_3/mmc",   2, 0.38, 0.94, 0.00,   18.75),
    ("Mn2SnO4",      "Imma",       3, 0.42, 0.94, 0.00,   14.72),
    ("MnCuO2",       "P1",         2, 0.58, 0.94, 0.00,    5.41),
    ("YCuO2",        "R3m",        2, 0.38, 0.94, 0.00,   18.75),
    ("Mn23FeO32",    "P1",         2, 0.28, 0.95, 0.01,    2.27),
    ("SrCr2O4",      "Pmmn",       3, 0.62, 0.98, 0.00,    4.97),
    ("KSnO2",        "P1",         2, 0.19, 0.98, 0.02,  226.98),
    ("CdRuO4",       "Cmmm",       2, 0.53, 0.99, "",    8784.84),
    ("Co(SbO2)2",    "P4_2/mbc",   2, 0.66, 0.99, 0.00,   18.42),
    ("Mn2CrO4",      "Cc",         2, 0.37, 1.04, 0.00,    4.02),
    ("Na2Sb4O7",     "C2/c",       2, 0.35, 1.05, 0.00,   29.14),
    ("CeCrO3",       "Pnma",       2, 0.29, 1.05, 0.05,  206.93),
    ("Na2Co2O3",     "P2_1/c",     4, 0.30, 1.07, 0.00,   83.99),
    ("NaSb5O8",      "P1",         3, 0.52, 1.09, 0.00,   19.53),
    ("RuPbO4",       "Cmmm",       2, 0.64, 1.12, "",    6548.46),
    ("SnRuO4",       "Cmmm",       2, 0.32, 1.14, "",    8602.47),
    ("Ti(SnO2)2",    "P4_2/mbc",   2, 0.48, 1.15, 0.00,   24.39),
    ("LiMn3O4",      "P1",         2, 0.63, 1.26, 0.02,    2.37),
    ("K2PbO2",       "P1",         2, 0.55, 1.31, 0.00,  248.19),
    ("Mn2NiO3",      "Immm",       2, 0.47, 1.34, 0.08,    6.73),
    ("Mn3NiO4",      "Cmmm",       2, 0.54, 1.44, 0.09,    5.63),
    ("BaMn2O3",      "Imma",       2, 0.62, 1.66, 0.00,    1.38),
    ("CaMn7O8",      "C2/m",       2, 0.48, 1.66, 0.03,    2.48),
]

HEADER = [
    "formula", "space_group", "n_facets",
    "eta_OER", "E_PBX", "E_hull", "cost_USD_per_kg",
]

# Data-integrity guard: E_hull is energy *above* the convex hull, so it must be
# >= 0 (or blank where the source value is unrecoverable). Three Cmmm ruthenate
# rows in the original transcription carried impossible negative E_hull values
# (-6.31, -6.84, -7.30 eV/atom) and are recorded as missing pending
# re-transcription from the Tran et al. (2024) SI. E_hull is metadata only and
# is NOT used in scoring, so this does not affect any ranking.
for _row in DATA:
    _e_hull = _row[5]
    assert _e_hull == "" or _e_hull >= 0, (
        f"impossible E_hull (must be >= 0) in {_row[0]}: {_e_hull}"
    )

out = pathlib.Path(__file__).with_name("oer_oxides_tran2024.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(HEADER)
    for row in DATA:
        w.writerow(row)

print(f"Wrote {len(DATA)} rows to {out}")
