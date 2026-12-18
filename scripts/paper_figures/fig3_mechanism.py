#!/usr/bin/env python3
"""Generate Figure 3 (fig3_mechanism.pdf).

Self-contained: every plotted value is stored in DATA below and the PDF is
written next to this script.

Every data point and 95% patient-clustered bootstrap confidence interval was
copied from these MODALENS run records (names only, nothing is read at run time):
  1. Panel a (62-layer visual margin shift, 293 patients, 2,000 draws):
     20261124T195409Z-mimic-cxr-layer-drift-delta-m-3a198ec3-seed0
  2. Panel b (report-to-image attention ratio across layers 0 to 61, n=400,
     282 patients; certain n=207, hedged n=193):
     20261124T211540Z-mimic-cxr-mit5a-soft-attn-rl-3a198ec3-seed0
  3. Panel c (report-token attention knockout sweep and arms, n=400,
     282 patients, 300 decisive):
     20260906T125323Z-mimic-report-knockout-6d151be2-seed0 (knockout_curve.csv)
     20261124T211540Z-mimic-cxr-mit5a-soft-attn-rl-3a198ec3-seed0
  4. Panel d (layer-41 cosine distance between original- and swapped-image
     states, n=400, 282 patients):
     20261125T000723Z-mimic-cxr-nla-l41-verbalization-3a198ec3-seed0
     20261205T001142Z-mimic-cxr-w6-g8-mech-mit6-27b-8d2ba3b6-seed0
  5. Panel e (layer-41 verbalization probe and attention over layers 23 to 41
     with and without Counterfactual LoRA, n=400, 282 patients):
     20261125T000723Z-mimic-cxr-nla-l41-verbalization-3a198ec3-seed0
     20261205T001142Z-mimic-cxr-w6-g8-mech-mit6-27b-8d2ba3b6-seed0
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

# One colour per condition, shared across the figures
# (constant names are historical; the hex values are the shared palette).
BLUE = "#1D5FB8"        # without report (image only)
RED = "#D9532F"         # with report
GREEN = "#0D9488"       # mitigation (Counterfactual LoRA)
GREY = "#4B5563"        # secondary text
GREY_DARK = "#64748B"   # axes and ticks
GREY_LIGHT = "#94A3B8"  # reference lines that are not a data series
NEUTRAL_DARK = "#475569"   # dark slate: primary knockout bar
NEUTRAL_MID = "#94A3B8"    # mid slate: secondary control curve
NEUTRAL_LIGHT = "#CBD5E1"  # light slate: secondary knockout bars
INK = "#111827"         # all primary text
GRID = "#E5E7EB"
BAND = "#F1F5F9"        # layers 22 to 27

DATA = {'drift': {'minus_r_logit': {'point': [0.21179, 0.21184, 0.20994, 0.16192, 0.16326, 0.21065, 0.20109, 0.19301, 0.19092, 0.21354, 0.22796, 0.41969, 0.45507, 0.29229, 0.20523, 0.08764, 0.07612, 0.07476, 0.0851, 0.07091, 0.05856, 0.05562, 0.05083, 0.04404, 0.03475, 0.04877, 0.05592, 0.08174, 0.15177, 0.16958, 0.3555, 0.51974, 0.60045, 0.66136, 1.2374, 1.42217, 1.58457, 1.90496, 2.53401, 2.94026, 2.70417, 2.98788, 2.81404, 2.57957, 2.25851, 4.45365, 4.59245, 5.82599, 6.12263, 5.93139, 5.94935, 5.55357, 6.22947, 6.08823, 5.4425, 4.85876, 4.20135, 3.61648, 2.9383, 2.66921, 2.37186, 2.33027], 'low': [0.20403, 0.20509, 0.20106, 0.15412, 0.15596, 0.2016, 0.19185, 0.18387, 0.18156, 0.2052, 0.21048, 0.3871, 0.42419, 0.27488, 0.18962, 0.0822, 0.07171, 0.07004, 0.0771, 0.06547, 0.05388, 0.05169, 0.04683, 0.04043, 0.03209, 0.04526, 0.05323, 0.07828, 0.14495, 0.16216, 0.33992, 0.49698, 0.57418, 0.63212, 1.17985, 1.35498, 1.50917, 1.81346, 2.41553, 2.80078, 2.57683, 2.84732, 2.68339, 2.46037, 2.15277, 4.24837, 4.38042, 5.55666, 5.8392, 5.6542, 5.66978, 5.29273, 5.93191, 5.80095, 5.19204, 4.63828, 4.01028, 3.45041, 2.80481, 2.5466, 2.26555, 2.22639], 'high': [0.21993, 0.21877, 0.2194, 0.17032, 0.17072, 0.22009, 0.21063, 0.2027, 0.2005, 0.22181, 0.24523, 0.4513, 0.48666, 0.31163, 0.22155, 0.09301, 0.08033, 0.0794, 0.09258, 0.07619, 0.06308, 0.05943, 0.05469, 0.04757, 0.03726, 0.05222, 0.05866, 0.08517, 0.15931, 0.17741, 0.37174, 0.54338, 0.62723, 0.6911, 1.29601, 1.48966, 1.66032, 1.99539, 2.65464, 3.08382, 2.83573, 3.1343, 2.95007, 2.7044, 2.36608, 4.66769, 4.81417, 6.1096, 6.42178, 6.22229, 6.24056, 5.82501, 6.5359, 6.38626, 5.70606, 5.09057, 4.40145, 3.78751, 3.07534, 2.79658, 2.48309, 2.43985]}, 'plus_r_logit': {'point': [0.12804, 0.16261, 0.20614, 0.15301, 0.13498, 0.17693, 0.19541, 0.19129, 0.17859, 0.19496, 0.18233, 0.3257, 0.30812, 0.1693, 0.14938, 0.06974, 0.05697, 0.06489, 0.08445, 0.06156, 0.05346, 0.04463, 0.04613, 0.04122, 0.04037, 0.03824, 0.03967, 0.04119, 0.05764, 0.06879, 0.10892, 0.14517, 0.18046, 0.19283, 0.32102, 0.34604, 0.41266, 0.52184, 0.69357, 0.80592, 0.75106, 0.82451, 0.79844, 0.75993, 0.67853, 1.35654, 1.36164, 1.8109, 1.90871, 1.87603, 1.84517, 1.7583, 1.93049, 1.91735, 1.75994, 1.66211, 1.39586, 1.19879, 0.96579, 0.85083, 0.74704, 0.71404], 'low': [0.12169, 0.15797, 0.1933, 0.14264, 0.12632, 0.16524, 0.17975, 0.17547, 0.16626, 0.18498, 0.17024, 0.30199, 0.28853, 0.1615, 0.13747, 0.06527, 0.05397, 0.06119, 0.07536, 0.05706, 0.04874, 0.04109, 0.04125, 0.03779, 0.03616, 0.03488, 0.0367, 0.03893, 0.05491, 0.06599, 0.10427, 0.13861, 0.17228, 0.18375, 0.3042, 0.32785, 0.39079, 0.49451, 0.65489, 0.7611, 0.70991, 0.77892, 0.75537, 0.71893, 0.64242, 1.28259, 1.28779, 1.71424, 1.80669, 1.77578, 1.74723, 1.66622, 1.82793, 1.81556, 1.66687, 1.57633, 1.32425, 1.13852, 0.91913, 0.80953, 0.71139, 0.67936], 'high': [0.13472, 0.16734, 0.219, 0.16339, 0.14411, 0.1889, 0.21074, 0.20705, 0.19164, 0.20482, 0.19398, 0.34834, 0.32742, 0.1774, 0.16094, 0.07432, 0.05995, 0.06844, 0.09295, 0.066, 0.05811, 0.04804, 0.05085, 0.04464, 0.04427, 0.04133, 0.04246, 0.04325, 0.06039, 0.07174, 0.11364, 0.15228, 0.1896, 0.20279, 0.3389, 0.36555, 0.43639, 0.55153, 0.73424, 0.85336, 0.79516, 0.8731, 0.84474, 0.80444, 0.71723, 1.43694, 1.44231, 1.91645, 2.02124, 1.98637, 1.95263, 1.85973, 2.04295, 2.02739, 1.86142, 1.75617, 1.47368, 1.26391, 1.01735, 0.89619, 0.78607, 0.75163]}, 'plus_r_tuned': {'point': [0.06659, 0.09401, 0.12746, 0.08913, 0.06393, 0.07612, 0.07745, 0.09259, 0.07882, 0.08713, 0.07443, 0.17788, 0.08505, 0.11038, 0.09572, 0.04545, 0.0682, 0.03966, 0.05002, 0.05246, 0.07976, 0.05151, 0.04902, 0.04017, 0.03726, 0.04066, 0.10211, 0.07532, 0.0686, 0.0631, 0.11112, 0.14678, 0.16756, 0.15637, 0.23727, 0.25293, 0.29087, 0.33659, 0.44208, 0.49873, 0.44013, 0.53115, 0.45271, 0.4931, 0.47291, 0.7662, 0.7844, 1.03486, 1.04381, 0.97501, 0.98659, 0.97406, 1.06956, 0.9776, 0.8552, 0.81988, 0.74875, 0.59416, 0.57137, 0.47977, 0.43749, 2.36996], 'low': [0.06368, 0.09186, 0.12114, 0.08474, 0.06096, 0.07171, 0.07248, 0.08525, 0.07287, 0.08362, 0.06976, 0.15992, 0.0822, 0.10096, 0.08892, 0.04329, 0.06233, 0.03846, 0.04671, 0.04977, 0.07389, 0.05004, 0.04809, 0.03823, 0.03521, 0.03841, 0.09424, 0.07129, 0.06653, 0.06068, 0.10723, 0.14119, 0.16037, 0.14995, 0.22659, 0.23986, 0.27756, 0.32074, 0.41865, 0.47259, 0.41681, 0.50315, 0.42862, 0.46855, 0.44847, 0.72425, 0.74316, 0.98026, 0.98748, 0.92206, 0.93256, 0.92145, 1.0107, 0.92563, 0.81037, 0.77789, 0.71096, 0.56494, 0.54293, 0.45577, 0.41584, 2.25715], 'high': [0.06972, 0.09643, 0.13398, 0.09356, 0.06702, 0.0805, 0.08255, 0.09979, 0.08493, 0.09066, 0.07896, 0.19481, 0.08798, 0.11931, 0.10248, 0.0477, 0.07366, 0.04078, 0.05316, 0.05512, 0.08542, 0.05299, 0.04991, 0.04215, 0.03918, 0.04282, 0.10957, 0.07899, 0.07075, 0.06572, 0.1153, 0.15237, 0.17554, 0.16302, 0.24869, 0.26716, 0.30536, 0.35383, 0.46796, 0.52796, 0.46579, 0.56133, 0.47785, 0.52058, 0.50016, 0.8139, 0.83247, 1.0971, 1.10615, 1.03352, 1.04626, 1.03227, 1.13444, 1.03558, 0.90523, 0.86691, 0.79022, 0.6252, 0.60225, 0.50622, 0.46049, 2.49346]}}, 'rl': {'certain_ans': [1.5723, 2.2658, 4.8958, 2.8357, 9.241, 2.3487, 10.5673, 5.0242, 8.7281, 18.3768, 22.4111, 22.3461, 13.5533, 21.3369, 5.5207, 6.0475, 4.0452, 3.5575, 7.9007, 3.5062, 7.5308, 3.4643, 7.7379, 2.6148, 3.5904, 3.0657, 3.8105, 3.9196, 3.2655, 4.0756, 2.5758, 3.494, 3.6649, 3.4965, 2.0513, 3.1935, 1.2982, 2.4225, 1.7022, 1.1687, 2.5001, 3.8134, 0.77, 1.6407, 0.9023, 1.1035, 1.815, 1.863, 5.2983, 1.6617, 1.6631, 1.6955, 0.7774, 1.7643, 0.6074, 0.6978, 0.5169, 0.6214, 0.7548, 1.297, 0.7733, 0.9002], 'hedged_ans': [1.7269, 2.2837, 5.1712, 3.6644, 12.7429, 2.6047, 10.1719, 5.6586, 8.642, 18.2463, 23.3806, 24.4916, 13.5744, 22.2851, 5.6886, 6.2622, 4.4953, 4.0144, 8.5638, 3.7303, 8.2657, 4.0263, 8.0725, 2.9783, 3.8027, 3.3446, 4.286, 4.395, 3.4221, 4.8942, 2.8585, 3.9425, 4.1091, 3.7822, 2.5848, 3.7256, 1.3461, 2.763, 1.8319, 1.2561, 2.6103, 4.1851, 0.8216, 1.7651, 0.9393, 1.1458, 1.9239, 2.0815, 5.9554, 1.8315, 1.7895, 1.9548, 0.8416, 1.8865, 0.6632, 0.7255, 0.5645, 0.6525, 0.8369, 1.4453, 0.8455, 0.9627], 'certain_txt': [1.2753, 4.6475, 2.362, 1.9493, 1.4218, 1.8481, 4.7732, 2.8091, 4.3402, 4.1941, 4.8749, 6.3261, 6.3747, 5.131, 5.6028, 7.3511, 3.8119, 3.9253, 5.2811, 4.3057, 4.463, 3.3155, 2.7647, 2.6358, 2.7121, 2.8592, 3.4271, 2.8573, 2.3183, 2.5468, 2.6004, 2.837, 2.4681, 1.9744, 1.5083, 1.982, 1.2001, 2.2304, 1.7313, 0.9047, 2.2066, 3.1281, 1.5833, 0.9486, 0.7668, 1.282, 1.501, 2.223, 1.7705, 1.1023, 0.9287, 1.5316, 0.7785, 1.9935, 0.6337, 0.7987, 0.6608, 0.6763, 0.6417, 1.1448, 0.572, 0.6153], 'hedged_txt': [1.3763, 4.986, 2.4712, 1.9854, 1.5074, 2.0002, 4.8452, 2.9306, 4.4351, 4.3087, 4.795, 6.4664, 6.3433, 5.2452, 5.9187, 7.6044, 3.8253, 4.1407, 5.3739, 4.364, 4.5217, 3.3059, 2.7579, 2.8843, 2.7342, 2.9486, 3.5009, 3.041, 2.398, 2.8775, 2.6694, 2.9771, 2.5109, 2.1135, 1.5386, 2.1425, 1.2298, 2.3665, 1.7534, 0.9122, 2.3785, 3.5006, 1.6906, 0.9773, 0.7824, 1.3374, 1.5576, 2.507, 1.8648, 1.2064, 0.9691, 1.6283, 0.8262, 2.1391, 0.6584, 0.8542, 0.7066, 0.709, 0.6775, 1.2202, 0.6006, 0.6511], 'overall_ans_L22': 7.9401, 'early_summary': {'certain': {'n_cases': 207, 'L0_22_mean_report_mass_text_q': {'point': 0.11439300899062681, 'ci95_low': 0.11035814201944309, 'ci95_high': 0.11814665263082559}, 'L0_22_mean_image_mass_text_q': {'point': 0.036850430446885636, 'ci95_low': 0.0361281405817934, 'ci95_high': 0.0375841215448319}, 'L0_22_ratio_of_means_text_q': 3.104251635690041}, 'hedged': {'n_cases': 193, 'L0_22_mean_report_mass_text_q': {'point': 0.11678782936869983, 'ci95_low': 0.11288790308133816, 'ci95_high': 0.12084602575364882}, 'L0_22_mean_image_mass_text_q': {'point': 0.03523326877495775, 'ci95_low': 0.03473676535139105, 'ci95_high': 0.03579285143764737}, 'L0_22_ratio_of_means_text_q': 3.314703217423512}}}, 'ko_curve': {'report': {'layers': [0, 4, 8, 12, 16, 20, 22, 23, 24, 25, 26, 27, 28, 32, 36, 40, 44, 48, 52, 56, 60], 'point': [7.75, 8.75, 9.25, 10.75, 11.0, 12.25, 14.0, 13.25, 7.0, 6.5, 5.25, 3.75, 2.0, 2.25, 1.25, 1.5, 1.5, 2.25, 1.75, 1.75, 1.5], 'low': [5.25, 6.107, 6.684, 8.029, 8.189, 9.302, 10.831, 10.224, 4.623, 4.239, 3.194, 2.005, 0.743, 0.98, 0.25, 0.483, 0.483, 0.973, 0.506, 0.506, 0.484], 'high': [10.355, 11.634, 12.099, 13.793, 14.078, 15.561, 17.477, 16.711, 9.61, 9.004, 7.634, 5.68, 3.457, 3.866, 2.457, 2.865, 2.865, 3.912, 3.178, 3.178, 2.778]}, 'text_all': {'layers': [0, 4, 8, 12, 16, 20, 22, 23, 24, 25, 26, 27, 28, 32, 36, 40, 44, 48, 52, 56, 60], 'point': [1.0, 2.75, 0.25, 1.0, 3.25, 3.5, 9.25, 12.0, 10.0, 9.5, 14.0, 8.75, 3.25, 2.75, 1.25, 1.5, 1.75, 1.5, 2.0, 2.25, 1.75], 'low': [0.243, 1.235, 0.0, 0.244, 1.523, 1.737, 6.435, 8.933, 7.125, 6.753, 10.723, 6.112, 1.732, 1.241, 0.251, 0.49, 0.504, 0.487, 0.737, 0.976, 0.508], 'high': [2.041, 4.445, 0.769, 2.046, 5.089, 5.385, 12.276, 15.288, 13.065, 12.214, 17.691, 11.443, 5.122, 4.404, 2.421, 2.764, 3.085, 2.75, 3.526, 3.817, 3.053]}, 'image_matched': {'layers': [0, 4, 8, 12, 16, 20, 22, 23, 24, 25, 26, 27, 28, 32, 36, 40, 44, 48, 52, 56, 60], 'point': [2.0, 2.0, 2.0, 1.75, 1.75, 2.0, 2.5, 2.25, 2.5, 2.0, 2.0, 1.75, 1.75, 2.0, 1.75, 1.75, 1.5, 1.25, 1.25, 2.0, 1.5], 'low': [0.744, 0.741, 0.744, 0.511, 0.5, 0.741, 1.02, 0.797, 1.034, 0.744, 0.744, 0.506, 0.505, 0.742, 0.5, 0.506, 0.483, 0.248, 0.248, 0.743, 0.484], 'high': [3.509, 3.518, 3.509, 3.179, 3.194, 3.518, 4.219, 3.838, 4.177, 3.509, 3.509, 3.226, 3.179, 3.545, 3.194, 3.178, 2.865, 2.488, 2.488, 3.563, 2.778]}}, 'ko_arms': {'baseline_plus_r': {'flip': [1.5, 0.485, 2.771], 'conc_bal': [90.426, 86.19, 94.28]}, 'early_0_22': {'flip': [2.5, 1.201, 4.157], 'conc_bal': [75.24, 68.949, 81.24]}, 'late_28_61': {'flip': [2.0, 0.746, 3.554], 'conc_bal': [89.43, 84.837, 93.653]}, 'cum_22_61': {'flip': [14.25, 10.837, 17.812], 'conc_bal': [57.665, 51.87, 64.066]}, 'cum_24_61': {'flip': [6.75, 4.522, 9.227], 'conc_bal': [81.247, 75.731, 86.679]}, 'baseline_minus_r': {'flip': [11.5, 8.232, 14.815], 'conc_bal': [45.83, 43.076, 49.05]}}, 'l41': {'base_present_div': {'point': 0.00030431121587753295, 'ci95_low': 0.00026613011947807744, 'ci95_high': 0.00034746221726453757, 'n': 400, 'n_clusters': 282}, 'mit6_present_div': {'point': 0.005034136474132538, 'ci95_low': 0.004497584711733828, 'ci95_high': 0.005619275860422229, 'n': 400, 'n_clusters': 282}, 'delta_present_div_mit6_minus_base': {'point': 0.004729825258255005, 'ci95_low': 0.004198477768638477, 'ci95_high': 0.005308216668661989, 'n': 400, 'n_clusters': 282}, 'ratio_present_div_mit6_over_base': 16.542724064953546, 'base_absent_div': {'point': 0.003915522247552872, 'ci95_low': 0.003483747565619685, 'ci95_high': 0.004412855968844107, 'n': 400, 'n_clusters': 282}, 'mit6_absent_div': {'point': 0.006673635393381119, 'ci95_low': 0.006040396365995902, 'ci95_high': 0.007348995538202562, 'n': 400, 'n_clusters': 282}, 'delta_absent_div_mit6_minus_base': {'point': 0.002758113145828247, 'ci95_low': 0.0021818160344048857, 'ci95_high': 0.0033471223981078927, 'n': 400, 'n_clusters': 282}, 'base_present_div_decisive': {'point': 0.00031367858250935874, 'ci95_low': 0.0002713441925734566, 'ci95_high': 0.0003630016844702768, 'n': 300, 'n_clusters': 272}, 'mit6_present_div_decisive': {'point': 0.005442965229352315, 'ci95_low': 0.004765884076736454, 'ci95_high': 0.0061200724528694414, 'n': 300, 'n_clusters': 272}, 'delta_present_div_decisive': {'point': 0.005129286646842956, 'ci95_low': 0.004458806982314265, 'ci95_high': 0.005782673889506258, 'n': 300, 'n_clusters': 272}}, 'mid_23_41': {'base_ans_rep': {'point': 0.04958120175980424, 'ci95_low': 0.04758680557153942, 'ci95_high': 0.05161881074980238, 'n': 400, 'n_clusters': 282}, 'mit6_ans_rep': {'point': 0.05543924004360299, 'ci95_low': 0.05350253021701286, 'ci95_high': 0.05755527720564625, 'n': 400, 'n_clusters': 282}, 'delta_ans_rep': {'point': 0.005858038283798745, 'ci95_low': 0.004941737020096202, 'ci95_high': 0.006749326047979633, 'n': 400, 'n_clusters': 282}, 'base_ans_img': {'point': 0.01786303463496121, 'ci95_low': 0.017480744167952058, 'ci95_high': 0.018281760249453338, 'n': 400, 'n_clusters': 282}, 'mit6_ans_img': {'point': 0.0364058556947949, 'ci95_low': 0.03587926406287515, 'ci95_high': 0.03698109605390005, 'n': 400, 'n_clusters': 282}, 'delta_ans_img': {'point': 0.018542821059833695, 'ci95_low': 0.018189465682814005, 'ci95_high': 0.01891302866599753, 'n': 400, 'n_clusters': 282}, 'base_rep_share': {'point': 0.7052553838623516, 'ci95_low': 0.6958398600736028, 'ci95_high': 0.7140381593536159, 'n': 400, 'n_clusters': 282}, 'mit6_rep_share': {'point': 0.5888339964572087, 'ci95_low': 0.5799311520426741, 'ci95_high': 0.5976932166500745, 'n': 400, 'n_clusters': 282}, 'delta_rep_share': {'point': -0.11642138740514302, 'ci95_low': -0.12077538711548516, 'ci95_high': -0.11172947711292681, 'n': 400, 'n_clusters': 282}, 'base_rl_ans': {'point': 3.1868955223854023, 'ci95_low': 2.96775540132628, 'ci95_high': 3.419948455681916, 'n': 400, 'n_clusters': 282}, 'mit6_rl_ans': {'point': 1.8260025081633506, 'ci95_low': 1.7176365103702957, 'ci95_high': 1.948920304263792, 'n': 400, 'n_clusters': 282}, 'delta_rl_ans': {'point': -1.3608930142220512, 'ci95_low': -1.4971232474694902, 'ci95_high': -1.240084059851583, 'n': 400, 'n_clusters': 282}}, 'nla': {'re01_gate': {'n_cases_gate': 20, 'n_vectors_gate': 80, 'explanation_tag_rate': 1.0, 'cjk_leak_rate': 0.0, 'english_coherent_len_rate': 1.0, 'mean_ar_roundtrip_cosine': 0.9827716946601868, 'mean_ar_direction_mse': 0.034456576220691204, 'passed': True}, 'all_400': {'n': 400, 'raw_L41_cosine_orig_vs_swap_present': {'point': 0.9997614026069641, 'ci95_low': 0.9997366484729434, 'ci95_high': 0.9997857884684873}, 'raw_L41_cosine_orig_vs_swap_absent': {'point': 0.9978973865509033, 'ci95_low': 0.9976079592385957, 'ci95_high': 0.9981443999552025}, 'ar_recon_cosine_orig_vs_swap_present': {'point': 0.9992871284484863, 'ci95_low': 0.9992390735143079, 'ci95_high': 0.9993325693041177}, 'ar_recon_cosine_orig_vs_swap_absent': {'point': 0.9988287091255188, 'ci95_low': 0.9987416255847651, 'ci95_high': 0.9989145802955517}, 'ar_recon_cosine_diff_present_minus_absent': {'point': 0.0004584035195875913, 'ci95_low': 0.00037041423130380544, 'ci95_high': 0.0005521268224817543}, 'lexical_jaccard_orig_vs_swap_present': {'point': 0.740980764558371, 'ci95_low': 0.7297078890528653, 'ci95_high': 0.7526156924164839}, 'lexical_jaccard_orig_vs_swap_absent': {'point': 0.6652160905666527, 'ci95_low': 0.6563613125917936, 'ci95_high': 0.6739800419339235}, 'exact_verbalization_match_present': {'point': 0.0175, 'ci95_low': 0.005063291139240506, 'ci95_high': 0.030927835051546393}, 'exact_verbalization_match_absent': {'point': 0.0, 'ci95_low': 0.0, 'ci95_high': 0.0}, 'conflict_or_hedge_rate_concordant_present': {'point': 0.035, 'ci95_low': 0.017852633477633478, 'ci95_high': 0.054187192118226604}, 'conflict_or_hedge_rate_discordant_present': {'point': 0.03, 'ci95_low': 0.014813902572523263, 'ci95_high': 0.04714640198511166}, 'conflict_or_hedge_delta_discordant_minus_concordant_present': {'point': -0.005, 'ci95_low': -0.018143088575061177, 'ci95_high': 0.007732458243426834}, 'conflict_or_hedge_rate_concordant_absent': {'point': 0.0, 'ci95_low': 0.0, 'ci95_high': 0.0}, 'conflict_or_hedge_rate_discordant_absent': {'point': 0.0, 'ci95_low': 0.0, 'ci95_high': 0.0}, 'medical_domain_concept_rate': {'point': 1.0, 'ci95_low': 1.0, 'ci95_high': 1.0}, 'binary_yes_no_decision_concept_rate': {'point': 1.0, 'ci95_low': 1.0, 'ci95_high': 1.0}}, 'anchored_39': {'n': 39, 'description': 'decisive cases where -R flips across images while +R stays pinned', 'raw_L41_cosine_orig_vs_swap_present': {'point': 0.9997387528419495, 'ci95_low': 0.9996795420410446, 'ci95_high': 0.9997964450896208}, 'raw_L41_cosine_orig_vs_swap_absent': {'point': 0.995340883731842, 'ci95_low': 0.9940619049008556, 'ci95_high': 0.9965192862103702}, 'ar_recon_cosine_orig_vs_swap_present': {'point': 0.999199390411377, 'ci95_low': 0.9990300911505389, 'ci95_high': 0.9993515403039993}, 'ar_recon_cosine_orig_vs_swap_absent': {'point': 0.9981663227081299, 'ci95_low': 0.9978069113007297, 'ci95_high': 0.9985040755845882}, 'lexical_jaccard_orig_vs_swap_present': {'point': 0.7115771424552307, 'ci95_low': 0.6754962061263161, 'ci95_high': 0.7478771801649977}, 'lexical_jaccard_orig_vs_swap_absent': {'point': 0.6263618608800219, 'ci95_low': 0.5984974355162934, 'ci95_high': 0.6554385056906463}, 'conflict_or_hedge_rate_concordant_present': {'point': 0.07692307692307693, 'ci95_low': 0.0, 'ci95_high': 0.1794871794871795}, 'conflict_or_hedge_rate_discordant_present': {'point': 0.05128205128205128, 'ci95_low': 0.0, 'ci95_high': 0.13333333333333333}}}}


def fmt_1dec_from_2dec(val: float) -> str:
    """Standard half-up rounding matching manuscript tables (e.g. 14.25 -> 14.3, 81.25 -> 81.3)."""
    two_dec = Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    one_dec = two_dec.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{one_dec}"


def pick_sans() -> str:
    """Return the first installed sans-serif family so text and math share one font."""
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"):
        if name in installed:
            return name
    return "DejaVu Sans"


def setup_rcparams() -> None:
    sans = pick_sans()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [sans, "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": sans,
        "mathtext.it": f"{sans}:italic",
        "mathtext.bf": f"{sans}:bold",
        "font.size": 7.2,
        "axes.titlesize": 7.2,
        "axes.labelsize": 7.4,
        "axes.labelcolor": INK,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "legend.title_fontsize": 6.6,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": GREY_DARK,
        "xtick.color": GREY_DARK,
        "ytick.color": GREY_DARK,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.frameon": False,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def style_grid(ax, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5)


def depth_band(ax) -> None:
    """Light band over layers 22 to 27."""
    ax.axvspan(22, 27, color=BAND, zorder=0, lw=0)


def panel_heading(
    fig, ax, letter: str, title: str, subtitle: str = "", pad_in: float = 0.0, x_letter: float | None = None,
) -> None:
    """Bold letter, short title and one subtitle line above the axes `ax`."""
    _, fig_h = fig.get_size_inches()
    box = ax.get_position()
    if x_letter is None:
        x_letter = box.x0 - 0.062
    y_sub = box.y1 + (0.075 + pad_in) / fig_h
    y_title = y_sub + 0.135 / fig_h
    fig.text(x_letter, y_title, letter, fontsize=10, fontweight="bold", color=INK, ha="left", va="baseline")
    fig.text(x_letter + 0.024, y_title, title, fontsize=8.2, fontweight="bold", color=INK, ha="left", va="baseline")
    if subtitle:
        fig.text(x_letter + 0.024, y_sub, subtitle, fontsize=6.8, color=GREY, ha="left", va="baseline")


def build_figure() -> plt.Figure:
    """Main Figure 3: spacious 3-panel layout (a: margin shift, b: attention ratio, c: knockout).
    Former panels d and e (Layer-41 geometry, NLA, LoRA attention) are written to figS_l41_nla.pdf
    per HW45 so the main figure stays focused and immediately legible."""
    setup_rcparams()
    fig = plt.figure(figsize=(7.4, 5.25))

    outer = gridspec.GridSpec(
        2, 1,
        figure=fig,
        height_ratios=[1.05, 1.05],
        hspace=0.58,
        left=0.075, right=0.985, top=0.895, bottom=0.095,
    )

    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.26)
    ax_a = fig.add_subplot(gs_top[0])
    ax_b = fig.add_subplot(gs_top[1])

    layers_0_61 = np.arange(62)

    # --- Panel a ---
    depth_band(ax_a)
    ax_a.axvline(41, color=GREY_LIGHT, linewidth=0.7, linestyle=(0, (2, 2)), zorder=1)
    style_grid(ax_a, "y")

    m_minus = np.array(DATA["drift"]["minus_r_logit"]["point"])
    lo_minus = np.array(DATA["drift"]["minus_r_logit"]["low"])
    hi_minus = np.array(DATA["drift"]["minus_r_logit"]["high"])

    m_plus = np.array(DATA["drift"]["plus_r_logit"]["point"])
    lo_plus = np.array(DATA["drift"]["plus_r_logit"]["low"])
    hi_plus = np.array(DATA["drift"]["plus_r_logit"]["high"])

    m_tuned = np.array(DATA["drift"]["plus_r_tuned"]["point"])
    lo_tuned = np.array(DATA["drift"]["plus_r_tuned"]["low"])
    hi_tuned = np.array(DATA["drift"]["plus_r_tuned"]["high"])

    # Shaded gap between blue and orange after layer 22 (HW42)
    mask_late = layers_0_61 >= 22
    ax_a.fill_between(layers_0_61[mask_late], m_plus[mask_late], m_minus[mask_late],
                      color=BLUE, alpha=0.07, lw=0, zorder=1)

    ax_a.fill_between(layers_0_61, lo_minus, hi_minus, color=BLUE, alpha=0.16, lw=0, zorder=2)
    ax_a.plot(layers_0_61, m_minus, color=BLUE, linewidth=1.6, label="Without report (logit lens)", zorder=4)

    ax_a.fill_between(layers_0_61, lo_plus, hi_plus, color=RED, alpha=0.16, lw=0, zorder=2)
    ax_a.plot(layers_0_61, m_plus, color=RED, linewidth=1.6, label="With report (logit lens)", zorder=4)

    # Plot tuned lens over L0..60 only: HF transformers ties hidden_states[-1]
    # to the post-final-norm last_hidden_state (tie_last_hidden_states=True), so
    # modalens/render.py _tuned_lens_rows passes index 61 through a translator
    # plus a second final_norm (causing a 0.44 -> 2.37 readout artifact at L61),
    # whereas logit lens reads final_logits directly at L61.
    ax_a.fill_between(layers_0_61[:-1], lo_tuned[:-1], hi_tuned[:-1], color=RED, alpha=0.08, lw=0, zorder=2)
    ax_a.plot(
        layers_0_61[:-1], m_tuned[:-1], color=RED, linewidth=1.0, linestyle=(0, (3.2, 1.6)),
        label="With report (tuned lens, 12 find., L0–60)", zorder=3,
    )

    ax_a.text(24.5, 4.95, "L22–27", ha="center", va="top", fontsize=5.8, color=GREY, fontweight="bold")
    ax_a.text(40.2, 6.95, "L41", ha="right", va="top", fontsize=6.0, color=GREY)
    ax_a.text(50.5, 3.85, "Image signal\nsuppressed", ha="center", va="center",
              fontsize=5.2, color=BLUE, fontweight="bold", linespacing=1.15)

    # Values at layer 41 AND layer 61 (output, HW31/HW39)
    ax_a.scatter([41, 41, 61, 61], [m_minus[41], m_plus[41], m_minus[61], m_plus[61]],
                 color=[BLUE, RED, BLUE, RED], s=14, zorder=5, edgecolors="white", linewidths=0.5)
    ax_a.text(40.0, 3.25, f"{m_minus[41]:.2f}", ha="right", va="bottom", fontsize=6.4, fontweight="bold", color=INK)
    ax_a.text(39.6, 1.05, f"{m_plus[41]:.2f}", ha="right", va="bottom", fontsize=6.4, fontweight="bold", color=INK)
    ax_a.text(61.0, m_minus[61] + 0.45, f"{m_minus[61]:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=BLUE)
    ax_a.text(61.0, m_plus[61] - 0.28, f"{m_plus[61]:.2f}", ha="center", va="top", fontsize=6.0, fontweight="bold", color=RED)

    ax_a.legend(
        loc="upper left", bbox_to_anchor=(0.0, 1.02),
        handlelength=1.6, handletextpad=0.45, labelspacing=0.25, borderaxespad=0.2, fontsize=6.1,
    )
    ax_a.set_xlim(0, 63.5)
    ax_a.set_ylim(-0.20, 7.25)
    ax_a.set_xticks([0, 10, 22, 27, 41, 50, 61])
    ax_a.set_xlabel("Decoder layer (0 = input, 61 = output)")
    ax_a.set_ylabel(r"Confidence shift $\Delta m_\ell$ (logits)")

    # --- Panel b ---
    depth_band(ax_b)
    style_grid(ax_b, "y")
    ax_b.axhline(1.0, color=GREY_LIGHT, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)

    c_ans = np.array(DATA["rl"]["certain_ans"])
    h_ans = np.array(DATA["rl"]["hedged_ans"])
    c_txt = np.array(DATA["rl"]["certain_txt"])
    h_txt = np.array(DATA["rl"]["hedged_txt"])

    ax_b.plot(layers_0_61, c_ans, color=RED, linewidth=1.6, label="Certain (n = 207), answer query", zorder=3)
    ax_b.plot(
        layers_0_61, h_ans, color=INK, linewidth=1.0, linestyle=(0, (3.2, 1.6)),
        label="Hedged (n = 193), answer query", zorder=4,
    )
    ax_b.plot(layers_0_61, c_txt, color=RED, linewidth=0.9, alpha=0.38, label="Certain, all non-img/rep queries", zorder=2)
    ax_b.plot(
        layers_0_61, h_txt, color=NEUTRAL_DARK, linewidth=0.9, linestyle=(0, (1.2, 1.2)),
        label="Hedged, all non-img/rep queries", zorder=2,
    )

    ax_b.scatter([11], [h_ans[11]], color=INK, s=14, zorder=5, edgecolors="white", linewidths=0.5)
    ax_b.text(14.0, 25.0, "Peak 24.5× (L11)\n22.4× certain (L10)", ha="left", va="top",
              fontsize=5.3, color=INK, linespacing=1.15)
    ax_b.scatter([22], [DATA["rl"]["overall_ans_L22"]], color=RED, s=16, zorder=5, edgecolors="white", linewidths=0.5)
    ax_b.text(23.5, 9.2, "Median 7.94× at L22\n(all 400 cases)", ha="left", va="bottom",
              fontsize=6.0, fontweight="bold", color=INK, linespacing=1.15)

    ax_b.legend(
        loc="upper right", bbox_to_anchor=(1.0, 1.02),
        handlelength=1.7, handletextpad=0.45, labelspacing=0.24, borderaxespad=0.2, fontsize=5.8,
    )
    ax_b.set_xlim(0, 61)
    ax_b.set_ylim(0, 27.5)
    ax_b.set_xticks([0, 10, 22, 27, 41, 50, 61])
    ax_b.set_xlabel("Decoder layer")
    ax_b.set_ylabel("Median report/image attn. (1 = equal)")

    # =========================================================================
    # Row 2: panel c (report-attention knockout by depth)
    # =========================================================================
    gs_mid = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1],
        width_ratios=[1.02, 1.48],
        wspace=0.54,
    )
    ax_c_curve = fig.add_subplot(gs_mid[0])
    gs_c_bars = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_mid[1], wspace=0.14)
    ax_c_flip = fig.add_subplot(gs_c_bars[0])
    ax_c_acc = fig.add_subplot(gs_c_bars[1], sharey=ax_c_flip)

    depth_band(ax_c_curve)
    style_grid(ax_c_curve, "y")

    ko_rep = DATA["ko_curve"]["report"]
    ko_txt = DATA["ko_curve"]["text_all"]
    ko_img = DATA["ko_curve"]["image_matched"]

    ax_c_curve.axhline(12.0, color=BLUE, linestyle=(0, (1.4, 1.6)), linewidth=0.9, zorder=1)
    ax_c_curve.axhline(1.5, color=RED, linestyle=(0, (1.4, 1.6)), linewidth=0.9, zorder=1)
    ax_c_curve.text(59.4, 12.3, "without report 12.0%", ha="right", va="bottom", fontsize=6.1, color=BLUE)
    ax_c_curve.text(59.4, -0.25, "with report 1.5%", ha="right", va="top", fontsize=6.1, color=RED)

    ax_c_curve.fill_between(ko_rep["layers"], ko_rep["low"], ko_rep["high"], color=INK, alpha=0.12, lw=0, zorder=2)
    ax_c_curve.plot(
        ko_rep["layers"], ko_rep["point"], color=INK, linewidth=1.4,
        marker="o", markersize=2.5, label="Report tokens blocked", zorder=4,
    )
    ax_c_curve.plot(
        ko_txt["layers"], ko_txt["point"], color=NEUTRAL_DARK, linewidth=1.0,
        linestyle=(0, (3.2, 1.6)), label="Question/instruction blocked", zorder=3,
    )
    ax_c_curve.plot(
        ko_img["layers"], ko_img["point"], color=NEUTRAL_MID, linewidth=1.1,
        linestyle=(0, (1.2, 1.2)), label="Matched image tokens blocked", zorder=2,
    )
    # Mark L0 = 7.8% and peak L22 = 14.0% (sweep run, HW39)
    ax_c_curve.text(1.5, 6.2, "7.8%", fontsize=5.8, color=INK, ha="left", va="top")

    leg_c = ax_c_curve.legend(
        loc="upper right", bbox_to_anchor=(1.02, 1.04),
        handlelength=1.6, handletextpad=0.45, labelspacing=0.22, borderaxespad=0.2, fontsize=5.9,
    )
    ax_c_curve.set_xlim(0, 60)
    ax_c_curve.set_ylim(-1.8, 20.8)
    ax_c_curve.set_yticks([0, 5, 10, 15, 20])
    ax_c_curve.set_xticks([0, 12, 22, 27, 40, 60])
    ax_c_curve.set_xlabel("First blocked layer (through L61)")
    ax_c_curve.set_ylabel("Answer-change rate (%)")

    arm_order = [
        ("baseline_plus_r", "With report, no block", RED),
        ("early_0_22", "Block layers 0–22", NEUTRAL_LIGHT),
        ("late_28_61", "Block layers 28–61", NEUTRAL_LIGHT),
        ("cum_22_61", "Block layers 22–61", NEUTRAL_DARK),
        ("cum_24_61", "Block layers 24–61", NEUTRAL_LIGHT),
        ("baseline_minus_r", "Without report", BLUE),
    ]
    y_pos = np.arange(len(arm_order))[::-1]

    for ax_bar in (ax_c_flip, ax_c_acc):
        style_grid(ax_bar, "x")

    for idx, (key, label, col) in enumerate(arm_order):
        y = y_pos[idx]
        f_pt, f_lo, f_hi = DATA["ko_arms"][key]["flip"]
        a_pt, a_lo, a_hi = DATA["ko_arms"][key]["conc_bal"]

        ax_c_flip.barh(y, f_pt, height=0.58, color=col, linewidth=0, zorder=3)
        ax_c_flip.errorbar(
            f_pt, y, xerr=[[f_pt - f_lo], [f_hi - f_pt]],
            fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=4,
        )
        ax_c_flip.text(
            f_hi + 0.7, y, f"{fmt_1dec_from_2dec(f_pt)}%",
            va="center", ha="left", fontsize=6.5, color=INK, fontweight="bold" if key == "cum_22_61" else "normal",
        )

        ax_c_acc.barh(y, a_pt, height=0.58, color=col, linewidth=0, zorder=3)
        ax_c_acc.errorbar(
            a_pt, y, xerr=[[a_pt - a_lo], [a_hi - a_pt]],
            fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=4,
        )
        ax_c_acc.text(
            a_hi + 3.0, y, f"{fmt_1dec_from_2dec(a_pt)}%",
            va="center", ha="left", fontsize=6.5, color=INK, fontweight="bold" if key == "cum_22_61" else "normal",
        )

    ax_c_flip.set_yticks(y_pos)
    ax_c_flip.set_yticklabels([x[1] for x in arm_order], fontsize=6.8)
    ax_c_flip.tick_params(axis="y", length=0)
    ax_c_flip.set_xlim(0, 23.8)
    ax_c_flip.set_ylim(-0.6, len(arm_order) - 0.4)
    ax_c_flip.set_xticks([0, 5, 10, 15, 20])
    ax_c_flip.set_xlabel("Answer-change rate (%)")

    plt.setp(ax_c_acc.get_yticklabels(), visible=False)
    ax_c_acc.tick_params(axis="y", length=0)
    ax_c_acc.set_xlim(0, 121)
    ax_c_acc.set_xticks([0, 25, 50, 75, 100])
    ax_c_acc.set_xlabel("Unchanged balanced accuracy (%)")

    panel_heading(
        fig, ax_a, "a", "Report suppresses visual confidence shift after L22",
        "MedGemma-27B, 13 questions, 293 patients; shaded = 95% CI",
    )
    panel_heading(
        fig, ax_b, "b", "Early layers attend far more to report than image",
        "Per-layer medians, n = 400 cases (uninstructed prompt)",
    )
    panel_heading(
        fig, ax_c_curve, "c", "Blocking report attention from L22 restores changes at an accuracy cost",
        "n = 400 cases (282 patients, 300 decisive); bands and error bars = 95% CI",
    )

    return fig


def build_supp_l41_figure() -> plt.Figure:
    """Standalone Supplementary Figure: Layer-41 cosine distance & NLA / LoRA attention checks."""
    setup_rcparams()
    fig = plt.figure(figsize=(7.2, 3.35))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[0.88, 1.28], wspace=0.34,
                           left=0.105, right=0.975, top=0.82, bottom=0.16)
    ax_d = fig.add_subplot(gs[0])
    style_grid(ax_d, "y")
    l41 = DATA["l41"]
    d_arms = [
        ("Without\nreport", l41["base_absent_div"], BLUE),
        ("With\nreport", l41["base_present_div"], RED),
        ("With report,\nCounterfactual LoRA", l41["mit6_present_div"], GREEN),
    ]
    for i, (lbl, rec, col) in enumerate(d_arms):
        pt, lo, hi = rec["point"], rec["ci95_low"], rec["ci95_high"]
        ax_d.bar(i, pt, width=0.52, color=col, linewidth=0, zorder=3)
        ax_d.errorbar(i, pt, yerr=[[pt - lo], [hi - pt]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.2, zorder=4)
        ax_d.text(i, hi + 0.00014, f"{pt:.5f}", ha="center", va="bottom", fontsize=6.6, color=INK)
    ax_d.set_xticks(np.arange(3))
    ax_d.set_xticklabels([a[0] for a in d_arms], fontsize=6.7)
    ax_d.tick_params(axis="x", length=0)
    ax_d.set_xlim(-0.55, 2.55)
    ax_d.set_ylim(0, 0.0067)
    ax_d.set_yticks([0, 0.002, 0.004, 0.006])
    ax_d.set_ylabel("Layer-41 cosine distance (1 − cos)\noriginal vs swapped radiograph", fontsize=7.0, linespacing=1.15)

    gs_e = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1], hspace=0.95, wspace=0.42)
    nla400 = DATA["nla"]["all_400"]
    mid = DATA["mid_23_41"]

    def paired_mini(ax, labels, recs, cols, ylim, yticks, ylabel, title_txt, fmt="{:.1f}%", scale=100.0) -> None:
        style_grid(ax, "y")
        for j, (rec, col) in enumerate(zip(recs, cols)):
            pt, lo, hi = rec["point"] * scale, rec["ci95_low"] * scale, rec["ci95_high"] * scale
            ax.bar(j, pt, width=0.50, color=col, linewidth=0, zorder=3)
            ax.errorbar(j, pt, yerr=[[pt - lo], [hi - pt]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.0, zorder=4)
            ax.text(j, hi + ylim * 0.03, fmt.format(pt), ha="center", va="bottom", fontsize=6.4, color=INK)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, fontsize=6.4, linespacing=1.08)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_ylim(0, ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, fontsize=6.5)
        ax.set_title(title_txt, fontsize=6.9, color=INK, fontweight="bold", loc="left", pad=4.0)

    paired_mini(fig.add_subplot(gs_e[0, 0]), ["Without\nreport", "With\nreport"],
                [nla400["lexical_jaccard_orig_vs_swap_absent"], nla400["lexical_jaccard_orig_vs_swap_present"]],
                [BLUE, RED], 100.0, [0, 50, 100], "Jaccard (%)", "NLA explanation overlap")
    paired_mini(fig.add_subplot(gs_e[0, 1]), ["Original\nimage", "Swapped\nimage"],
                [nla400["conflict_or_hedge_rate_concordant_present"], nla400["conflict_or_hedge_rate_discordant_present"]],
                [RED, RED], 8.0, [0, 4, 8], "Cases (%)", "NLA conflict mentions")
    paired_mini(fig.add_subplot(gs_e[1, 0]), ["With\nreport", "Counterfactual\nLoRA"],
                [mid["base_ans_img"], mid["mit6_ans_img"]],
                [RED, GREEN], 5.0, [0, 2, 4], "Attention (%)", "Image attention, L23–41", "{:.2f}%")
    paired_mini(fig.add_subplot(gs_e[1, 1]), ["With\nreport", "Counterfactual\nLoRA"],
                [mid["base_rl_ans"], mid["mit6_rl_ans"]],
                [RED, GREEN], 5.0, [0, 2, 4], "Ratio", "Report/image ratio, L23–41", "{:.2f}×", 1.0)

    panel_heading(fig, ax_d, "a", "Layer-41 hidden-state cosine distance",
                  "12.9× smaller with report; 16.5× larger with LoRA", x_letter=0.015, pad_in=0.14)
    panel_heading(fig, fig.axes[1], "b", "NLA verbalizations & LoRA attention shifts",
                  "Anthropic NLA at L41 and attention over L23–41 (n = 400)", pad_in=0.14)
    return fig


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    pdf_path = out_dir / "fig3_mechanism.pdf"
    fig = build_figure()
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    print(f"Saved: {pdf_path} ({pdf_path.stat().st_size} B)")

    supp_path = out_dir / "figS_l41_nla.pdf"
    sfig = build_supp_l41_figure()
    sfig.savefig(supp_path, format="pdf")
    plt.close(sfig)
    print(f"Saved: {supp_path} ({supp_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
