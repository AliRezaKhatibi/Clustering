"""Case studies. All operational scenarios below are synthetic educational simulations."""
from .datasets import make_dataset
import numpy as np

# name, source geometry, feature names, offsets, scale, decision question
CASES = {
    "retail_segments": ("blobs", ["annual_spend", "visit_frequency"], [250, 30], [40, 4], "Can a retailer identify distinct purchasing patterns?"),
    "factory_regimes": ("unequal_density", ["vibration_mm_s", "temperature_c"], [10, 65], [1, 3], "Can operating regimes be distinguished with variable dispersion?"),
    "energy_profiles": ("mixed_scale", ["peak_kw", "monthly_kwh"], [12, 1500], [1.5, 2], "How does unit scaling change the groups?"),
    "urban_mobility": ("moons", ["morning_load_index", "evening_load_index"], [40, 35], [15, 15], "Can nonlinear patterns describe simulated demand?"),
    "water_quality": ("outliers", ["conductivity", "turbidity"], [100, 8], [5, .7], "Which readings remain unassigned by density clustering?"),
    "warehouse_layout": ("grid", ["aisle_x", "aisle_y"], [2, 2], [1, 1], "How sensitive is spatial zoning to k?"),
    "music_features": ("overlap", ["tempo_index", "rhythm_complexity"], [80, 5], [12, .5], "Do overlapping style patterns support hard assignments?"),
    "crop_conditions": ("imbalanced", ["soil_index", "moisture_index"], [35, 40], [4, 5], "How does imbalance affect small groups?"),
    "material_microstructure": ("rings", ["normalized_coord_u", "normalized_coord_v"], [0, 0], [1, 1], "Can spectral clustering recover concentric structures?"),
    "quality_control_null": ("uniform_null", ["dimension_residual", "mass_residual"], [0, 0], [.2, .5], "What happens when algorithms are forced to group random measurements?"),
}


def scenario(name, seed=42, n=180):
    family, features, offset, scale, question = CASES[name]
    x, y = make_dataset(family, seed, n)
    return x * np.asarray(scale) + np.asarray(offset), y, features, question
