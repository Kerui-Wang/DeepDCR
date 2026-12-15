"""Public, weight-free contract of the A2 surgical difficulty classifier."""

MODEL_VERSION = "Ridge2"
# Internal out-of-fold Youden cutoff. Round only for displaying a result.
DIFFICULTY_THRESHOLD = 0.308558315190382

CLINICAL = (
    "surgical_eye",
    "sex",
    "age",
    "symptoms",
    "duration_of_symptoms",
    "previous_treatment_history",
    "systemic_medical_history",
)
MORPHOLOGY = (
    "lac_volume_mm3",
    "lac_sphericity",
    "lac_equiv_diameter_mm",
    "lac_elongation_pca",
    "nas_ipsi_volume_mm3",
    "dist_lac_cent_to_nas_cent_mm",
    "bone_path_total_len_mm",
    "max_ipsi_volume_mm3",
    "max_ipsi_surface_area_mm2",
    "max_bone_burden_within_lac_dilate_mm3",
    "angle_maxilla_majoraxis_to_sagittal_deg",
    "maxilla_thickness_max_mm",
)
FEATURES = CLINICAL + MORPHOLOGY
