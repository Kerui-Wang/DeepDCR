# Feature definitions

A2 Ridge (`Ridge2`) uses the following 19 columns. Use the same numeric coding
and measurement units for training and prediction. Only `symptoms` is one-hot
encoded. A pseudonymous `case_id` identifies a prediction and is excluded from fitting.

## Clinical variables

| Feature | Unit | Description |
|---|---:|---|
| surgical_eye | categorical | 1 = right eye, 2 = left eye. |
| sex | categorical | 1 = female, 2 = male. |
| age | years | Age at surgery. |
| symptoms | categorical | 1 = tearing, 2 = purulent discharge, 3 or 5 = both, 6 = redness and swelling over the lacrimal sac. |
| duration_of_symptoms | months | Symptom duration before surgery, including fractional months. |
| previous_treatment_history | binary | Previous treatment, 0 = absent, 1 = present. |
| systemic_medical_history | binary | Systemic medical history, 0 = absent, 1 = present. |

Keep symptom codes 3 and 5 distinct even though both denote coexisting symptoms.
The fold-specific encoder handles categories absent from its training partition.
Use the clinical record for `surgical_eye`. The image-derived `surgical_side`
field uses a different convention (0 = left, 1 = right).

## Segmentation-derived morphology and thickness features

In `DeepDCR_classification/`, `dcr_surgery_morph_features_extraction.py` extracts
the first eleven measurements and `maxilla_thickness_axial_half_surgery.py`
supplies maximum thickness.

| Feature | Unit | Description |
|---|---:|---|
| lac_volume_mm3 | mm³ | Lacrimal sac volume. |
| lac_sphericity | unitless | Lacrimal sac sphericity. |
| lac_equiv_diameter_mm | mm | Equivalent lacrimal sac diameter. |
| lac_elongation_pca | unitless | PCA-based lacrimal sac elongation. |
| nas_ipsi_volume_mm3 | mm³ | Ipsilateral nasal cavity / endonasal surgical corridor volume. |
| dist_lac_cent_to_nas_cent_mm | mm | Distance from lacrimal sac centroid to ipsilateral nasal cavity centroid. |
| bone_path_total_len_mm | mm | Estimated bony path length along the surgical corridor. |
| max_ipsi_volume_mm3 | mm³ | Ipsilateral maxilla volume at the En-DCR site. |
| max_ipsi_surface_area_mm2 | mm² | Ipsilateral maxilla surface area. |
| max_bone_burden_within_lac_dilate_mm3 | mm³ | Peri-lacrimal bone burden within a lacrimal-sac dilation ROI. |
| angle_maxilla_majoraxis_to_sagittal_deg | degrees | Long-axis angle of the maxillary region relative to the sagittal plane. |
| maxilla_thickness_max_mm | mm | Maximum local bone-window thickness. |

## Other measurements

Use nasal cavity volume from the operated side. Use the maximum thickness for
`maxilla_thickness_max_mm`, even if a case report also shows the mean or 95th
percentile. A2 excludes Munk severity, lacrimal and nasal surface areas, mean and
95th percentile thickness, and the A3 encoder embeddings (`dl_00` to `dl_29`).
The geometric shape descriptor `lac_elongation_pca` remains an A2 input.
