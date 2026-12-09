const { z } = require('zod');

// ─── WDBC Feature Names ───────────────────────────────────────────────────────
// 30 features from the Wisconsin Diagnostic Breast Cancer dataset
const WDBC_FEATURE_NAMES = [
  'radius1', 'texture1', 'perimeter1', 'area1', 'smoothness1',
  'compactness1', 'concavity1', 'concave_points1', 'symmetry1', 'fractal_dimension1',
  'radius2', 'texture2', 'perimeter2', 'area2', 'smoothness2',
  'compactness2', 'concavity2', 'concave_points2', 'symmetry2', 'fractal_dimension2',
  'radius3', 'texture3', 'perimeter3', 'area3', 'smoothness3',
  'compactness3', 'concavity3', 'concave_points3', 'symmetry3', 'fractal_dimension3',
];

// Build a Zod object where every WDBC feature is a finite number
const wdbcFeaturesSchema = z.object(
  Object.fromEntries(
    WDBC_FEATURE_NAMES.map((name) => [
      name,
      z
        .number({ required_error: `Feature '${name}' is required.`, invalid_type_error: `Feature '${name}' must be a number.` })
        .finite({ message: `Feature '${name}' must be a finite number (no Infinity or NaN).` }),
    ])
  )
);

// ─── Cardiovascular Raw Feature Names ──────────────────────────────────────────
// 11 features from the Cardiovascular Disease dataset
const CARDIO_FEATURE_NAMES = [
  'age_years', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
  'cholesterol', 'gluc', 'smoke', 'alco', 'active'
];

const cardioFeaturesSchema = z.object({
  age_years: z.number().min(18).max(100),
  gender: z.union([z.literal(1), z.literal(2)]),
  height: z.number().min(120).max(220),
  weight: z.number().min(30).max(200),
  ap_hi: z.number().min(70).max(240),
  ap_lo: z.number().min(40).max(160),
  cholesterol: z.union([z.literal(1), z.literal(2), z.literal(3)]),
  gluc: z.union([z.literal(1), z.literal(2), z.literal(3)]),
  smoke: z.union([z.literal(0), z.literal(1)]),
  alco: z.union([z.literal(0), z.literal(1)]),
  active: z.union([z.literal(0), z.literal(1)]),
}).refine((data) => data.ap_hi > data.ap_lo, {
  message: "Systolic blood pressure (ap_hi) must be strictly greater than diastolic (ap_lo)",
  path: ["ap_hi"],
});

/**
 * Flexible Schema for POST /api/predictions supporting WDBC or Cardiovascular
 */
const predictionRequestSchema = z.object({
  diseaseSlug: z
    .string({ required_error: 'diseaseSlug is required.' })
    .trim()
    .min(1, 'diseaseSlug cannot be empty.'),

  modelSlug: z
    .string({ required_error: 'modelSlug is required.' })
    .trim()
    .min(1, 'modelSlug cannot be empty.'),

  features: z.union([wdbcFeaturesSchema, cardioFeaturesSchema]),

  // Optional consent for saving prediction features (privacy by design)
  consentToStoreFeatures: z.boolean().optional().default(false),

  // Optional: caller can request immediate SHAP explanation
  requestExplanation: z.boolean().optional().default(false),
});

module.exports = {
  predictionRequestSchema,
  WDBC_FEATURE_NAMES,
  CARDIO_FEATURE_NAMES,
  wdbcFeaturesSchema,
  cardioFeaturesSchema,
};
