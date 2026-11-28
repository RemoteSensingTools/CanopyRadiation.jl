# ============================================================================
# Named constants of CanopyRadiation, all in this one file.
#
# These are the numbers the package does not take from its callers: closure
# defaults, the bounds that validate them, and the truncation settings that are
# tied to an error bound (they are not tunable; each states its derivation).
# Mathematical identities (1/2, 2, series coefficients generated in place) stay
# with their formulas.
# ============================================================================

# ---------------------------------------------------------------------------
# PIFM closure (pifm_rates.jl)
# ---------------------------------------------------------------------------
# Defaults and bounds of PIFMClosure (one place each).
#
# Diffusivity of the practical improved flux method, D = 2 (Zdunkowski, Welch and Korb
# 1980; γ₁ - γ₂ = 2(1 - ω)).
const PIFM_DIFFUSIVITY = 2
# Backward share of isotropically scattered diffuse light in PIFM, β₀ = 3/8
# (Zdunkowski et al. 1980; γ₂ = 3ω(1 - g)/4 = D β₀ ω (1 - g)). Written as the exact
# binary fraction 0.375 (no Rational: its conversion needs 128-bit integer division,
# which GPU kernels lack).
const PIFM_ISOTROPIC_BACKSCATTER_FRACTION = 0.375
# Excess of ρ + τ over 1 accepted as rounding, in eps(FT): CanopyColumn's
# `_optics_roundoff` convention (16 eps).
const PIFM_OPTICS_ROUNDOFF_EPS = 16
# Range of the diffusivity D, the mean slant-path factor of a hemispheric diffuse
# field: D = ∫ I(μ) dμ / ∫ I(μ) μ dμ (path per unit vertical depth, flux weighted).
# Lower bound: every slant path is at least the vertical one (1/μ ≥ 1), so D ≥ 1,
# reached for a vertical beam. Upper bound (generous): twice the isotropic value
# D = 2, i.e. D ≤ 4, which a radiance growing like μ^(-2/3) toward the horizon
# reaches (D = (2 - p)/(1 - p) for I ∝ μ^(-p)); the closures in use (Elsasser 1.66,
# Eddington √3, PIFM 2) lie well inside.
const PIFM_DIFFUSIVITY_MIN = 1
const PIFM_DIFFUSIVITY_MAX = 4
# Largest backward share of isotropically scattered light: one half (the forward
# share is then never smaller), which keeps 0 ≤ γ₂ ≤ D ω.
const PIFM_MAX_BACKSCATTER_FRACTION = 0.5

# ---------------------------------------------------------------------------
# StableTwoStream layer responses (stable_responses.jl)
# ---------------------------------------------------------------------------
# Defaults and bounds of StableTwoStream (one place each; derivations in its
# docstring).
#
# Largest sub-slab norm before doubling, 1/2: the donor's thin-slab rule
# (CanopyColumn `_canopy_absorption_coefficients`, `h · max(a + b, k) ≤ 0.5`).
const STABLE_THIN_NORM = 0.5
# Upper bound of thin_norm: for x ≤ 1 no term of the source series exceeds the first.
const STABLE_MAX_THIN_NORM = 1
# Lower bound of thin_norm, eps(FT)^(1/4): a sub-slab exponential then represents its
# optical depth to a relative accuracy of at least eps^(3/4) (three quarters of the
# digits), and the doubling amplification of the beam transmission, 2^d, stays below
# 2 · max(a + b, k) · area · eps^(-1/4).
# (Binary fractions, not Rationals: converting a Rational needs 128-bit integer
# division, which GPU kernels lack.)
const STABLE_MIN_THIN_NORM_EPS_POWER = 0.25
# Largest one-sided plant area of a single layer per unit ground area. Real canopy
# layers stay below about 10; the bound keeps every optical depth, the number of
# halvings and the products formed with the layer area far from overflow, and keeps
# the transmission of a conservative layer (about 1/(b · area)) well above the
# rounding of an effective reflectance in the column sweep.
const STABLE_MAX_LAYER_AREA = 1.0e3

# ---------------------------------------------------------------------------
# Even power series of the two-stream layer operator (two_stream.jl)
# ---------------------------------------------------------------------------
# Degree in q of the three truncated series `even_cosh_c0`, … in two_stream.jl (nine terms each, constant
# included). StableTwoStream bounds its `dual_series_limit` with it.
const EVEN_SERIES_DEGREE = 8
