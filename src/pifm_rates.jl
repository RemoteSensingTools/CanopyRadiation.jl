# ============================================================================
# PIFM canopy rates: a second CanopyRates closure next to foursail_canopy_rates
# ============================================================================

# Defaults and bounds of PIFMClosure (one place each; a later step moves the defaults
# into parameter files).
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

"""
    PIFMClosure{FT}
    PIFMClosure(::Type{FT} = Float64; diffusivity = 2, isotropic_backscatter_fraction = 3/8,
                scattering_floor = eps(FT), optics_roundoff = 16 eps(FT))
    PIFMClosure{FT}(diffusivity, isotropic_backscatter_fraction, scattering_floor, optics_roundoff)

Two-stream closure of [`pifm_canopy_rates`](@ref): diffuse light crosses a layer along
slant paths with mean length factor `D = diffusivity` (inverse mean cosine), and a
leaf with isotropic scattering (`g = 0`) sends the share `β₀ =
isotropic_backscatter_fraction` of the diffuse light it scatters into the opposite
hemisphere. With these two numbers the diffuse two-stream coefficients per unit
optical depth, for single-scattering albedo `ω` and asymmetry `g`, are

    γ₁ - γ₂ = D (1 - ω),        γ₂ = D β₀ ω (1 - g).

The asymmetry comes from the leaf reflectance share `ρ/ω`: `g` is chosen so that
`γ₂(ω, g) = (ρ/ω) [γ₁(ω, 0) + γ₂(ω, 0)] = (ρ/ω) D (1 - (1 - 2β₀) ω)`, clamped to
`g ≥ -1` (`γ₂ ≤ 2 D β₀ ω`), and `g = 0` (`γ₂ = D β₀ ω`) when `ω ≤ scattering_floor`.
For `β₀ ≤ 1/2` and `ω ≤ 1` this gives `0 ≤ γ₂ ≤ D ω`: the backscatter is never
negative and never exceeds the scattered light. Multiplying by `G_hemi` turns the
coefficients into rates per unit one-sided **plant** area (see
[`pifm_canopy_rates`](@ref)): diffuse absorption `D G_hemi (1 - ω)` and diffuse
backscatter `G_hemi γ₂`. The closure acts on diffuse light only; the direct beam is
attenuated with `G_dir / μ`, which is not a closure choice.

Two choices of the parameters:
- `D = 2`, `β₀ = 3/8` (default): the practical improved flux method (PIFM, Zdunkowski
  et al. 1980), `γ₁ = (8 - ω(5 + 3g))/4`, `γ₂ = 3ω(1 - g)/4`, with the asymmetry
  mapping `g = 1 - (ρ/ω)(8 - 2ω)/(3ω)` of `RRTMGP`'s legacy canopy solver
  (`canopy_2stream_props`, `canopy_sw_2stream_coeffs`). These defaults reproduce
  CanopyColumn's `_canopy_layer_rates` bit for bit (`2` and `3/8` are exact binary
  fractions, so the derived coefficients `2, 2, 1/2, 3/2, 3/4` are exact).
- `D = 1.66`, `β₀ = 1/2`: the Elsasser diffusivity of grey longwave transport, for
  opaque leaves (`τ = 0`). For leaves without longwave transmission (`ω = ρ`,
  emissivity `ε = 1 - ρ`) the rates are `1.66 G_hemi ε` and `1.66 G_hemi ρ`. For
  `τ > 0` the backscatter is `D G_hemi min(ω, ρ/ω)`, not `D G_hemi ρ`; a host that
  needs `1.66 G_hemi ρ` with transmitting leaves builds the rates itself.

When the leaf angle distribution is known, [`foursail_canopy_rates`](@ref) is the
better closure: its diffuse backscatter follows the leaf inclination instead of a
single `β₀` (see [`pifm_canopy_rates`](@ref)).

# Fields
- `diffusivity::FT = 2`: diffuse path-length factor `D`, in `[1, 4]`: at least the
  vertical path (`1/μ ≥ 1`), at most twice the value 2 of an isotropic field (a
  generous physical range; it also keeps every rate far from overflow).
- `isotropic_backscatter_fraction::FT = 3/8`: backward share `β₀` of isotropically
  scattered diffuse light; in `[0, 1/2]`.
- `scattering_floor::FT = eps(FT)`: single-scattering albedo at or below which the
  asymmetry is undefined and `g = 0` is used; finite and nonnegative.
- `optics_roundoff::FT = 16 eps(FT)`: excess of `ρ + τ` over 1 that input validation
  accepts as rounding (CanopyColumn's `_optics_roundoff`); `ω` is then capped at 1;
  finite and nonnegative.

Values outside these ranges throw `ArgumentError`; the four values share one
precision. The coefficients `γ₂` uses are derived from `D` and `β₀` in
[`pifm_canopy_rates`](@ref), so no inconsistent set can be built. The fields may be
dual numbers: derivatives with respect to `D` and `β₀` propagate into the rates.

# Examples
```jldoctest
julia> c = PIFMClosure(Float32);

julia> (c.diffusivity, c.isotropic_backscatter_fraction)
(2.0f0, 0.375f0)

julia> lw = PIFMClosure(; diffusivity = 1.66, isotropic_backscatter_fraction = 0.5);

julia> r = pifm_canopy_rates(lw, 0.04, 0.0, 0.5, 0.5, 0.0);   # grey longwave leaf, ρ = 0.04

julia> (r.absorption, r.backscatter) .≈ (1.66 * 0.5 * 0.96, 1.66 * 0.5 * 0.04)
(true, true)
```
"""
struct PIFMClosure{FT<:Real} <: RadiationRecord
    diffusivity::FT
    isotropic_backscatter_fraction::FT
    scattering_floor::FT
    optics_roundoff::FT

    function PIFMClosure{FT}(
        diffusivity::FT,
        isotropic_backscatter_fraction::FT,
        scattering_floor::FT,
        optics_roundoff::FT,
    ) where {FT<:Real}
        same_precision(FT)
        _checked(diffusivity, _diffusivity_range, "PIFMClosure diffusivity must be finite and in [1, 4]")
        _checked(isotropic_backscatter_fraction, _backscatter_share,
            "PIFMClosure isotropic_backscatter_fraction must be finite and in [0, 1/2]")
        _checked(scattering_floor, _nonnegative, "PIFMClosure scattering_floor must be finite and nonnegative")
        _checked(optics_roundoff, _nonnegative, "PIFMClosure optics_roundoff must be finite and nonnegative")
        return new{FT}(diffusivity, isotropic_backscatter_fraction, scattering_floor, optics_roundoff)
    end
end

# Admissible diffusivity and backward share (bounds above).
@inline _diffusivity_range(x) = PIFM_DIFFUSIVITY_MIN <= x <= PIFM_DIFFUSIVITY_MAX
@inline _backscatter_share(x) = zero(x) <= x <= PIFM_MAX_BACKSCATTER_FRACTION

function PIFMClosure(
    ::Type{FT} = Float64;
    diffusivity::Real = primal_type(FT)(PIFM_DIFFUSIVITY),
    isotropic_backscatter_fraction::Real = primal_type(FT)(PIFM_ISOTROPIC_BACKSCATTER_FRACTION),
    scattering_floor::Real = eps(primal_type(FT)),
    optics_roundoff::Real = PIFM_OPTICS_ROUNDOFF_EPS * eps(primal_type(FT)),
) where {FT<:Real}
    S = common_scalar_type(FT, diffusivity, isotropic_backscatter_fraction, scattering_floor, optics_roundoff)
    return PIFMClosure{S}(
        convert(S, diffusivity),
        convert(S, isotropic_backscatter_fraction),
        convert(S, scattering_floor),
        convert(S, optics_roundoff),
    )
end

Base.eltype(::Type{<:PIFMClosure{FT}}) where {FT} = FT
Base.convert(::Type{PIFMClosure{FT}}, c::PIFMClosure) where {FT} =
    _convert_record(PIFMClosure{FT}, c)

# The coefficients of γ₂ derived from D and β₀ (see PIFMClosure):
#   unclamped  γ₂ = (ρ/ω) (intercept - slope ω),  intercept = D,  slope = D (1 - 2β₀);
#   clamp g = -1: γ₂ ≤ max_ratio ω,  max_ratio = 2 D β₀;
#   g = 0:        γ₂ = isotropic_ratio ω,  isotropic_ratio = D β₀.
# For D = 2, β₀ = 3/8 every product is exact: (2, 1/2, 3/2, 3/4).
@inline function _pifm_backscatter_coefficients(c::PIFMClosure)
    D, β₀ = c.diffusivity, c.isotropic_backscatter_fraction
    isotropic_ratio = D * β₀
    return (;
        intercept = D,
        slope = D * (one(β₀) - 2 * β₀),
        max_ratio = 2 * isotropic_ratio,
        isotropic_ratio,
    )
end

"""
    pifm_canopy_rates([closure::PIFMClosure,] ρ, τ, G_dir, G_hemi, β, μ)
    pifm_canopy_rates([closure::PIFMClosure,] ρ, τ, G, β, μ)

[`CanopyRates`](@ref) of the two-stream closure [`PIFMClosure`](@ref) from leaf
hemispherical reflectance `ρ` and transmittance `τ`, the leaf projection factors
`G_dir` (in the solar direction) and `G_hemi` (hemispheric, for diffuse light), the
fraction `β` of the intercepted and scattered direct beam that goes upward, and the
cosine `μ` of the solar zenith angle. The five-argument form uses `G_dir = G_hemi = G`.
Without `closure` the default `PIFMClosure` (PIFM, `D = 2`, `β₀ = 3/8`) of the input
precision is used.

Rates are per unit one-sided **plant** area (leaves and any stems the caller folds
into `ρ`, `τ`, `G`, `β`; for leaves alone, per unit `LAI`). With `ω = min(1, ρ + τ)`,
leaf absorptance `α = 1 - ω`, diffusivity `D` and backward share `β₀` of the closure:

- `absorption = D · G_hemi · α` and `backscatter = G_hemi · γ₂`, with
  `γ₂ = min(2Dβ₀ ω, (ρ/ω)(D - D(1 - 2β₀) ω))` (and `Dβ₀ ω` for
  `ω ≤ scattering_floor`): diffuse light, set by `G_hemi` alone;
- `extinction = K = G_dir / μ`, `beam_up = ω β K`, `beam_down = ω (1 - β) K`;
- `beam_absorptance = α` (single-hit, not a rate).

Horizon convention (`μ = 0`): the direct beam carries no horizontal flux, so the rates
carry the sentinel `K = 0` with `beam_up = beam_down = 0` (the diffuse rates are
unchanged). This is **not** the grazing limit, where `K = G_dir / μ → ∞` and the beam
is extinguished at the top: a layer with `K = 0` transmits the whole beam. Rates built
at `μ = 0` must therefore be paired with `has_beam = false` in
[`solve_column_responses!`](@ref) (or a zero direct irradiance in
[`solve_column`](@ref)). For `μ > 0`, `G_dir / μ` must be finite. Inputs must be
finite, with `ρ ≥ 0`, `τ ≥ 0`, `ρ + τ ≤ 1 + optics_roundoff`, `G_dir`, `G_hemi`, `β` and
`μ` in `[0, 1]` (`ArgumentError` otherwise). Positional arguments broadcast over CPU
and GPU arrays.

Derivatives (ForwardDiff), with respect to the inputs and to the closure fields: at
`ρ + τ = 1` exactly, `ω` keeps `ρ + τ`, so the derivative is the one-sided derivative
from `ρ + τ < 1`; above 1 (within `optics_roundoff`) `ω` is capped and does not
change. The closure is not smooth where the clamp `g = -1` starts (derivative of one
branch) and at `ω = scattering_floor`, where the backscatter switches to `Dβ₀ ω` (for
a black leaf, `ρ = τ = 0`, the derivative of that branch).

When to use which closure: [`foursail_canopy_rates`](@ref) integrates bi-Lambertian
leaves over a leaf angle distribution; its diffuse backscatter carries the leaf
inclination and it is linear and smooth in `ρ`, `τ`. Prefer it for standalone canopy
transport, fluorescence and remote sensing, and for derivatives with respect to leaf
optics. `pifm_canopy_rates` takes `G` and `β` from the caller and needs no
`FourSAILGeometry`; use it to match a host that uses PIFM canopy rates (RRTMGP's
canopy solver, CanopyColumn), a land model with prescribed `G` and `β`, or grey
longwave transport of opaque leaves (`τ = 0`; `D = 1.66`, `β₀ = 1/2`; for `τ > 0` the
backscatter is `D G_hemi min(ω, ρ/ω)`). Its backscatter ignores leaf inclination
(PIFM for spherical leaves: +50 % against 4SAIL for `ρ = τ = 0.05`, -14 % for
`ρ = 0.48`, `τ = 0.44`) and has a kink where the clamp `g = -1` starts. Pass `G_hemi`
separately when `G_dir` depends on the sun (non-spherical leaves, stems): with one `G`
the diffuse rates change with the solar angle.

# Examples
```jldoctest
julia> r = pifm_canopy_rates(0.1, 0.05, 0.5, 0.6, 0.8);

julia> (r.extinction, r.beam_absorptance) .≈ (0.5 / 0.8, 0.85)
(true, true)

julia> pifm_canopy_rates(0.1, 0.05, 0.5, 0.6, 0.0).extinction   # horizon sentinel: has_beam = false
0.0
```
"""
@inline function pifm_canopy_rates(
    closure::PIFMClosure,
    ρ::Real,
    τ::Real,
    G_dir::Real,
    G_hemi::Real,
    β::Real,
    μ::Real,
)
    FT = common_scalar_type(closure, ρ, τ, G_dir, G_hemi, β, μ)
    # The closure keeps its own scalar type (plain or dual), so derivatives with
    # respect to its fields reach the rates; the precision policy above has checked it.
    return _pifm_canopy_rates(
        closure,
        convert(FT, ρ),
        convert(FT, τ),
        convert(FT, G_dir),
        convert(FT, G_hemi),
        convert(FT, β),
        convert(FT, μ),
    )
end

@inline pifm_canopy_rates(closure::PIFMClosure, ρ::Real, τ::Real, G::Real, β::Real, μ::Real) =
    pifm_canopy_rates(closure, ρ, τ, G, G, β, μ)

@inline function pifm_canopy_rates(ρ::Real, τ::Real, G_dir::Real, G_hemi::Real, β::Real, μ::Real)
    FT = common_scalar_type(ρ, τ, G_dir, G_hemi, β, μ)
    return pifm_canopy_rates(PIFMClosure(primal_type(FT)), ρ, τ, G_dir, G_hemi, β, μ)
end

@inline pifm_canopy_rates(ρ::Real, τ::Real, G::Real, β::Real, μ::Real) =
    pifm_canopy_rates(ρ, τ, G, G, β, μ)

# Arguments of one scalar type FT and a closure whose scalars promote to FT. The
# arithmetic is CanopyColumn's `_canopy_layer_rates` operation for operation for the
# default closure (bit identity is tested); the branch tests read primal values.
@inline function _pifm_canopy_rates(c::PIFMClosure, ρ, τ, G_dir, G_hemi, β, μ)
    FT = typeof(ρ)
    P = primal_type(FT)
    all_finite(ρ) && all_finite(τ) && all_finite(G_dir) && all_finite(G_hemi) &&
        all_finite(β) && all_finite(μ) ||
        throw(ArgumentError("PIFM canopy rate inputs must be finite"))
    primal(ρ) >= zero(P) && primal(τ) >= zero(P) &&
        primal(ρ + τ) <= one(P) + primal(c.optics_roundoff) ||
        throw(ArgumentError("leaf reflectance and transmittance must satisfy ρ ≥ 0, τ ≥ 0 and ρ + τ ≤ 1 within roundoff"))
    _unit_interval(primal(G_dir)) && _unit_interval(primal(G_hemi)) && _unit_interval(primal(β)) ||
        throw(ArgumentError("leaf projection factors and the upscatter fraction must be in [0, 1]"))
    _unit_interval(primal(μ)) ||
        throw(ArgumentError("solar zenith cosine must be in [0, 1]"))
    has_beam = !iszero(primal(μ))
    has_beam && !isfinite(primal(G_dir / μ)) &&
        throw(ArgumentError("beam extinction G_dir / μ must be finite"))
    k = _pifm_backscatter_coefficients(c)
    # `min(1, ρ + τ)` of the donor; the tie ρ + τ = 1 keeps ρ + τ, so a dual number
    # carries the derivative from inside the physical range (same float bits).
    ω = primal(ρ + τ) > one(P) ? one(FT) : ρ + τ
    α = one(FT) - ω
    back = primal(ω) > primal(c.scattering_floor) ?
        min(k.max_ratio * ω, (ρ / ω) * (k.intercept - ω * k.slope)) :
        k.isotropic_ratio * ω
    K = has_beam ? G_dir / μ : zero(FT)
    return CanopyRates{FT}(
        c.diffusivity * G_hemi * α,
        G_hemi * back,
        ω * β * K,
        ω * (one(FT) - β) * K,
        K,
        α,
    )
end
