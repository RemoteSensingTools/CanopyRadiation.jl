# ============================================================================
# Cancellation-free two-stream layer responses (StableTwoStream) and the paired
# direct/diffuse column responses. Ported operation for operation from
# CanopyColumn's radiation/two_stream_absorption.jl; the column sweep is
# `_response_column_sweep!` in column_sweeps.jl.
# ============================================================================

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
@inline _valid_layer_area(x) = zero(x) <= x <= STABLE_MAX_LAYER_AREA
@inline _min_thin_norm(::Type{P}) where {P} = P(eps(P)^STABLE_MIN_THIN_NORM_EPS_POWER)

"""
    StableTwoStream(thin_norm, series_terms, series_tolerance, dual_series_limit)
    StableTwoStream(::Type{FT} = Float64; thin_norm = FT(1/2), series_terms = precision(FT),
                    series_tolerance = eps(FT), dual_series_limit = sqrt(sqrt(eps(FT))))

Thin-slab series plus adding-doubling two-stream method that integrates the layer
absorptance directly instead of differencing fluxes, so absorption stays accurate in
optically thin layers, near conservative scattering and in `Float32`.
[`layer_response`](@ref) returns its [`LayerResponse`](@ref);
[`solve_column_responses!`](@ref) adds the layers into a column.

The method halves the layer until the sub-slab norm `h · max(a + b, k)` is at most
`thin_norm`, evaluates the sub-slab diffuse operator in closed form and the
direct-beam source by a Taylor series of the transfer matrix (with its depth
integral), then doubles back. Doubling divides by `escape · (1 + r)` with
`escape = t + a_dif`, which equals `1 - r²` in exact arithmetic but involves no
subtraction. The arithmetic is CanopyColumn's `_canopy_absorption_coefficients`
operation for operation (bit identity is tested).

Supported domain: rates far from overflow, i.e. with `m² = α(α + 2b)` (`α` the
diffuse absorption, `b` the backscatter rate) finite and either exactly zero or a
normal number in `FT`, and finite `max(a + b, k) · area`. The closure rates of
[`pifm_canopy_rates`](@ref) (with `D ≤ 4`) and [`foursail_canopy_rates`](@ref) always
are; hand-built rates near `floatmax(FT)` are not supported (the closed form forms
`m²` unscaled).
Conditioning: for exactly conservative layers over a perfectly reflecting ground the
column's energy closure degrades as `eps(FT) / T` with `T` the diffuse transmission of
the layers above the ground (about `1 / (b · area)`), because the effective
reflectance below rounds to within `eps(FT)` of one; this is a property of the
problem in finite precision, most visible in `Float32`.

# Fields
- `thin_norm::FT = 1/2`: largest sub-slab norm `x = h · max(a + b, k)` before
  doubling (the donor's thin-slab rule).
- `series_terms::Int = precision(FT)`: number of terms of the direct-beam source series
  (53 in `Float64`, 24 in `Float32`): the most terms for plain floats, the number of
  terms for other number types (see Derivatives).
- `series_tolerance::FT = eps(FT)`: for plain floats the series stops once its newest
  terms are at most `series_tolerance` times the accumulated upward and downward source.
- `dual_series_limit::FT = sqrt(sqrt(eps(FT)))`: for number types other than
  `AbstractFloat` (dual numbers), sub-slabs with `q = m²h² ≤ dual_series_limit` use the
  even power series in `q` (the cut of [`diffuse_response`](@ref)), so derivatives stay
  finite at exactly conservative scattering, where the closed form takes `sqrt(0)`.
  Plain floats always use the closed form.

Admissible values (`ArgumentError` otherwise; the scalars share one precision) follow
from the accuracy target of the series, rounding level `eps(FT)` relative to the
first series term:
- `eps(FT)^(1/4) ≤ thin_norm ≤ 1`. Upper bound: in the source series, term `j` of the upward and downward
  source is at most `x^(j-1)/(j-1)!` times the first term `h · max(s_b, s_f)` (by
  induction over the recurrence, using `h (a + b) ≤ x`, `h k ≤ x` and
  `s_b, s_f ≤ k`), the series of `exp(x)`. For `x ≤ 1` no term exceeds the first, so
  the summed magnitudes stay within `e` times the first term and rounding is not
  amplified by cancellation; larger `x` lets the terms grow to `x^x/x!`-fold before
  they cancel (`thin_norm = 200` loses every digit). Lower bound: a sub-slab
  transmission `exp(-x_s)` (`x_s = k h` or `(a + b) h`, at least `thin_norm/2` for the
  rate that sets the halving) is stored to `eps/2`, which is an error of `eps/(2 x_s)`
  relative to the sub-slab optical depth `x_s`; doubling reproduces the layer
  transmission `exp(-2^d x_s)` with the same relative error in its optical depth, so a
  layer quantity carries `2^d eps/2 ≤ max(a + b, k) · area · eps/thin_norm` of
  relative error in its exponent. `thin_norm ≥ eps^(1/4)` keeps the sub-slab optical
  depth resolved to `eps^(3/4)` (three quarters of the digits) and that amplification
  below `max(a + b, k) · area · eps^(-1/4)` times the inherent `eps`. Below
  `eps/2` the sub-slab transmission rounds to one and the layer transmits everything
  (`thin_norm = eps/4` with a black layer of unit extinction and area gives
  `beam_transmission = 1` and `direct_absorptance = 1`).
- `1 ≤ series_terms ≤ typemax(Int)` with `thin_norm^N / N! · (N + 1)/(N + 1 - thin_norm) ≤ eps(FT)`
  for `N = series_terms`: the series truncated after `N` terms is then complete to
  rounding even when the stop rule never fires (at `thin_norm = 0.5` this needs
  `N ≥ 15` in `Float64` and `N ≥ 8` in `Float32`; at `thin_norm = 1`, 18 and 11).
- `0 ≤ series_tolerance ≤ eps(FT)`. Once the newest terms are below `tol` times the
  sum, the remaining terms add at most `2 (exp(2 thin_norm) - 1) tol` (`≤ 13 tol`)
  relative to it (the vector of newest terms shrinks at least by `2 x/(j + 1)` per
  term), so the energy closure below holds to a few `eps(FT)`; a looser tolerance
  would trade that closure for speed.
- `0 ≤ dual_series_limit ≤ q_max(FT)`, where the first omitted term of the even
  series (degree eight in `q`, nine terms), `q^9/18!` relative to a value of at least
  one, is `eps(FT)` at `q_max` (`q_max ≈ 1.04` in `Float64`, `9.7` in `Float32`).

Smaller `thin_norm` costs one more doubling per halving. Each doubling squares the
beam transmission (`T_beam' = T_beam²`), so its relative rounding error grows like
`eps · 2^doublings ≈ eps · 2 · max(a + b, k) · area / thin_norm`; the diffuse doubling
divides by `escape = t + a_dif`, so the relative error of `t` grows only by
`1 + a_dif/escape` per doubling. Values well below the default only cost accuracy.

Accuracy: `R + T + diffuse_absorptance` and `beam_up + beam_down + beam_transmission
+ direct_absorptance` equal one to rounding in `Float32` and `Float64`, also for
layers of area `1e-10` and at conservative scattering, and the absorptances are never
negative (for physical rates, see [`CanopyRates`](@ref)). A doubling leaves the
diffuse sum unchanged and multiplies the defect of the direct sum by `1 + T_k`
(`T_k` the beam transmission of the slab being doubled), so for `d` doublings the
diffuse defect is at most `(6 + 4d) eps` and the direct one at most
`(8 + 5d) Π_k (1 + T_k) eps`; the product approaches `2^d` only when the diffuse
rates set the halving and `k` is small (`G_dir ≪ G_hemi`). The largest defect over the
test ensemble (PIFM and 4SAIL rates, clumped and unclumped) is about 15 eps.

Derivatives: at exactly conservative scattering (`absorption == 0`) the closed form
takes `sqrt(0)`, whose dual derivative is not finite; dual numbers therefore use the
series branch there (and for `q ≤ dual_series_limit`). That series is a real-analytic
(two-sided smooth) function of `absorption` through zero, so the layer derivatives
are exact there; the one-sided derivative at `ρ + τ = 1` comes from the rates
([`pifm_canopy_rates`](@ref) caps `ω` at 1). For number types other than
`AbstractFloat` the direct-beam source series runs all `series_terms` terms instead of
stopping when the values have converged: derivative components can still be filling
when the values have converged or vanished (beam rates of zero or tiny value, near
conservative scattering), and the validated `series_terms` completes the series to
`eps`. Plain-float results are those of the donor bit for bit. The value of a dual
result can differ from the plain-float result: by a few eps, amplified by the
doublings as in [`NativeTwoStream`](@ref), in sub-slabs on the even-series branch
(`0 < q ≤ dual_series_limit`), and by the last bits elsewhere, because the terms past
the float stop (each below `series_tolerance` times the sum) still round into the
value (measured over 200 000 random PIFM layers per precision: 0.26 % of `Float32` and
0.06 % of `Float64` closed-form layers differ, by at most 3 ulp). An `area` of exact
zero with a nonzero derivative component evaluates the slab, so the derivative with
respect to area at zero is the right derivative.

# Examples
```jldoctest
julia> StableTwoStream(Float32)
StableTwoStream{Float32}(0.5f0, 24, 1.1920929f-7, 0.01858136f0)
```
"""
struct StableTwoStream{FT<:Real} <: AbstractTwoStreamMethod
    thin_norm::FT
    series_terms::Int
    series_tolerance::FT
    dual_series_limit::FT

    function StableTwoStream(
        thin_norm::Real,
        series_terms::Integer,
        series_tolerance::Real,
        dual_series_limit::Real,
    )
        same_precision(thin_norm, series_tolerance, dual_series_limit)
        S = promote_type(typeof(thin_norm), typeof(series_tolerance), typeof(dual_series_limit))
        P = primal_type(S)
        _checked(thin_norm, x -> _min_thin_norm(P) <= x <= STABLE_MAX_THIN_NORM,
            "StableTwoStream thin_norm must be finite and in [eps^(1/4), 1]")
        0 < series_terms <= typemax(Int) && _series_complete(primal(thin_norm), series_terms, eps(P)) ||
            throw(ArgumentError("StableTwoStream series_terms must be in 1:typemax(Int) and complete the series to eps (thin_norm^N/N! (N+1)/(N+1-thin_norm) <= eps)"))
        _checked(series_tolerance, x -> zero(x) <= x <= eps(P),
            "StableTwoStream series_tolerance must be finite and in [0, eps]")
        _checked(dual_series_limit, x -> zero(x) <= x && _even_series_remainder(x) <= eps(P),
            "StableTwoStream dual_series_limit must be finite, nonnegative and keep the even series exact to eps (q^9/18! <= eps)")
        return new{S}(
            convert(S, thin_norm),
            Int(series_terms),
            convert(S, series_tolerance),
            convert(S, dual_series_limit),
        )
    end
end

# Whether N terms complete the source series to `tol` relative to its first term: the
# terms after the first n are bounded by R(n) = x^n/n! · (n+1)/(n+1-x) (series of
# exp(x), 0 < x ≤ 1), which decreases with n, so R(N) ≤ tol holds once R(n) ≤ tol for
# some n ≤ N; the loop stops there (no work proportional to a huge N).
function _series_complete(x, N::Integer, tol)
    term = one(x)
    n = 0
    while n < N
        n += 1
        term *= x / n
        term * (n + 1) / (n + 1 - x) <= tol && return true
    end
    return false
end

# First term the even series in q omit, relative to a value of at least one (cosh,
# sinh(√q)/√q; (cosh(√q)-1)/q is ≥ 1/2 with a smaller omitted term): q^(n+1)/(2n+2)!
# for degree n = EVEN_SERIES_DEGREE.
function _even_series_remainder(q)
    term = one(q)
    for j in 1:(EVEN_SERIES_DEGREE + 1)
        term *= q / ((2j - 1) * 2j)
    end
    return term
end

function StableTwoStream(
    ::Type{FT} = Float64;
    thin_norm::Real = primal_type(FT)(STABLE_THIN_NORM),
    series_terms::Integer = precision(primal_type(FT)),
    series_tolerance::Real = eps(primal_type(FT)),
    dual_series_limit::Real = sqrt(sqrt(eps(primal_type(FT)))),
) where {FT<:Real}
    S = common_scalar_type(FT, thin_norm, series_tolerance, dual_series_limit)
    return StableTwoStream(
        convert(S, thin_norm),
        series_terms,
        convert(S, series_tolerance),
        convert(S, dual_series_limit),
    )
end

Base.eltype(::Type{<:StableTwoStream{FT}}) where {FT} = FT
@inline _precision_operands(m::StableTwoStream) = (m,)

"""
    LayerResponse(reflection, transmission, beam_up, beam_down, beam_transmission,
                  direct_absorptance, diffuse_absorptance)

Response of a homogeneous canopy layer with black boundaries: the five numbers of a
[`LayerOperator`](@ref) plus the layer absorptances, integrated inside the layer (not
obtained from flux differences). Built by [`layer_response`](@ref);
`LayerOperator(response)` drops the absorptances.

# Fields
- `reflection::FT`, `transmission::FT`: diffuse reflectance `R` and transmittance `T`.
- `beam_up::FT`, `beam_down::FT`: diffuse escape at the top and at the bottom from a
  unit horizontal direct beam at the top.
- `beam_transmission::FT`: unscattered direct-beam transmittance `exp(-k · area)`.
- `direct_absorptance::FT`: absorbed fraction of a unit direct beam at the top.
- `diffuse_absorptance::FT`: absorbed fraction of unit diffuse flux on either face.

For each unit input the parts add up to one: `R + T + diffuse_absorptance = 1` and
`beam_up + beam_down + beam_transmission + direct_absorptance = 1`. The second holds
when the rates partition the intercepted beam, `beam_up + beam_down + extinction ·
beam_absorptance = extinction` (true for [`pifm_canopy_rates`](@ref),
[`foursail_canopy_rates`](@ref) and the five-argument [`CanopyRates`](@ref)
constructor; see there for hand-built rates).

# Examples
```jldoctest
julia> resp = layer_response(StableTwoStream(), pifm_canopy_rates(0.1, 0.05, 0.5, 0.6, 0.8), 1.2);

julia> resp.reflection + resp.transmission + resp.diffuse_absorptance ≈ 1
true
```
"""
struct LayerResponse{FT<:Real} <: RadiationRecord
    reflection::FT
    transmission::FT
    beam_up::FT
    beam_down::FT
    beam_transmission::FT
    direct_absorptance::FT
    diffuse_absorptance::FT

    function LayerResponse{FT}(
        reflection::FT,
        transmission::FT,
        beam_up::FT,
        beam_down::FT,
        beam_transmission::FT,
        direct_absorptance::FT,
        diffuse_absorptance::FT,
    ) where {FT<:Real}
        same_precision(FT)
        return new{FT}(
            reflection,
            transmission,
            beam_up,
            beam_down,
            beam_transmission,
            direct_absorptance,
            diffuse_absorptance,
        )
    end
end

@inline function LayerResponse(
    reflection::Real,
    transmission::Real,
    beam_up::Real,
    beam_down::Real,
    beam_transmission::Real,
    direct_absorptance::Real,
    diffuse_absorptance::Real,
)
    FT = common_scalar_type(
        reflection,
        transmission,
        beam_up,
        beam_down,
        beam_transmission,
        direct_absorptance,
        diffuse_absorptance,
    )
    return LayerResponse{FT}(
        convert(FT, reflection),
        convert(FT, transmission),
        convert(FT, beam_up),
        convert(FT, beam_down),
        convert(FT, beam_transmission),
        convert(FT, direct_absorptance),
        convert(FT, diffuse_absorptance),
    )
end

Base.eltype(::Type{<:LayerResponse{FT}}) where {FT} = FT
Base.convert(::Type{LayerResponse{FT}}, r::LayerResponse) where {FT} =
    _convert_record(LayerResponse{FT}, r)

LayerOperator(r::LayerResponse{FT}) where {FT} = LayerOperator{FT}(
    r.reflection,
    r.transmission,
    r.beam_up,
    r.beam_down,
    r.beam_transmission,
)

"""
    layer_response(method::StableTwoStream, rates::CanopyRates, area)

[`LayerResponse`](@ref) of a homogeneous layer of one-sided area `area` (per unit
ground area) with differential `rates`, including the direct and diffuse layer
absorptances. The direct-beam absorptance uses `rates.beam_absorptance` for the
unscattered beam, so it stays nonnegative and accurate at conservative scattering.

`area` must be finite and in `[0, STABLE_MAX_LAYER_AREA]` (`1e3`; `ArgumentError`
otherwise: real layers stay below about 10, and larger areas are outside the
supported numerical domain); an exact zero
(value and every derivative component) returns the identity response
`LayerResponse(0, 1, 0, 0, 1, 0, 0)`. Zero extinction gives zero direct absorptance and
unit beam transmission (leaves with no projection toward the sun, or the `μ = 0`
sentinel of [`pifm_canopy_rates`](@ref), which needs `has_beam = false` in
[`solve_column_responses!`](@ref)).
The scalars must share one precision (see [`CanopyRates`](@ref)).

# Examples
```jldoctest
julia> rates = pifm_canopy_rates(0.45, 0.45, 0.5, 0.5, 0.3);  # weakly absorbing NIR leaf

julia> resp = layer_response(StableTwoStream(), rates, 1e-6);

julia> resp.direct_absorptance > 0 && resp.diffuse_absorptance > 0
true
```
"""
@inline function layer_response(method::StableTwoStream, rates::CanopyRates, area::Real)
    FT = common_scalar_type(_precision_operands(method)..., rates, area)
    a = _checked(convert(FT, area), _valid_layer_area, "layer area must be finite and in [0, STABLE_MAX_LAYER_AREA]")
    return _layer_response(method, convert(CanopyRates{FT}, rates), a)
end

# `layer_operator` with StableTwoStream: the five operator numbers of the response
# (area checked as in `layer_response`: an infinite area would never stop halving).
@inline function _layer_operator(method::StableTwoStream, rates::CanopyRates, lai)
    _checked(lai, _valid_layer_area, "layer area must be finite and in [0, STABLE_MAX_LAYER_AREA]")
    return LayerOperator(_layer_response(method, rates, lai))
end

# Integrate the third column of the thin-slab transfer matrix and its diffuse
# intensity integral. Keeping the integral avoids subtracting transmitted flux
# from incident flux to obtain absorptance in optically thin layers.
@inline function _thin_beam_source(method::StableTwoStream, h, a, b, su, sd, K)
    FT = typeof(h)
    D = U = down = up = integral = zero(FT)
    B = one(FT)
    tol = convert(FT, method.series_tolerance)
    if !(exact_zero(su) && exact_zero(sd))
        for j in 1:method.series_terms
            f = h / FT(j)
            D, U, B = f * (-a * D + b * U + sd * B),
                      f * (-b * D + a * U - su * B), -f * K * B
            down += D
            up += U
            integral += (D + U) * (h / FT(j + 1))
            # Plain floats stop as the donor does. Other number types (dual numbers) run
            # all `series_terms` terms: their derivative components can still be filling
            # when the values have converged or vanished (beam rates of zero or tiny
            # value), and the validated term count completes the series to eps anyway.
            FT <: AbstractFloat &&
                max(abs(D), abs(U), abs(B)) <= tol * max(abs(down), abs(up)) && break
        end
    end
    return down, up, integral
end

@inline _divide_by(value, den, invden) = isfinite(primal(invden)) ? value * invden : value / den

# Sub-slab diffuse operator, diffuse absorptance and the two intensity path integrals
# (`sinh(mh)/m` and `sinh(mh)/m + (a+b)(cosh(mh)-1)/m²`). Plain floats: the closed form
# of CanopyColumn. Other number types at small q = m²h²: the even series in q, with
# the closed-form numerator and denominator multiplied by exp(mh), smooth through
# m → 0 (at q = 0 both forms give the same value). The series branch forms q from
# the dimensionless optical depths `absorb·h` and `b·h` and never forms h², so zero
# rates in a huge layer give q = 0 instead of 0 · Inf.
@inline function _thin_diffuse(method::StableTwoStream, h, absorb, a, b)
    FT = typeof(h)
    o = one(FT)
    if !(FT <: AbstractFloat)
        absorb_h, b_h = absorb * h, b * h
        q = absorb_h * (absorb_h + FT(2) * b_h)
        if primal(q) <= primal(method.dual_series_limit)
            s0 = even_sinh_s0(q)
            vt = h * s0
            dt = even_cosh_c0(q) + (a * h) * s0
            s1 = even_cosh_m1_s1(q)
            return (;
                r = b_h * s0 / dt,
                t = o / dt,
                a_dif = (q * s1 + absorb_h * s0) / dt,
                sinh_over_m = vt,
                path_up = vt + ((a + b) * h) * (h * s1),
            )
        end
    end
    m2 = absorb * (absorb + FT(2) * b)
    m = sqrt(m2)
    x = m * h
    e = exp(-x)
    v = iszero(x) ? h : h * (-expm1(-FT(2) * x) / (FT(2) * x))
    den = (o + e * e) / FT(2) + a * v
    r, t = b * v / den, e / den
    a_dif = (expm1(-x)^2 / FT(2) + absorb * v) / den
    sinh_over_m = iszero(x) ? h : h * (sinh(x) / x)
    half_x = x / FT(2)
    sinhc_half = iszero(half_x) ? o : sinh(half_x) / half_x
    # The homogeneous response to unit upward flux at the slab top contributes
    # sinh(mh)/m + (a+b)(cosh(mh)-1)/m² to the intensity integral.
    path_up = sinh_over_m + (a + b) * (h * sinhc_half)^2 / FT(2)
    return (; r, t, a_dif, sinh_over_m, path_up)
end

# Rates and area of one scalar type (checked and converted by `layer_response`).
@inline function _layer_response(method::StableTwoStream, rates::CanopyRates, pai)
    FT = typeof(pai)
    z, o = zero(FT), one(FT)
    exact_zero(pai) && return LayerResponse{FT}(z, o, z, z, o, z, z)
    absorb, b, su, sd, K, α = rates.absorption, rates.backscatter, rates.beam_up,
        rates.beam_down, rates.extinction, rates.beam_absorptance
    thin_norm = convert(FT, method.thin_norm)
    a = absorb + b
    h, doublings = pai, 0
    while primal(h * max(a + b, K)) > primal(thin_norm)
        h /= FT(2)
        doublings += 1
    end
    slab = _thin_diffuse(method, h, absorb, a, b)
    r, t, a_dif = slab.r, slab.t, slab.a_dif

    down, up, integral = _thin_beam_source(method, h, a, b, su, sd, K)
    u = -up * t
    d = down + b * slab.sinh_over_m * u
    beam = exp(-K * h)
    a_dir = exact_zero(K) ? z : α * (-expm1(-K * h)) + absorb * (integral + u * slab.path_up)

    for _ in 1:doublings
        escape = t + a_dif
        den = escape * (o + r)
        invden = inv(den)
        a_dir += a_dir * beam + a_dif * ((d + u * beam) / escape)
        a_dif += a_dif * (t / escape)
        r, t, u, d, beam = r + t * _divide_by(t * r, den, invden),
                            t * _divide_by(t, den, invden),
                            u + t * _divide_by(r * d + u * beam, den, invden),
                            d * beam + t * _divide_by(d + r * u * beam, den, invden),
                            beam * beam
    end
    return LayerResponse{FT}(r, t, u, d, beam, a_dir, a_dif)
end

"""
    ColumnResponseWorkspace(::Type{FT}, n_layers::Integer)
    ColumnResponseWorkspace(direct_absorption, diffuse_absorption, beam, reflectance, source)

Caller-owned buffers for [`solve_column_responses!`](@ref): the layer absorptances
for unit direct and unit diffuse incidence (`n_layers` entries each) and three
interface profiles (`n_layers + 1` entries each, top to bottom) for unit direct
incidence: the unscattered `beam`, the diffuse `reflectance` of everything below an
interface, and the upward diffuse `source` at an interface from the direct beam.
The vectors must be distinct, must not overlap, and the interface vectors must share
their axes, as must the two layer vectors.

Each of the five buffers may be any writable `AbstractVector` of the one element type,
independently of the others (a `Vector` next to a view of another array works), so a
caller that stores layers ground to top passes reversed views, for example
`view(x, reverse(eachindex(x)))`, and receives results in its own order with the same
bits.

Buffers taken from one allocation must be views of the same parent object (disjoint
index ranges of one parent are accepted). Buffers that reach one allocation through
different parent objects, such as a view of an array and a view of its `reshape`, are
rejected even when their cells do not overlap: the overlap check for that case is
conservative.

# Examples
```jldoctest
julia> ws = ColumnResponseWorkspace(Float64, 3);

julia> (length(ws.direct_absorption), length(ws.beam))
(3, 4)
```
"""
struct ColumnResponseWorkspace{
    FT<:Real,
    D<:AbstractVector{FT},
    F<:AbstractVector{FT},
    B<:AbstractVector{FT},
    R<:AbstractVector{FT},
    S<:AbstractVector{FT},
}
    direct_absorption::D
    diffuse_absorption::F
    beam::B
    reflectance::R
    source::S

    function ColumnResponseWorkspace(
        direct_absorption::D,
        diffuse_absorption::F,
        beam::B,
        reflectance::R,
        source::S,
    ) where {FT<:Real,D<:AbstractVector{FT},F<:AbstractVector{FT},B<:AbstractVector{FT},
             R<:AbstractVector{FT},S<:AbstractVector{FT}}
        same_precision(beam)
        axes(direct_absorption) == axes(diffuse_absorption) ||
            throw(DimensionMismatch("ColumnResponseWorkspace layer vectors must share axes"))
        axes(beam) == axes(reflectance) == axes(source) ||
            throw(DimensionMismatch("ColumnResponseWorkspace interface vectors must share axes"))
        length(beam) == length(direct_absorption) + 1 ||
            throw(DimensionMismatch("ColumnResponseWorkspace requires length(beam) == length(direct_absorption) + 1"))
        _disjoint_hemispheric_buffers((direct_absorption, diffuse_absorption, beam, reflectance, source), ())
        return new{FT,D,F,B,R,S}(direct_absorption, diffuse_absorption, beam, reflectance, source)
    end
end

function ColumnResponseWorkspace(::Type{FT}, n_layers::Integer) where {FT<:Real}
    same_precision(FT)
    n_layers >= 0 || throw(ArgumentError("n_layers must be nonnegative"))
    n = Int(n_layers)
    return ColumnResponseWorkspace(
        Vector{FT}(undef, n),
        Vector{FT}(undef, n),
        Vector{FT}(undef, n + 1),
        Vector{FT}(undef, n + 1),
        Vector{FT}(undef, n + 1),
    )
end

Base.eltype(::Type{<:ColumnResponseWorkspace{FT}}) where {FT} = FT

"""
    solve_column_responses!(ws::ColumnResponseWorkspace, layers::AbstractVector{<:LayerResponse},
                            soil_direct, soil_diffuse, has_beam::Bool)

Add a top-to-bottom stack of [`LayerResponse`](@ref)s over Lambertian ground and
fill the layer absorptances for unit direct and for unit diffuse irradiance at the
top in one pass (`ws.direct_absorption`, `ws.diffuse_absorption`), with zero
allocations. `soil_direct` is the ground albedo for the direct beam reaching it and
`soil_diffuse` the albedo for diffuse light; all ground reflection is diffuse.

`has_beam = false` is the horizon convention (solar zenith cosine zero): the beam
profile, the direct absorptances, the direct ground absorption and the direct top
reflection are all zero; the diffuse response is unchanged. Layers whose rates were
built at `μ = 0` ([`pifm_canopy_rates`](@ref)) carry the sentinel extinction `K = 0`,
so their `beam_transmission` is one: such layers **must** be solved with
`has_beam = false`. With `has_beam = true` they would pass a unit beam unattenuated to
the ground, which is the response of leaves with zero projection (`G_dir = 0`), not of
a sun at the horizon.

Return `(; direct_absorption, diffuse_absorption, ground_direct, ground_diffuse,
reflected_direct, reflected_diffuse)`: for each unit input the ground absorption and
the reflection at the top, so that `sum(direct_absorption) + ground_direct +
reflected_direct == 1` (for `has_beam`) and `sum(diffuse_absorption) +
ground_diffuse + reflected_diffuse == 1` to rounding. `ws.beam`, `ws.reflectance` and
`ws.source` keep the interface profiles of the backward sweep.

The adding sweep divides by `T + A_dif + R (1 - R_below)` (equal to `1 - R R_below`
in exact arithmetic, without its cancellation) and is CanopyColumn's
`canopy_two_stream_absorption!` operation for operation: for a caller that orders
layers ground to top, passing every vector reversed (`view(x, reverse(eachindex(x)))`,
layers, workspace vectors) reproduces it bit for bit.

The scalars must share the precision of `ws` (`ArgumentError` otherwise), the
albedos must be finite and in `[0, 1]` (`ArgumentError`), and the lengths must match
(`DimensionMismatch`).

# Examples
```jldoctest
julia> m = StableTwoStream();

julia> layers = [layer_response(m, pifm_canopy_rates(0.1, 0.05, 0.5, 0.6, 0.8), area) for area in (0.8, 1.5)];

julia> sol = solve_column_responses!(ColumnResponseWorkspace(Float64, 2), layers, 0.15, 0.12, true);

julia> sum(sol.direct_absorption) + sol.ground_direct + sol.reflected_direct ≈ 1
true
```
"""
@inline function solve_column_responses!(
    ws::ColumnResponseWorkspace,
    layers::AbstractVector{<:LayerResponse},
    soil_direct::Real,
    soil_diffuse::Real,
    has_beam::Bool,
)
    FT = eltype(ws)
    common_scalar_type(ws.beam, layers, soil_direct, soil_diffuse) === FT ||
        throw(ArgumentError("ColumnResponseWorkspace element type must match promoted input type"))
    n = length(layers)
    length(ws.direct_absorption) == length(ws.diffuse_absorption) == n ||
        throw(DimensionMismatch("Workspace layer count does not match layers"))
    # The sweep indexes without bounds checks: the vectors may have been resized since
    # the workspace was built.
    length(ws.beam) == length(ws.reflectance) == length(ws.source) == n + 1 ||
        throw(DimensionMismatch("Workspace interface vectors must have length(layers) + 1 entries"))
    ad = _checked(convert(FT, soil_direct), _unit_interval, "ground albedos must be finite and in [0, 1]")
    af = _checked(convert(FT, soil_diffuse), _unit_interval, "ground albedos must be finite and in [0, 1]")
    out = _response_column_sweep!(
        column_view(ws.direct_absorption),
        column_view(ws.diffuse_absorption),
        column_view(ws.beam),
        column_view(ws.reflectance),
        column_view(ws.source),
        column_view(layers),
        n,
        ad,
        af,
        has_beam,
    )
    return (;
        direct_absorption = ws.direct_absorption,
        diffuse_absorption = ws.diffuse_absorption,
        out...,
    )
end
