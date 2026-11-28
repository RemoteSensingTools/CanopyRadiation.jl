@inline _index_sets_overlap(i::Integer, j::Integer) = i == j
@inline _index_sets_overlap(i::Integer, r::AbstractRange) = i in r
@inline _index_sets_overlap(r::AbstractRange, j::Integer) = j in r
@inline _index_sets_overlap(r1::AbstractRange, r2::AbstractRange) = !isempty(intersect(r1, r2))
@inline _index_sets_overlap(_, _) = true

function _unwrap_nonview_parent(A::AbstractArray)
    curr = A
    while !(curr isa SubArray)
        p = parent(curr)
        p === curr && return curr
        curr = p
    end
    return curr
end

# Whether `a` and `b` may share memory. Views of one parent object are compared by
# their index ranges (disjoint ranges of one parent do not alias). Arrays rooted in
# different objects can still share storage (since Julia 1.11 `reshape` of an
# `Array` is a new `Array` on the same memory); for those, `Base.mightalias`
# decides (it compares the data identifiers of the underlying memory, and is
# conservative: it may report sharing for disjoint parts of one memory block).
function _arrays_alias(a::AbstractArray, b::AbstractArray)
    (isempty(a) || isempty(b)) && return false
    return _same_parent_alias(a, b) || (!_same_root(a, b) && Base.mightalias(a, b))
end

# Root storage object of an array (through views, reshapes and other wrappers).
function _root(A::AbstractArray)
    curr = A
    while parent(curr) !== curr
        curr = parent(curr)
    end
    return curr
end
_same_root(a::AbstractArray, b::AbstractArray) = _root(a) === _root(b)

function _same_parent_alias(a::AbstractArray, b::AbstractArray)
    ua = _unwrap_nonview_parent(a)
    ub = _unwrap_nonview_parent(b)
    ua === ub && return true
    ra = ua isa SubArray ? _unwrap_nonview_parent(parent(ua)) : ua
    rb = ub isa SubArray ? _unwrap_nonview_parent(parent(ub)) : ub
    if (ra isa SubArray) || (rb isa SubArray)
        while parent(ra) !== ra
            ra = parent(ra)
        end
        while parent(rb) !== rb
            rb = parent(rb)
        end
        return ra === rb
    end
    ra === rb || return false
    ia = ua isa SubArray ? parentindices(ua) : axes(ra)
    ib = ub isa SubArray ? parentindices(ub) : axes(rb)
    length(ia) == length(ib) || return true
    for d in eachindex(ia, ib)
        _index_sets_overlap(ia[d], ib[d]) || return false
    end
    return true
end

function _disjoint_hemispheric_buffers(outputs, inputs)
    for (i, a) in enumerate(outputs)
        any(b -> _arrays_alias(a, b), inputs) &&
            throw(ArgumentError("Output buffer aliases source input"))
        any(b -> _arrays_alias(a, b), outputs[1:(i - 1)]) &&
            throw(ArgumentError("Output buffers alias each other"))
    end
    return nothing
end
