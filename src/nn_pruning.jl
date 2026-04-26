# Pruning options for NN Models.

"""
    Comment
"""
abstract type base_strategy end


struct LVL_pruning{T <: Real} <: base_strategy
    level::T

    function LVL_pruning{T}(level::T) where T <: Real
        (0.0 < level < 100.0) || throw(DomainError(level, "Pruning level must be a percentage or a fraction of unit."))

        level = level > 1.0 ? level / 100 : level

        return new{T}(level)
    end
end

# Outer constructors
LVL_pruning(level::T) where T <: Real = LVL_pruning{T}(level)
(p::LVL_pruning)(w) = lvl_pruning(w, p.level)

function lvl_pruning(w::AbstractArray, level::Real)
    w_flatten = vec(w)
    w_sparse  = zero(w_flatten)

    p = sortperm(w_flatten; rev = true)
    n = ceil(Int64, (1 - level) * length(p))

    w_sparse[p[1: n]] = w_flatten[p[1: n]]

    return reshape(w_sparse, size(w))
end


struct THRS_pruning{T <: AbstractFloat} <: base_strategy
    thres::T

    function THRS_pruning{T}(thres::T) where T <: AbstractFloat
        (0.0 < thres < 1.0) || throw(DomainError(thres, "Pruning threshold must be a fraction of unit."))

        return new{T}(thres)
    end
end

# Outer constructors
THRS_pruning(thres::T) where T <: AbstractFloat = THRS_pruning{T}(thres)
(p::THRS_pruning)(w) = thrs_pruning(w, p.thres)

function thrs_pruning(w::AbstractArray, thres::AbstractFloat)
    w_max = maximum(abs.(w))
    w_sparse = zero(w)

    p = abs.(w) .> w_max * thres

    w_sparse[p] = w[p]

    return w_sparse
end


struct THRS_struct_pruning{T <: AbstractFloat} <: base_strategy
    thres::T

    function THRS_struct_pruning{T}(thres::T) where T <: AbstractFloat
        (0.0 < thres < 1.0) || throw(DomainError(thres, "Pruning threshold must be a fraction of unit."))

        return new{T}(thres)
    end
end

# Outer constructors
THRS_struct_pruning(thres::T) where T <: AbstractFloat = THRS_struct_pruning{T}(thres)
(p::THRS_struct_pruning)(w) = thrs_struct_pruning(w, p.thres)

function thrs_struct_pruning(w::AbstractArray, thres::AbstractFloat)
    w_dim = argmin(size(w))
    w_sum = sum(abs, w, dims = w_dim)
    w_max = maximum(w_sum)
    w_sparse = zero(w)

    p = dropdims(w_sum .> w_max * thres, dims = w_dim)

    w_dim == 1 ? w_sparse[:, p] = w[:, p] : w_sparse[p, :] = w[p, :]

    return w_sparse
end


_default_prune_exclude(x) = Functors.isleaf(x) && (x isa AbstractArray)
_idx(w) = begin w_sparse = zero(w); w_sparse[w .!= 0.0] .= 1.0; return w_sparse end

pruneable(m) = Flux.trainable(m)
pruneable(m::Dense) = (weight = m.weight,)
pruneable(m::Recurrence) = (cell = m.cell,)
pruneable(m::LSTMCell) = (Wi = m.Wi, Wh = m.Wh,)

map_filtered(f, subset, x, ys...) = map((_x, _ys...) -> _x ∈ subset ? f(_x, _ys...) : _x, x, ys...)

function walkpruneable(recurse, x, prune_fns)
    children, re = Functors.functor(x)
    pchildren = pruneable(x)
    prune_subfns, _ = Functors.functor(prune_fns)

    return re(map_filtered(recurse, pchildren, children, prune_subfns))
end

function walkpruneable(recurse, x)
    children, re = Functors.functor(x)
    pchildren = pruneable(x)

    return re(map_filtered(recurse, pchildren, children))
end

function walkpruneable_structure(recurse, x)
    children, _ = Functors.functor(x)
    pchildren = pruneable(x)

    return map_filtered(recurse, pchildren, children)
end

mappruneable(f, x; exclude = _default_prune_exclude, kwargs...) = fmap((_x, _f) -> _f(_x), x, f; walk = walkpruneable, exclude = exclude, kwargs...)
mappruneable_structure(f, x; exclude = _default_prune_exclude, kwargs...) = fmap(f, x; walk = walkpruneable_structure, exclude = exclude, kwargs...)

prune(strategies::Union{<:Tuple, <:NamedTuple}, m) = mappruneable(strategies, m)
prune(strategy, m) = prune(mappruneable_structure(_ -> strategy, m), m)
prune_idx(m) = mappruneable_structure(_idx, m)