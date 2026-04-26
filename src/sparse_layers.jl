# Variational dropout layers and main options.

"""
    Comment
"""
abstract type layer_sparse end

abstract type lstm_sparse <: layer_sparse end
abstract type dense_sparse <: layer_sparse end


clip(v; thresh = 8f0) = clamp(v, -thresh, thresh)


function initialstates(lstm::lstm_sparse)
    return Flux.zeros_like(lstm.Wh, size(lstm.Wh, 2)), Flux.zeros_like(lstm.Wh, size(lstm.Wh, 2))
end

(lstm::lstm_sparse)(x::AbstractVecOrMat) = lstm(x, initialstates(lstm))

function (m::dense_sparse)(x::AbstractArray)
    Flux._size_check(m, x, 1 => size(m.weight, 2))
    return reshape(m(reshape(x, size(x, 1), :)), :, size(x)[2: end]...)
end


mutable struct LSTMCellVD{T <: Real, V <: Real} <: lstm_sparse
    Wi  ::Array{T, 2}
    Wh  ::Array{T, 2}
    bias::Array{T, 1}

    _rng::AbstractRNG

    logσᵢ::Array{T, 2}
    logσₕ::Array{T, 2}

    mask_αᵢ::Array{Bool, 2}
    mask_αₕ::Array{Bool, 2}

    noiseᵢ::Array{T, 2}
    noiseₕ::Array{T, 2}

    τ::V
end

Flux.@layer :noexpand LSTMCellVD trainable = (Wi, Wh, bias, logσᵢ, logσₕ,)

function LSTMCellVD((in, out)::Pair;
                   init_kernel = Flux.glorot_uniform,
                   init_recurrent_kernel = Flux.glorot_uniform,
                   rng = Xoshiro(42), logσᵢ = -3f0, logσₕ = -3f0, τ = 3f0, bias = true)
    Wi = init_kernel(out * 4, in)
    Wh = init_recurrent_kernel(out * 4, out)
    b  = Flux.create_bias(Wi, bias, out * 4)

    logσᵢ = logσᵢ * ones32(out * 4, in)
    logσₕ = logσₕ * ones32(out * 4, out)

    mask_αᵢ = ones(Bool, out * 4, in)
    mask_αₕ = ones(Bool, out * 4, out)

    cell = LSTMCellVD(Wi, Wh, b, rng, logσᵢ, logσₕ, mask_αᵢ, mask_αₕ, zeros32(out * 4, in), zeros32(out * 4, out), τ)

    return cell
end

function (m::LSTMCellVD)(x::AbstractVecOrMat, (h, c))
    Flux._size_check(m, x, 1 => size(m.Wi, 2))

    b = m.bias
    g = (m.Wi .+ m.noiseᵢ) .* m.mask_αᵢ * x .+ (m.Wh .+ m.noiseₕ) .* m.mask_αₕ * h .+ b
    input, forget, cell, output = Flux.chunk(g, 4; dims = 1)

    c = @. sigmoid_fast(forget) * c + sigmoid_fast(input) * tanh_fast(cell)
    h = @. sigmoid_fast(output) * tanh_fast(c)
    return h, (h, c)
end

Base.show(io::IO, m::LSTMCellVD) = print(io, "LSTMCellVD(", size(m.Wi, 2), " => ", size(m.Wi, 1) ÷ 4, ")")


mutable struct LSTMCellVD_gated{T <: Real, V <: Real} <: lstm_sparse
    Wi  ::Array{T, 2}
    Wh  ::Array{T, 2}
    bias::Array{T, 1}

    zˣ::Array{T, 2}
    zʰ::Array{T, 2}
    zᵍ::Array{T, 2}

    _rng::AbstractRNG

    logσᵢ::Array{T, 2}
    logσₕ::Array{T, 2}
    logσˣ::Array{T, 2}
    logσʰ::Array{T, 2}
    logσᵍ::Array{T, 2}

    mask_αᵢ::Array{Bool, 2}
    mask_αₕ::Array{Bool, 2}
    mask_αˣ::Array{Bool, 2}
    mask_αʰ::Array{Bool, 2}
    mask_αᵍ::Array{Bool, 2}

    noiseᵢ::Array{T, 2}
    noiseₕ::Array{T, 2}
    noiseˣ::Array{T, 2}
    noiseʰ::Array{T, 2}
    noiseᵍ::Array{T, 2}

    τ::V
end

Flux.@layer :noexpand LSTMCellVD_gated trainable = (Wi, Wh, bias, zˣ, zʰ, zᵍ, logσᵢ, logσₕ, logσˣ, logσʰ, logσᵍ)

function LSTMCellVD_gated((in, out)::Pair;
                   init_kernel = Flux.glorot_uniform,
                   init_recurrent_kernel = Flux.glorot_uniform,
                   rng = Xoshiro(42), logσᵢ_init = -3f0, logσₕ_init = -3f0, τ = 3f0, bias = true)
    Wi = init_kernel(out * 4, in)
    Wh = init_recurrent_kernel(out * 4, out)
    b  = Flux.create_bias(Wi, bias, out * 4)

    zˣ = ones32(in, 1)
    zʰ = ones32(out, 1)
    zᵍ = ones32(out * 4, 1)

    logσᵢ = logσᵢ_init * ones32(out * 4, in)
    logσₕ = logσₕ_init * ones32(out * 4, out)
    logσˣ = logσᵢ_init * ones32(in, 1)
    logσʰ = logσₕ_init * ones32(out, 1)
    logσᵍ = logσₕ_init * ones32(out * 4, 1)

    mask_αᵢ = ones(Bool, out * 4, in)
    mask_αₕ = ones(Bool, out * 4, out)
    mask_αˣ = ones(Bool, in, 1)
    mask_αʰ = ones(Bool, out, 1)
    mask_αᵍ = ones(Bool, out * 4, 1)

    cell = LSTMCellVD_gated(Wi, Wh, b, zˣ, zʰ, zᵍ, rng, logσᵢ, logσₕ, logσˣ, logσʰ, logσᵍ, mask_αᵢ, mask_αₕ, mask_αˣ, mask_αʰ, mask_αᵍ, zeros32(out * 4, in), zeros32(out * 4, out), zeros32(in, 1), zeros32(out, 1), zeros32(out * 4, 1), τ)

    return cell
end

function (m::LSTMCellVD_gated)(x::AbstractVecOrMat, (h, c))
    Flux._size_check(m, x, 1 => size(m.Wi, 2))

    b = m.bias
    g = ((m.Wi .+ m.noiseᵢ) .* m.mask_αᵢ * (x .* m.noiseˣ .* m.mask_αˣ) .+ (m.Wh .+ m.noiseₕ) .* m.mask_αₕ * h) .* m.noiseᵍ .* m.mask_αᵍ .+ b
    input, forget, cell, output = Flux.chunk(g, 4; dims = 1)

    c = @. sigmoid_fast(forget) * c + sigmoid_fast(input) * tanh_fast(cell)
    h = @. sigmoid_fast(output) * tanh_fast(c) * m.noiseʰ * m.mask_αʰ
    return h, (h, c)
end

Base.show(io::IO, m::LSTMCellVD_gated) = print(io, "LSTMCellVD_gated(", size(m.Wi, 2), " => ", size(m.Wi, 1) ÷ 4, ")")


mutable struct LSTMCell_L₀{T <: Real, V <: Real} <: lstm_sparse
    Wi  ::Array{T, 2}
    Wh  ::Array{T, 2}
    bias::Array{T, 1}

    _rng::AbstractRNG

    zᵢ::Array{T, 2}
    zₕ::Array{T, 2}

    logαᵢ::Array{T, 2}
    logαₕ::Array{T, 2}

    β::V
    γ::V
    ζ::V

    λ₂::V
    λ₀::V

    is_train::Bool
end

Flux.@layer :noexpand LSTMCell_L₀ trainable = (Wi, Wh, bias, logαᵢ, logαₕ,)

function LSTMCell_L₀((in, out)::Pair;
                   init_kernel = Flux.glorot_uniform,
                   init_recurrent_kernel = Flux.glorot_uniform,
                   rng = Xoshiro(42), logα_init = 1f0, β = Float32(2 / 3), γ = -1f-1, ζ = 1.1f0, λ₂ = 5f-4, λ₀ = 2f-6, bias = true)
    Wi = init_kernel(out * 4, in)
    Wh = init_recurrent_kernel(out * 4, out)
    b  = Flux.create_bias(Wi, bias, out * 4)

    zᵢ = ones32(out * 4, in)
    zₕ = ones32(out * 4, out)

    logαᵢ = randn(rng, Float32, out * 4, in) * 1f-1 .+ logα_init
    logαₕ = randn(rng, Float32, out * 4, out) * 1f-1 .+ logα_init

    cell = LSTMCell_L₀(Wi, Wh, b, rng, zᵢ, zₕ, logαᵢ, logαₕ, β, γ, ζ, λ₂, λ₀, true)

    return cell
end

function (m::LSTMCell_L₀)(x::AbstractVecOrMat, (h, c))
    Flux._size_check(m, x, 1 => size(m.Wi, 2))

    b = m.bias
    g = m.Wi .* m.zᵢ * x .+ m.Wh .* m.zₕ * h .+ b
    input, forget, cell, output = Flux.chunk(g, 4; dims = 1)

    c = @. sigmoid_fast(forget) * c + sigmoid_fast(input) * tanh_fast(cell)
    h = @. sigmoid_fast(output) * tanh_fast(c)
    return h, (h, c)
end

Base.show(io::IO, m::LSTMCell_L₀) = print(io, "LSTMCell_L₀(", size(m.Wi, 2), " => ", size(m.Wi, 1) ÷ 4, ")")


mutable struct LSTMCell_L₀_gated{T <: Real, V <: Real} <: lstm_sparse
    Wi  ::Array{T, 2}
    Wh  ::Array{T, 2}
    bias::Array{T, 1}

    _rng::AbstractRNG

    zᵢ::Array{T, 2}
    zₕ::Array{T, 2}
    zᵍ::Array{T, 2}

    logαᵢ::Array{T, 2}
    logαₕ::Array{T, 2}
    logαᵍ::Array{T, 2}

    β::V
    γ::V
    ζ::V

    λ₂::V
    λ₀::V

    is_train::Bool
end

Flux.@layer :noexpand LSTMCell_L₀_gated trainable = (Wi, Wh, bias, logαᵢ, logαₕ, logαᵍ,)

function LSTMCell_L₀_gated((in, out)::Pair;
                   init_kernel = Flux.glorot_uniform,
                   init_recurrent_kernel = Flux.glorot_uniform,
                   rng = Xoshiro(42), logα_init = 1f0, β = Float32(2 / 3), γ = -1f-1, ζ = 1.1f0, λ₂ = 5f-4, λ₀ = 2f-6, bias = true)
    Wi = init_kernel(out * 4, in)
    Wh = init_recurrent_kernel(out * 4, out)
    b  = Flux.create_bias(Wi, bias, out * 4)

    zᵢ = ones32(out * 4, 1)
    zₕ = ones32(1, out)
    zᵍ = ones32(out * 4, 1)

    logαᵢ = randn(rng, Float32, out * 4, 1) * 1f-1 .+ logα_init
    logαₕ = randn(rng, Float32, 1, out) * 1f-1 .+ logα_init
    logαᵍ = randn(rng, Float32, out * 4, 1) * 1f-1 .+ logα_init

    cell = LSTMCell_L₀_gated(Wi, Wh, b, rng, zᵢ, zₕ, zᵍ, logαᵢ, logαₕ, logαᵍ, β, γ, ζ, λ₂, λ₀, true)

    return cell
end

function (m::LSTMCell_L₀_gated)(x::AbstractVecOrMat, (h, c))
    Flux._size_check(m, x, 1 => size(m.Wi, 2))

    b = m.bias
    g = m.Wi .* m.zᵢ * x .+ m.Wh .* (m.zᵍ * m.zₕ) * h .+ b
    input, forget, cell, output = Flux.chunk(g, 4; dims = 1)

    c = @. sigmoid_fast(forget) * c + sigmoid_fast(input) * tanh_fast(cell)
    h = @. sigmoid_fast(output) * tanh_fast(c)
    return h, (h, c)
end

Base.show(io::IO, m::LSTMCell_L₀_gated) = print(io, "LSTMCell_L₀_gated(", size(m.Wi, 2), " => ", size(m.Wi, 1) ÷ 4, ")")


mutable struct DenseVD{T <: Real, V <: Real, F} <: dense_sparse
    weight::Array{T, 2}
    bias  ::Array{T, 1}
    σ::F

    _rng::AbstractRNG
    logσ::Array{T, 2}
    mask_α::Array{Bool, 2}
    τ::V

    function DenseVD(W::Array{T, 2}, bias = true, σ::F = identity, rng = Xoshiro(42), logσ::Array{T, 2} = -3f0 * ones32(size(W)), mask_α::Array{Bool, 2} = ones(Bool, size(W)), τ::V = 3f0) where {T <: Real, V <: Real, F}
        b = Flux.create_bias(W, bias, size(W, 1))

        return new{T, V, F}(W, b, σ, rng, logσ, mask_α, τ)
    end
end

function DenseVD((in, out)::Pair{<:Integer, <:Integer}, σ = identity; init = Flux.glorot_uniform, bias = true)
    return DenseVD(init(out, in), bias, σ, Xoshiro(42), -3f0 * ones32(out, in), ones(Bool, out, in), 3f0)
end

Flux.@layer :noexpand DenseVD trainable = (weight, bias, logσ,)

function (m::DenseVD)(x::AbstractVecOrMat)
    Flux._size_check(m, x, 1 => size(m.weight, 2))
    x32 = Flux._match_eltype(m, x)

    m.mask_α = @. (2f0 * m.logσ - log(m.weight ^ 2)) < m.τ

    σ² = exp.(2f0 * m.logσ) .* m.mask_α

    μ  = m.weight .* m.mask_α * x32
    σₒ = sqrt.(σ² * (x32 .* x32) .+ 1f-8)

    return NNlib.bias_act!(m.σ, μ .+ randn(m._rng, Float32, size(μ)) .* σₒ, m.bias)
end

function Base.show(io::IO, l::DenseVD)
    print(io, "DenseVD(", size(l.weight, 2), " => ", size(l.weight, 1))
    l.σ == identity || print(io, ", ", l.σ)
    l.bias == false && print(io, "; bias=false")
    print(io, ")")
end


mutable struct Dense_L₀{T <: Real, V <: Real, F} <: dense_sparse
    weight::Array{T, 2}
    bias  ::Array{T, 1}
    σ::F

    _rng::AbstractRNG

    z::Array{T, 2}

    logα::Array{T, 2}

    β::V
    γ::V
    ζ::V

    λ₂::V
    λ₀::V

    is_train::Bool

    function Dense_L₀(W::Array{T, 2}, bias = true, σ::F = identity, rng = Xoshiro(42),
        z::Array{T, 2} = ones32(size(W)),
        logα::Array{T, 2} = randn(rng, Float32, size(W)) * 1f-1 .+ 1f0,
        β::V = Float32(2 / 3), γ::V = -1f-1, ζ::V = 1.1f0, λ₂::V = 5f-4, λ₀::V = 2f-6, is_train::Bool = true) where {T <: Real, V <: Real, F}
        b = Flux.create_bias(W, bias, size(W, 1))

        return new{T, V, F}(W, b, σ, rng, z, logα, β, γ, ζ, λ₂, λ₀, is_train)
    end
end

function Dense_L₀((in, out)::Pair{<:Integer, <:Integer}, σ = identity; init = Flux.glorot_uniform, bias = true)
    return Dense_L₀(init(out, in), bias, σ, Xoshiro(42), ones32(out, in), randn(Xoshiro(42), Float32, out, in) * 1f-1 .+ 1f0, Float32(2 / 3), -1f-1, 1.1f0, 5f-4, 2f-6, true)
end

Flux.@layer :noexpand Dense_L₀ trainable = (weight, bias, logα,)

function (m::Dense_L₀)(x::AbstractVecOrMat)
    Flux._size_check(m, x, 1 => size(m.weight, 2))
    x32 = Flux._match_eltype(m, x)

    gen_noise(m)
    weight = m.weight .* m.z

    return NNlib.bias_act!(m.σ, weight * x32, m.bias)
end

function Base.show(io::IO, l::Dense_L₀)
    print(io, "Dense_L₀(", size(l.weight, 2), " => ", size(l.weight, 1))
    l.σ == identity || print(io, ", ", l.σ)
    l.bias == false && print(io, "; bias=false")
    print(io, ")")
end


mutable struct Dense_L₀_gated{T <: Real, V <: Real, F} <: dense_sparse
    weight::Array{T, 2}
    bias  ::Array{T, 1}
    σ::F

    _rng::AbstractRNG

    z::Array{T, 2}

    logα::Array{T, 2}

    β::V
    γ::V
    ζ::V

    λ₂::V
    λ₀::V

    is_train::Bool

    function Dense_L₀_gated(W::Array{T, 2}, bias = true, σ::F = identity, rng = Xoshiro(42),
        z::Array{T, 2} = ones32(1, size(W)[2]),
        logα::Array{T, 2} = randn(rng, Float32, 1, size(W)[2]) * 1f-1 .+ 1f0,
        β::V = Float32(2 / 3), γ::V = -1f-1, ζ::V = 1.1f0, λ₂::V = 5f-4, λ₀::V = 2f-6, is_train::Bool = true) where {T <: Real, V <: Real, F}
        b = Flux.create_bias(W, bias, size(W, 1))

        return new{T, V, F}(W, b, σ, rng, z, logα, β, γ, ζ, λ₂, λ₀, is_train)
    end
end

function Dense_L₀_gated((in, out)::Pair{<:Integer, <:Integer}, σ = identity; init = Flux.glorot_uniform, bias = true)
    return Dense_L₀_gated(init(out, in), bias, σ, Xoshiro(42), ones32(1, in), randn(Xoshiro(42), Float32, 1, in) * 1f-1 .+ 1f0, Float32(2 / 3), -1f-1, 1.1f0, 5f-4, 2f-6, true)
end

Flux.@layer :noexpand Dense_L₀_gated trainable = (weight, bias, logα,)

function (m::Dense_L₀_gated)(x::AbstractVecOrMat)
    Flux._size_check(m, x, 1 => size(m.weight, 2))
    x32 = Flux._match_eltype(m, x)

    gen_noise(m)
    weight = m.weight .* m.z

    return NNlib.bias_act!(m.σ, weight * x32, m.bias)
end

function Base.show(io::IO, l::Dense_L₀_gated)
    print(io, "Dense_L₀_gated(", size(l.weight, 2), " => ", size(l.weight, 1))
    l.σ == identity || print(io, ", ", l.σ)
    l.bias == false && print(io, "; bias=false")
    print(io, ")")
end


function gen_noise(m::LSTMCellVD)
    m.noiseᵢ = randn(m._rng, Float32, size(m.noiseᵢ)) .* exp.(m.logσᵢ)
    m.noiseₕ = randn(m._rng, Float32, size(m.noiseₕ)) .* exp.(m.logσₕ)

    m.mask_αᵢ = @. (2f0 * m.logσᵢ - log(m.Wi ^ 2)) < m.τ
    m.mask_αₕ = @. (2f0 * m.logσₕ - log(m.Wh ^ 2)) < m.τ

    return nothing
end

function gen_noise(m::LSTMCellVD_gated, batch_size::Integer)
    m.noiseᵢ = randn(m._rng, Float32, size(m.noiseᵢ)) .* exp.(m.logσᵢ)
    m.noiseₕ = randn(m._rng, Float32, size(m.noiseₕ)) .* exp.(m.logσₕ)
    m.noiseˣ = randn(m._rng, Float32, size(m.noiseˣ)[1], batch_size) .* exp.(m.logσˣ) .+ m.zˣ
    m.noiseʰ = randn(m._rng, Float32, size(m.noiseʰ)[1], batch_size) .* exp.(m.logσʰ) .+ m.zʰ
    m.noiseᵍ = randn(m._rng, Float32, size(m.noiseᵍ)[1], batch_size) .* exp.(m.logσᵍ) .+ m.zᵍ

    m.mask_αᵢ = @. (2f0 * m.logσᵢ - log(m.Wi ^ 2)) < m.τ
    m.mask_αₕ = @. (2f0 * m.logσₕ - log(m.Wh ^ 2)) < m.τ
    m.mask_αˣ = @. (2f0 * m.logσˣ - log(m.zˣ ^ 2)) < m.τ
    m.mask_αʰ = @. (2f0 * m.logσʰ - log(m.zʰ ^ 2)) < m.τ
    m.mask_αᵍ = @. (2f0 * m.logσᵍ - log(m.zᵍ ^ 2)) < m.τ

    return nothing
end

function gen_noise(m::LSTMCell_L₀)
    if m.is_train
        uᵢ = rand32(m._rng, size(m.zᵢ)...)
        uₕ = rand32(m._rng, size(m.zₕ)...)

        sᵢ = @. sigmoid_fast((log(uᵢ) - log(1f0 - uᵢ) + m.logαᵢ) / m.β)
        sₕ = @. sigmoid_fast((log(uₕ) - log(1f0 - uₕ) + m.logαₕ) / m.β)
    else
        sᵢ = sigmoid_fast(m.logαᵢ)
        sₕ = sigmoid_fast(m.logαₕ)
    end

    s̄ᵢ = @. sᵢ * (m.ζ - m.γ) + m.γ
    s̄ₕ = @. sₕ * (m.ζ - m.γ) + m.γ

    m.zᵢ = clamp.(s̄ᵢ, 0f0, 1f0)
    m.zₕ = clamp.(s̄ₕ, 0f0, 1f0)

    return nothing
end

function gen_noise(m::LSTMCell_L₀_gated)
    if m.is_train
        uᵢ = rand32(m._rng, size(m.zᵢ)...)
        uₕ = rand32(m._rng, size(m.zₕ)...)
        uᵍ = rand32(m._rng, size(m.zᵍ)...)

        sᵢ = @. sigmoid_fast((log(uᵢ) - log(1f0 - uᵢ) + m.logαᵢ) / m.β)
        sₕ = @. sigmoid_fast((log(uₕ) - log(1f0 - uₕ) + m.logαₕ) / m.β)
        sᵍ = @. sigmoid_fast((log(uᵍ) - log(1f0 - uᵍ) + m.logαᵍ) / m.β)
    else
        sᵢ = sigmoid_fast(m.logαᵢ)
        sₕ = sigmoid_fast(m.logαₕ)
        sᵍ = sigmoid_fast(m.logαᵍ)
    end

    s̄ᵢ = @. sᵢ * (m.ζ - m.γ) + m.γ
    s̄ₕ = @. sₕ * (m.ζ - m.γ) + m.γ
    s̄ᵍ = @. sᵍ * (m.ζ - m.γ) + m.γ

    m.zᵢ = clamp.(s̄ᵢ, 0f0, 1f0)
    m.zₕ = clamp.(s̄ₕ, 0f0, 1f0)
    m.zᵍ = clamp.(s̄ᵍ, 0f0, 1f0)

    return nothing
end

function gen_noise(m::Dense_L₀)
    if m.is_train
        u = rand32(m._rng, size(m.z)...)

        s = @. sigmoid_fast((log(u) - log(1f0 - u) + m.logα) / m.β)
    else
        s = sigmoid_fast(m.logα)
    end

    s̄ = @. s * (m.ζ - m.γ) + m.γ
    m.z = clamp.(s̄, 0f0, 1f0)

    return nothing
end

function gen_noise(m::Dense_L₀_gated)
    if m.is_train
        u = rand32(m._rng, size(m.z)...)

        s = @. sigmoid_fast((log(u) - log(1f0 - u) + m.logα) / m.β)
    else
        s = sigmoid_fast(m.logα)
    end

    s̄ = @. s * (m.ζ - m.γ) + m.γ
    m.z = clamp.(s̄, 0f0, 1f0)

    return nothing
end


function compute_KL(m::LSTMCellVD, train_size::Integer)
    k1, k2, k3 = 0.63576f0, 1.8732f0, 1.48695f0; C = -k1
    logαᵢ = @. clip(2f0 * m.logσᵢ - log(m.Wi ^ 2))
    logαₕ = @. clip(2f0 * m.logσₕ - log(m.Wh ^ 2))

    KLᵢ = @. k1 * sigmoid_fast(k2 + k3 * logαᵢ) - 5f-1 * log1p(exp(-logαᵢ)) + C
    KLₕ = @. k1 * sigmoid_fast(k2 + k3 * logαₕ) - 5f-1 * log1p(exp(-logαₕ)) + C

    return -(sum(KLᵢ) + sum(KLₕ)) / train_size
end

function compute_KL(m::LSTMCellVD_gated, train_size::Integer)
    k1, k2, k3 = 0.63576f0, 1.8732f0, 1.48695f0; C = -k1
    logαᵢ = @. clip(2f0 * m.logσᵢ - log(m.Wi ^ 2))
    logαₕ = @. clip(2f0 * m.logσₕ - log(m.Wh ^ 2))
    logαˣ = @. clip(2f0 * m.logσˣ - log(m.zˣ ^ 2))
    logαʰ = @. clip(2f0 * m.logσʰ - log(m.zʰ ^ 2))
    logαᵍ = @. clip(2f0 * m.logσᵍ - log(m.zᵍ ^ 2))

    KLᵢ = @. k1 * sigmoid_fast(k2 + k3 * logαᵢ) - 5f-1 * log1p(exp(-logαᵢ)) + C
    KLₕ = @. k1 * sigmoid_fast(k2 + k3 * logαₕ) - 5f-1 * log1p(exp(-logαₕ)) + C
    KLˣ = @. k1 * sigmoid_fast(k2 + k3 * logαˣ) - 5f-1 * log1p(exp(-logαˣ)) + C
    KLʰ = @. k1 * sigmoid_fast(k2 + k3 * logαʰ) - 5f-1 * log1p(exp(-logαʰ)) + C
    KLᵍ = @. k1 * sigmoid_fast(k2 + k3 * logαᵍ) - 5f-1 * log1p(exp(-logαᵍ)) + C

    return -(sum(KLᵢ) + sum(KLₕ) + sum(KLˣ) + sum(KLʰ) + sum(KLᵍ)) / train_size
end

function compute_reg(m::LSTMCell_L₀)
    Qᵢ = clamp.(sigmoid_fast.(m.logαᵢ .- m.β * log(-m.γ / m.ζ)), 0f0, 1f0)
    Qₕ = clamp.(sigmoid_fast.(m.logαₕ .- m.β * log(-m.γ / m.ζ)), 0f0, 1f0)

    L₀  = m.λ₀ * (sum(Qᵢ) + sum(Qₕ))
    L₂  = 5f-1 * m.λ₂ * (sum(Qᵢ .* m.Wi .^ 2) + sum(Qₕ .* m.Wh .^ 2))
    L_b = 5f-1 * m.λ₂ * sum(m.bias .^ 2)

    return L₀ + L₂ + L_b
end

function compute_reg(m::LSTMCell_L₀_gated)
    Qᵢ = clamp.(sigmoid_fast.(m.logαᵢ .- m.β * log(-m.γ / m.ζ)), 0f0, 1f0)
    Qₕ = clamp.(sigmoid_fast.(m.logαₕ .- m.β * log(-m.γ / m.ζ)), 0f0, 1f0)
    Qᵍ = clamp.(sigmoid_fast.(m.logαᵍ .- m.β * log(-m.γ / m.ζ)), 0f0, 1f0)

    L₀  = m.λ₀ * (sum(Qᵢ) + sum(Qᵍ * Qₕ))
    L₂  = 5f-1 * m.λ₂ * (sum(Qᵢ .* m.Wi .^ 2) + sum(Qᵍ * Qₕ .* m.Wh .^ 2))
    L_b = 5f-1 * m.λ₂ * sum(m.bias .^ 2)

    return L₀ + L₂ + L_b
end

function compute_KL(m::DenseVD, train_size::Integer)
    k1, k2, k3 = 0.63576f0, 1.8732f0, 1.48695f0; C = -k1
    logα = @. clip(2f0 * m.logσ - log(m.weight ^ 2))

    KL = @. k1 * sigmoid_fast(k2 + k3 * logα) - 5f-1 * log1p(exp(-logα)) + C
    return -sum(KL) / train_size
end

function compute_reg(m::Dense_L₀)
    Q = clamp.(sigmoid_fast.(m.logα .- m.β * log(-m.γ / m.ζ)), 0f0, 1f0)

    L₀  = m.λ₀ * sum(Q)
    L₂  = 5f-1 * m.λ₂ * sum(Q .* m.weight .^ 2)
    L_b = 5f-1 * m.λ₂ * sum(m.bias .^ 2)

    return L₀ + L₂ + L_b
end

function compute_reg(m::Dense_L₀_gated)
    Q = clamp.(sigmoid_fast.(m.logα .- m.β * log(-m.γ / m.ζ)), 0f0, 1f0)

    L₀  = m.λ₀ * sum(Q)
    L₂  = 5f-1 * m.λ₂ * sum(Q .* m.weight .^ 2)
    L_b = 5f-1 * m.λ₂ * sum(m.bias .^ 2)

    return L₀ + L₂ + L_b
end


function compute_ARD(m::LSTMCellVD)
    mask_αᵢ = @. (2f0 * m.logσᵢ - log(m.Wi ^ 2)) < m.τ
    mask_αₕ = @. (2f0 * m.logσₕ - log(m.Wh ^ 2)) < m.τ

    return sum(mask_αᵢ) + sum(mask_αₕ) + length(m.bias)
end

function compute_ARD(m::LSTMCellVD_gated)
    mask_αᵢ = @. (2f0 * m.logσᵢ - log(m.Wi ^ 2)) < m.τ
    mask_αₕ = @. (2f0 * m.logσₕ - log(m.Wh ^ 2)) < m.τ
    mask_αˣ = @. (2f0 * m.logσˣ - log(m.zˣ ^ 2)) < m.τ
    mask_αʰ = @. (2f0 * m.logσʰ - log(m.zʰ ^ 2)) < m.τ
    mask_αᵍ = @. (2f0 * m.logσᵍ - log(m.zᵍ ^ 2)) < m.τ

    mask = hcat(mask_αᵢ .* transpose(mask_αˣ), mask_αₕ .* transpose(mask_αʰ)) .* mask_αᵍ

    return sum(mask) + length(m.bias)
end

function compute_ARD(m::LSTMCell_L₀)
    zᵢ = @. clamp(sigmoid_fast(m.logαᵢ) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)
    zₕ = @. clamp(sigmoid_fast(m.logαₕ) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)

    return sum(zᵢ .!= 0f0) + sum(zₕ .!= 0f0) + length(m.bias)
end

function compute_ARD(m::LSTMCell_L₀_gated)
    zᵢ = @. clamp(sigmoid_fast(m.logαᵢ) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)
    zₕ = @. clamp(sigmoid_fast(m.logαₕ) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)
    zᵍ = @. clamp(sigmoid_fast(m.logαᵍ) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)

    return sum(zᵢ .!= 0f0) + sum((zᵍ * zₕ) .!= 0f0) + length(m.bias)
end

function compute_ARD(m::DenseVD)
    mask_α = @. (2f0 * m.logσ - log(m.weight ^ 2)) < m.τ

    return sum(mask_α) + length(m.bias)
end

function compute_ARD(m::Dense_L₀)
    z = @. clamp(sigmoid_fast(m.logα) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)

    return sum(z .!= 0f0) + length(m.bias)
end

function compute_ARD(m::Dense_L₀_gated)
    z = @. clamp(sigmoid_fast(m.logα) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)

    return sum((m.weight .* z) .!= 0f0) + length(m.bias)
end


function compute_ARD!(m::LSTMCellVD)
    m.mask_αᵢ = @. (2f0 * m.logσᵢ - log(m.Wi ^ 2)) < m.τ
    m.mask_αₕ = @. (2f0 * m.logσₕ - log(m.Wh ^ 2)) < m.τ

    m.logσᵢ[m.mask_αᵢ] .= -Inf32
    m.logσₕ[m.mask_αₕ] .= -Inf32

    return m
end

function compute_ARD!(m::LSTMCellVD_gated)
    m.mask_αᵢ = @. (2f0 * m.logσᵢ - log(m.Wi ^ 2)) < m.τ
    m.mask_αₕ = @. (2f0 * m.logσₕ - log(m.Wh ^ 2)) < m.τ
    m.mask_αˣ = @. (2f0 * m.logσˣ - log(m.zˣ ^ 2)) < m.τ
    m.mask_αʰ = @. (2f0 * m.logσʰ - log(m.zʰ ^ 2)) < m.τ
    m.mask_αᵍ = @. (2f0 * m.logσᵍ - log(m.zᵍ ^ 2)) < m.τ

    m.logσᵢ[m.mask_αᵢ] .= -Inf32
    m.logσₕ[m.mask_αₕ] .= -Inf32
    m.logσˣ[m.mask_αˣ] .= -Inf32
    m.logσʰ[m.mask_αʰ] .= -Inf32
    m.logσᵍ[m.mask_αᵍ] .= -Inf32

    m.noiseˣ = zeros32(size(m.noiseˣ)[1], 1)
    m.noiseʰ = zeros32(size(m.noiseʰ)[1], 1)
    m.noiseᵍ = zeros32(size(m.noiseᵍ)[1], 1)

    return m
end

function compute_ARD!(m::LSTMCell_L₀)
    m.is_train = false
    m.zᵢ = @. clamp(sigmoid_fast(m.logαᵢ) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)
    m.zₕ = @. clamp(sigmoid_fast(m.logαₕ) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)

    return m
end

function compute_ARD!(m::LSTMCell_L₀_gated)
    m.is_train = false
    m.zᵢ = @. clamp(sigmoid_fast(m.logαᵢ) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)
    m.zₕ = @. clamp(sigmoid_fast(m.logαₕ) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)
    m.zᵍ = @. clamp(sigmoid_fast(m.logαᵍ) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)

    return m
end

function compute_ARD!(m::DenseVD)
    m.mask_α = @. (2f0 * m.logσ - log(m.weight ^ 2)) < m.τ
    m.logσ[m.mask_α] .= -Inf32

    return m
end

function compute_ARD!(m::Dense_L₀)
    m.is_train = false
    m.z = @. clamp(sigmoid_fast(m.logα) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)

    return m
end

function compute_ARD!(m::Dense_L₀_gated)
    m.is_train = false
    m.z = @. clamp(sigmoid_fast(m.logα) * (m.ζ - m.γ) + m.γ, 0f0, 1f0)

    return m
end


function save_ARD(m::LSTMCellVD, path::String, idx::Integer)
    mask_αᵢ = @. (2f0 * m.logσᵢ - log(m.Wi ^ 2)) < m.τ
    mask_αₕ = @. (2f0 * m.logσₕ - log(m.Wh ^ 2)) < m.τ

    Wi = m.Wi .* mask_αᵢ
    Wh = m.Wh .* mask_αₕ

    write_matfile(path * "/LSTMCell_$(idx).mat"; Wi = Wi, Wh = Wh)

    return nothing
end

function save_ARD(m::LSTMCellVD_gated, path::String, idx::Integer)
    mask_αᵢ = @. (2f0 * m.logσᵢ - log(m.Wi ^ 2)) < m.τ
    mask_αₕ = @. (2f0 * m.logσₕ - log(m.Wh ^ 2)) < m.τ
    mask_αˣ = @. (2f0 * m.logσˣ - log(m.zˣ ^ 2)) < m.τ
    mask_αʰ = @. (2f0 * m.logσʰ - log(m.zʰ ^ 2)) < m.τ
    mask_αᵍ = @. (2f0 * m.logσᵍ - log(m.zᵍ ^ 2)) < m.τ

    Wi = m.Wi .* mask_αᵢ .* transpose(mask_αˣ) .* mask_αᵍ
    Wh = m.Wh .* mask_αₕ .* transpose(mask_αʰ) .* mask_αᵍ

    write_matfile(path * "/LSTMCell_$(idx).mat"; Wi = Wi, Wh = Wh)

    return nothing
end

function save_ARD(m::LSTMCell_L₀, path::String, idx::Integer)
    Wi = m.Wi .* m.zᵢ
    Wh = m.Wh .* m.zₕ

    write_matfile(path * "/LSTMCell_$(idx).mat"; Wi = Wi, Wh = Wh)

    return nothing
end

function save_ARD(m::LSTMCell_L₀_gated, path::String, idx::Integer)
    Wi = m.Wi .* m.zᵢ
    Wh = m.Wh .* (m.zᵍ * m.zₕ)

    write_matfile(path * "/LSTMCell_$(idx).mat"; Wi = Wi, Wh = Wh)

    return nothing
end

function save_ARD(m::DenseVD, path::String, idx::Integer)
    mask_α = @. (2f0 * m.logσ - log(m.weight ^ 2)) < m.τ

    W = m.weight .* mask_α

    write_matfile(path * "/Dense_$(idx).mat"; W = W)

    return nothing
end

function save_ARD(m::Dense_L₀, path::String, idx::Integer)
    W = m.weight .* m.z

    write_matfile(path * "/Dense_$(idx).mat"; W = W)

    return nothing
end

function save_ARD(m::Dense_L₀_gated, path::String, idx::Integer)
    W = m.weight .* m.z

    write_matfile(path * "/Dense_$(idx).mat"; W = W)

    return nothing
end


compute_trainables(m::lstm_sparse) = length(m.Wi) + length(m.Wh) + length(m.bias)
compute_trainables(m::dense_sparse) = length(m.weight) + length(m.bias)


model_ARD(model::model_BiLSTM) = model.config != 0 ? fmap(x -> compute_ARD!(x), model; exclude = x -> x isa layer_sparse) : model

function save_ARD(model::model_BiLSTM, path::String)
    if model.config != 0
        idx = [1,]

        fmap(x -> begin save_ARD(x, path, idx[end]); push!(idx, idx[end] + 1) end, model; exclude = x -> x isa layer_sparse)
    else
        return nothing
    end
end


function compute_model_complexity(model::model_BiLSTM)
    if model.config != 0
        sparsity  = []
        total_num = []

        fmap(x -> push!(sparsity, compute_ARD(x)), model; exclude = x -> x isa layer_sparse)
        fmap(x -> push!(total_num, compute_trainables(x)), model; exclude = x -> x isa layer_sparse)

        return sum(total_num), sum(sparsity)
    else
        return sum(length, trainables(model))
    end
end


function scan(cell::Union{LSTMCellVD, LSTMCell_L₀, LSTMCell_L₀_gated}, x, state)
    y = []
    gen_noise(cell)

    for x_t in eachslice(x, dims = 2)
        yt, state = cell(x_t, state)
        y = vcat(y, [yt])
    end

    return stack(y, dims = 2), state
end

function scan(cell::LSTMCellVD_gated, x, state)
    y = []
    gen_noise(cell, size(x)[end])

    for x_t in eachslice(x, dims = 2)
        yt, state = cell(x_t, state)
        y = vcat(y, [yt])
    end

    return stack(y, dims = 2), state
end