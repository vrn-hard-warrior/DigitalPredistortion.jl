# Structures for training GL and NN models.

"""
    Comment
"""
abstract type base_algorithm end

abstract type GL_algorithm <: base_algorithm end      # Generalized Linear models training
abstract type NN_algorithm <: base_algorithm end      # Neural Network models training

# Sparse estimators
abstract type CS_algorithm <: GL_algorithm end        # Compressed Sensing based training
abstract type Bayes_algorithm <: GL_algorithm end     # Bayesian training


mutable struct LS_training{T <: Integer} <: GL_algorithm
    n_regressors::T

    LS_training{T}(n_regressors::T) where T <: Integer = n_regressors < 0 ? throw(DomainError(n_regressors, "Number of regressors must be positive.")) : new{T}(n_regressors)
end

# Outer constructors
LS_training(n_regressors::T) where T <: Integer = LS_training{T}(n_regressors)
LS_training() = LS_training{Int64}(0)


struct LS_GN_training{T <: AbstractFloat, V <: Integer} <: GL_algorithm
    μ::T
    ϵ::T
    N::V

    function LS_GN_training{T, V}(μ::T, ϵ::T, N::V) where {T <: AbstractFloat, V <: Integer}
        μ > 0.0 || throw(DomainError(μ, "Step-size parameter must be greater than 0."))
        ϵ > 0.0 || throw(DomainError(ϵ, "Stopping criterion parameter ϵ must be greater than 0."))
        N > 0 || throw(DomainError(N, "Number of iterations must be greater than 0."))

        return new{T, V}(μ, ϵ, N)
    end
end

# Outer constructors
LS_GN_training(μ::T, ϵ::T, N::V) where {T <: AbstractFloat, V <: Integer} = LS_GN_training{T, V}(μ, ϵ, N)
LS_GN_training(ϵ::T, N::V) where {T <: AbstractFloat, V <: Integer} = LS_GN_training{T, V}(1.0, ϵ, N)
LS_GN_training(N::V) where V <: Integer = LS_GN_training{Float64, V}(1.0, 1e-5, N)


struct LMS_training{T <: AbstractFloat, V <: Integer} <: GL_algorithm
    μ::T
    ϵ::T
    N_epochs::V
    batch_size::V

    function LMS_training{T, V}(μ::T, ϵ::T, N_epochs::V, batch_size::V) where {T <: AbstractFloat, V <: Integer}
        μ > 0.0 || throw(DomainError(μ, "Step-size parameter must be greater than 0."))
        ϵ > 0.0 || throw(DomainError(ϵ, "Stopping criterion parameter ϵ must be greater than 0."))
        N_epochs > 0 || throw(DomainError(N_epochs, "Number of epochs must be greater than 0."))
        batch_size > 0 || throw(DomainError(batch_size, "Batch size must be greater than 0."))

        return new{T, V}(μ, ϵ, N_epochs, batch_size)
    end
end

# Outer constructors
LMS_training(μ::T, ϵ::T, N_epochs::V, batch_size::V) where {T <: AbstractFloat, V <: Integer} = LMS_training{T, V}(μ, ϵ, N_epochs, batch_size)
LMS_training(ϵ::T, N_epochs::V, batch_size::V) where {T <: AbstractFloat, V <: Integer} = LMS_training{T, V}(1e-4, ϵ, N_epochs, batch_size)
LMS_training(N_epochs::V, batch_size::V) where V <: Integer = LMS_training{Float64, V}(1e-4, 1e-8, N_epochs, batch_size)


struct OMP_training{T <: Integer} <: CS_algorithm
    n_max::T
    SSPI::Bool

    function OMP_training{T}(n_max::T, SSPI::Bool) where T <: Integer
        n_max <= 0 && throw(DomainError(n_max, "Model must have at least 1 regressor."))

        return new{T}(n_max, SSPI)
    end
end

# Outer constructors
OMP_training(n_max::T, SSPI::Bool) where T <: Integer = OMP_training{T}(n_max, SSPI)
OMP_training(n_max::T) where T <: Integer = OMP_training{T}(n_max, false)


struct DOMP_training{T <: Integer} <: CS_algorithm
    n_max::T
    SSPI::Bool

    function DOMP_training{T}(n_max::T, SSPI::Bool) where T <: Integer
        n_max <= 0 && throw(DomainError(n_max, "Model must have at least 1 regressor."))

        return new{T}(n_max, SSPI)
    end
end

# Outer constructors
DOMP_training(n_max::T, SSPI::Bool) where T <: Integer = DOMP_training{T}(n_max, SSPI)
DOMP_training(n_max::T) where T <: Integer = DOMP_training{T}(n_max, false)


struct DOMP_fast_training{T <: Integer} <: CS_algorithm
    n_max::T

    function DOMP_fast_training{T}(n_max::T) where T <: Integer
        n_max <= 0 && throw(DomainError(n_max, "Model must have at least 1 regressor."))

        return new{T}(n_max)
    end
end

# Outer constructors
DOMP_fast_training(n_max::T) where T <: Integer = DOMP_fast_training{T}(n_max)


struct RVM_training{T <: AbstractFloat, V <: Integer} <: Bayes_algorithm
    αₜ::T
    θₜ::T
    N::V
    EM::Bool

    function RVM_training{T, V}(αₜ::T, θₜ::T, N::V, EM::Bool) where {T <: AbstractFloat, V <: Integer}
        αₜ <= 0 && throw(DomainError(αₜ, "Upper bound for α must be positive."))
        θₜ <= 0 && throw(DomainError(θₜ, "Upper bound for weights must be positive."))
        N <= 0 && throw(DomainError(N, "Number of iterations must be greater than 0."))

        return new{T, V}(αₜ, θₜ, N, EM)
    end
end

# Outer constructors
RVM_training(αₜ::T, θₜ::T, N::V, EM::Bool) where {T <: AbstractFloat, V <: Integer} = RVM_training{T, V}(αₜ, θₜ, N, EM)
RVM_training(αₜ::T, θₜ::T, N::V) where {T <: AbstractFloat, V <: Integer} = RVM_training{T, V}(αₜ, θₜ, N, false)
RVM_training(αₜ::T, N::V) where {T <: AbstractFloat, V <: Integer} = RVM_training{T, V}(αₜ, T(1e-6), N, false)
RVM_training(N::V) where V <: Integer = RVM_training{Float64, V}(1e12, 1e-6, N, false)


struct RVM_BesselK_training{T <: AbstractFloat, V <: Integer} <: Bayes_algorithm
    ϵ₀::T
    ϵ::T
    η::T
    N::V

    function RVM_BesselK_training{T, V}(ϵ₀::T, ϵ::T, η::T, N::V) where {T <: AbstractFloat, V <: Integer}
        ϵ₀ <= 0 && throw(DomainError(ϵ₀, "Epsilon parameter must be positive."))
        ϵ ∉ [0.0, 1.0] && throw(DomainError(ϵ, "Prior parameter ϵ has acceptable values of 1.0 or 0.0."))
        η < 0 && throw(DomainError(η, "Prior parameter η must be positive."))
        N <= 0 && throw(DomainError(N, "Number of iterations must be greater than 0."))

        return new{T, V}(ϵ₀, ϵ, η, N)
    end
end

# Outer constructors
RVM_BesselK_training(ϵ₀::T, ϵ::T, η::T, N::V) where {T <: AbstractFloat, V <: Integer} = RVM_BesselK_training{T, V}(ϵ₀, ϵ, η, N)
RVM_BesselK_training(ϵ::T, η::T, N::V) where {T <: AbstractFloat, V <: Integer} = RVM_BesselK_training{T, V}(1e-8, ϵ, η, N)
RVM_BesselK_training(N::V) where V <: Integer = RVM_BesselK_training{Float64, V}(1e-8, 1.0, 0.0, N)


struct NN_training{T <: Integer} <: NN_algorithm
    N_epochs::T
    batch_size::T

    # Adam hyperparameters
    η ::Array{Tuple{Float32, T}}
    β₀::Float32
    β₁::Float32
    ϵ ::Float32

    is_prune::Bool

    function NN_training{T}(N_epochs::T, batch_size::T, η::Array{Tuple{Float32, T}}, β₀::Float32, β₁::Float32, ϵ::Float32, is_prune::Bool) where T <: Integer
        N_epochs <= 0 && throw(DomainError(N_epochs, "Number of training epochs must be positive."))
        batch_size <= 0 && throw(DomainError(batch_size, "Batch size must be positive."))
        any(diff([x[2] for x ∈ η]) .< 0f0) && throw(DomainError(η, "Number of epochs in schedule should increase monotonously."))
        η[end][2] != N_epochs && throw(DomainError(η, "The last change in learning rate should coincide with number of epochs $(N_epochs)."))

        return new{T}(N_epochs, batch_size, η, β₀, β₁, ϵ, is_prune)
    end
end

# Outer constructors
NN_training(N_epochs::T, batch_size::T, η::Array{Tuple{Float32, T}}, β₀::Float32, β₁::Float32, ϵ::Float32, is_prune::Bool) where T <: Integer = NN_training{T}(N_epochs, batch_size, η, β₀, β₁, ϵ, is_prune)
NN_training(N_epochs::T, batch_size::T, η::Array{Tuple{Float32, T}}, β₀::Float32, β₁::Float32, ϵ::Float32) where T <: Integer = NN_training{T}(N_epochs, batch_size, η, β₀, β₁, ϵ, false)
NN_training(N_epochs::T, batch_size::T) where T <: Integer = NN_training{T}(N_epochs, batch_size, [(1f-3, N_epochs)], 0.9f0, 0.999f0, 1f-8, false)