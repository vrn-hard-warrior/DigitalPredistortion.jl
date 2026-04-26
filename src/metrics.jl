# Metrics for pre-trained model performance testing.

"""
    Comment
"""
function compute_NMSE(output::Array{Complex{T}, 1}, target::Array{Complex{T}, 1}) where T <: Real
    error = output - target

    norm = real(target ⋅ target)

    return 10.0 * log10(abs(error ⋅ error) / norm)
end


function compute_PSD(signal::Array{Complex{T}, 1}, psd_config::WelchConfig, filepath::String = "") where T <: Real
    psd_object = welch_pgram(signal, psd_config)
    psd_object = Periodograms.Periodogram{T, Periodograms.AbstractFFTs.Frequencies{T}, Vector{T}}(psd_object.power * psd_config.fs, psd_object.freq)
    psd_object = Periodograms.FFTW.fftshift(psd_object)

    isempty(filepath) || write_matfile(filepath * ".mat"; psd = psd_object.power, f = psd_object.freq)

    return psd_object
end


function compute_ACEPR(output::Array{Complex{T}, 1}, target::Array{Complex{T}, 1}, psd_config::WelchConfig; fs::V, main_bw::V, offsets::Array{V, 1}, adj_bw::Array{V, 1}) where {T <: Real, V <: AbstractFloat}
    fs <= 0.0                          && throw(DomainError(fs, "Sample rate must be greater than 0 Hz."))
    main_bw <= 0.0                     && throw(DomainError(main_bw, "Signal bandwidth must be greater than 0 Hz."))
    any(abs.(offsets) .> fs * 0.5)     && throw(DomainError(offsets, "Adjacent channel offsets accept values between $(-fs * 0.5) and $(fs * 0.5)."))
    any(adj_bw .< 0.0)                 && throw(DomainError(adj_bw, "Adjacent measurement bandwidths must be greater than 0 Hz."))

    psd_error_object  = compute_PSD(target - output, psd_config)
    psd_target_object = compute_PSD(target, psd_config)

    f = psd_target_object.freq

    main_bw_half = main_bw * 0.5
    f_main_ch = @. ifelse(-main_bw_half <= f <= main_bw_half, 1.0, 0.0)
    power_target = sum(psd_target_object.power .* f_main_ch)

    n_offsets = length(offsets)
    ACEPR = zeros(V, n_offsets)
    for i ∈ 1: n_offsets
        f_IM_min = offsets[i] - adj_bw[i] * 0.5
        f_IM_max = offsets[i] + adj_bw[i] * 0.5
        f_IM_ch  = @. ifelse(f_IM_min <= f <= f_IM_max, 1.0, 0.0)

        power_error = sum(psd_error_object.power .* f_IM_ch)

        ACEPR[i] = 10 * log10(power_error / power_target)
    end

    return ACEPR
end


function compute_EVM(output::Array{Complex{T}, 1}, target::Array{Complex{T}, 1}, psd_config::WelchConfig; main_bw::V) where {T <: Real, V <: AbstractFloat}
    main_bw <= 0.0 && throw(DomainError(main_bw, "Signal bandwidth must be greater than 0 Hz."))

    psd_output_object = compute_PSD(output, psd_config)
    psd_target_object = compute_PSD(target, psd_config)
    f = psd_target_object.freq

    main_bw_half = main_bw * 0.5
    f_main_ch = @. ifelse(-main_bw_half <= f <= main_bw_half, true, false)

    error = sum(abs.(psd_output_object.power[f_main_ch] - psd_target_object.power[f_main_ch]))
    norm  = sum(abs.(psd_target_object.power[f_main_ch]))

    return error / norm * 100.0
end


function compute_ACPR(signal::Array{Complex{T}, 1}; fs::V, main_bw::V, offsets::Array{V, 1}, adj_bw::Array{V, 1}, nfft::T = T(4096), overlap::T = T(60)) where {T <: Real, V <: AbstractFloat}
    fs <= 0.0                          && throw(DomainError(fs, "Sample rate must be greater than 0 Hz."))
    main_bw <= 0.0                     && throw(DomainError(main_bw, "Signal bandwidth must be greater than 0 Hz."))
    any(abs.(offsets) .> fs * 0.5)     && throw(DomainError(offsets, "Adjacent channel offsets accept values between $(-fs * 0.5) and $(fs * 0.5)."))
    any(adj_bw .< 0.0)                 && throw(DomainError(adj_bw, "Adjacent measurement bandwidths must be greater than 0 Hz."))
    nfft <= T(0)                       && throw(DomainError(nfft, "FFT size must be greater than 0."))
    T(0) <= overlap < T(100)           || throw(DomainError(overlap, "Overlap percentage accepts values from 0% to 100%."))

    mat"""
        hACPR = comm.ACPR('SampleRate', $fs, ...
                  'PowerUnits', 'dBW', ...
                  'MainChannelFrequency', 0, ...
                  'MainMeasurementBandwidth', $main_bw, ...
                  'AdjacentChannelOffset', $(transpose(offsets)), ...
                  'AdjacentMeasurementBandwidth', $(transpose(adj_bw)), ...
                  'MainChannelPowerOutputPort', true, ...
                  'AdjacentChannelPowerOutputPort', true, ...
                  'SpectralEstimation', 'Specify window parameters', ...
                  'SegmentLength', $nfft, ...
                  'OverlapPercentage', $overlap, ...
                  'Window', 'Blackman-Harris', ...
                  'FFTLength', 'Custom', ...
                  'CustomFFTLength', $nfft);

        [$ACPR, mainChannelPower, adjChannelPower] = hACPR($signal);
    """

    return ACPR[1, :]
end


function extract_regressor(model::model_GMP, idx::T) where T <: Integer
    envelope_length = prod(size(model.envelope_idx))
    lagging_length  = prod(size(model.lagging_idx))

    gmp_idx = hcat(reshape(model.envelope_idx, (1, :)),
                   reshape(model.lagging_idx, (1, :)),
                   reshape(model.leading_idx, (1, :)))

    if idx <= envelope_length
        M_idx, P_idx = gmp_idx[idx]
        reg_prm = Dict{Symbol, T}(:M₀ => M_idx, :P₀ => P_idx + 1)
    elseif idx <= (envelope_length + lagging_length)
        M_idx, P_idx, K_idx = gmp_idx[idx]
        reg_prm = Dict{Symbol, T}(:M₁ => M_idx, :P₁ => P_idx + 1, :K₁ => abs(K_idx))
    else
        M_idx, P_idx, K_idx = gmp_idx[idx]
        reg_prm = Dict{Symbol, T}(:M₂ => M_idx, :P₂ => P_idx + 1, :K₂ => K_idx)
    end

    return reg_prm
end