module DigitalPredistortion

using HDF5 # working with datasets
using MATLAB
using DSP

using Flux
using Functors
using CUDA
using JLD2

using LinearAlgebra
using Random
using Printf

import JSON

import Flux: initialstates, scan

CUDA.allowscalar(false)

include("models.jl")
include("algorithms.jl")
include("datasets.jl")
include("gl_training.jl")
include("nn_pruning.jl")
include("sparse_layers.jl")
include("nn_training.jl")
include("dpd_architectures.jl")
include("metrics.jl")

export
# Models
    model_GMP, model_DVR, model_DDR, model_Wiener_atan, model_WH_atan, model_WH_poly, model_BiLSTM, save_model, load_model,

# Algorithms
    LS_training, LS_GN_training, LMS_training, OMP_training, DOMP_training, DOMP_fast_training, RVM_training, RVM_BesselK_training, NN_training,
    estimate_PA!, compute_model_output,

# Dataset
    dataset_DPD, split_dataset, loading_dataset, create_flux_dataset,

# Pruning
    LVL_pruning, THRS_pruning, THRS_struct_pruning, lvl_pruning, thrs_pruning, thrs_struct_pruning, prune,

# Sparse layers
    LSTMCellVD, LSTMCellVD_gated, LSTMCell_L₀, LSTMCell_L₀_gated, DenseVD, Dense_L₀, Dense_L₀_gated, compute_ARD, compute_ARD!, save_ARD, compute_trainables, save_ARD, compute_model_complexity,

# Arсhitectures
    Gain_based_ILC, Linear_ILC, estimate_PA_input, estimate_DPD!, compute_TX_output, DLA!, ILA!, ILC!,

# Metrics
    compute_NMSE, compute_PSD, compute_ACEPR, compute_EVM, compute_ACPR, extract_regressor
end