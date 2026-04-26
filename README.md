# DigitalPredistortion.jl
## Overview

All code in package was written as a part of my PhD work. There are:
- DLA, ILA and ILC architectures for digital predistortion of power amplifier;
- GMP, DVR, DDR models of power amplifier;
- OMP, DOMP and RC-DOMP algorithms for sparse power amplifier modeling;
- Sparse Bayesian Learning for generalized linear model of predistorter;
- LS, LMS, PCR estimators;
- Bidirectional LSTM neural network model of digital predistorter;
- $l_0$-regularization training of BiLSTM neural network;
- Sparse variational dropout training.
## Articles

**My**:
- [Averina L., Guterman N. Jeffreys Prior Based Sparse Bayesian Learning for Digital Predistortion of Power Amplifiers](https://www.researchgate.net/publication/401862156_Jeffreys_Prior_Based_Sparse_Bayesian_Learning_for_Digital_Predistortion_of_Power_Amplifiers?_sg%5B0%5D=0tckMQhUenLTJpoKdQ2ICgnXktFIrJLSQ0ADjc8ew4S30KrjkzoinugjA-IJlPINAlkB-Ibk_5z9aYcrQOMk7GNa7s2704y2V_8r0ov4.7relrfbBrK__773R2gR-jjZEQ6GyAYR_wGOj3ZPrDDwD_u7-8Wk8VX2RPOsNX9hGn8iHxa7ZgT_41z5JeEmR_g&_tp=eyJjb250ZXh0Ijp7ImZpcnN0UGFnZSI6Il9kaXJlY3QiLCJwYWdlIjoicHJvZmlsZSIsInByZXZpb3VzUGFnZSI6InByb2ZpbGUiLCJwb3NpdGlvbiI6InBhZ2VDb250ZW50In19)
- [Averina L., Guterman N., Khaidarov A. Sparse-learning methods for bidirectional LSTM model of digital predistorter](https://www.researchgate.net/publication/398457257_Sparse-learning_methods_for_bidirectional_LSTM_model_of_digital_predistorter?_sg%5B0%5D=0tckMQhUenLTJpoKdQ2ICgnXktFIrJLSQ0ADjc8ew4S30KrjkzoinugjA-IJlPINAlkB-Ibk_5z9aYcrQOMk7GNa7s2704y2V_8r0ov4.7relrfbBrK__773R2gR-jjZEQ6GyAYR_wGOj3ZPrDDwD_u7-8Wk8VX2RPOsNX9hGn8iHxa7ZgT_41z5JeEmR_g&_tp=eyJjb250ZXh0Ijp7ImZpcnN0UGFnZSI6Il9kaXJlY3QiLCJwYWdlIjoicHJvZmlsZSIsInByZXZpb3VzUGFnZSI6InByb2ZpbGUiLCJwb3NpdGlvbiI6InBhZ2VDb250ZW50In19)

**Auxiliary**:
- [Chani-Cahuana J., Landin P. N., Fager C., Eriksson T. Iterative Learning Control for RF Power Amplifier Linearization](https://ieeexplore.ieee.org/document/7522645?reload=true)
- [Pedersen N. L., Manchon C. N., Badiu M.-A., Shutin D., Fleury B. H. Sparse estimation using Bayesian hierarchical prior modeling for real and complex linear models](https://elib.dlr.de/95622/2/Final_Version.pdf)
- [Louizos C., Welling M., Kingma D. P. Learning Sparse Neural Networks through $l_0$ Regularization](https://arxiv.org/abs/1712.01312)
- [Molchanov D., Ashukha A., Vetrov D. Variational Dropout Sparsifies Deep Neural Networks](https://arxiv.org/abs/1701.05369)
## Installation

Julia version: 1.10.0 (2023-12-25). This package is not in a registry and it can be simply added by specifying a URL to the Git repository:
```
(@v1.10) pkg> add https://github.com/vrn-hard-warrior/DigitalPredistortion.jl
```

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://vrn_hard_warrior.github.io/DigitalPredistortion.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://vrn_hard_warrior.github.io/DigitalPredistortion.jl/dev/)
[![Build Status](https://github.com/vrn_hard_warrior/DigitalPredistortion.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/vrn_hard_warrior/DigitalPredistortion.jl/actions/workflows/CI.yml?query=branch%3Amaster)
[![Coverage](https://codecov.io/gh/vrn_hard_warrior/DigitalPredistortion.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/vrn_hard_warrior/DigitalPredistortion.jl)
