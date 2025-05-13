# mfg_operators

This is a working version of operator learning for mean-field games (MFGs). Specifically, we aim to learn the flow map that characterizes an MFG system, based on related ideas for approximately solving HJB equations from "The Parametric Complexity of Operator Learning" by Lanthaler and Stuart (2023). The MFG system consists of a forward-backward ODE system, and the flow map takes initial data (e.g., the initial distribution of the MFG and any other parameters of interest) to the value function, evaluated at a particular time. For simplicity, we only consider finite-state MFGs for the time being.

In order to encourage consistency between theory and experimentation, we use shallow ReLU networks for the approximation of the flow map. This setup appears to be sufficient for approximating the MFG flow map to a surprising degree of accuracy, especially if the flow map possesses a high degree of regularity.
