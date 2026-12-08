#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Evaluator {
    virtual ~Evaluator() = default;
    virtual double compute(int n, const double* x, const int* numbers, const double* cell, const bool* pbc,
                           double* forces, double* virial, double* energies) = 0;
    // Node-feature export and adjoint injection (heads reading the backbone, e.g. LSC charges; CUDA only).
    // compute_features: forward pass, writes the mace node_feats [n][feature_dim] (fp64; device or host pointer).
    // compute_with_adjoint: finishes that evaluation with dE/dnode_feats = adj [n][feature_dim] added to the
    // backbone's reverse pass: forces/virial = -d(E + <node_feats, adj>)/d(x, strain) at fixed adj; energy = E.
    virtual bool has_node_features() const { return false; }
    virtual int node_feature_dim() const { return 0; }
    virtual int pending_feature_atoms() const { return 0; }  // atoms of a compute_features call awaiting its adjoint
    virtual void compute_features(int, const double*, const int*, const double*, const bool*, double*, bool) {
        throw std::runtime_error("MACEFoundation: node-feature export needs the CUDA device and a model file "
                                 "extracted with node-feature data");
    }
    virtual double compute_with_adjoint(const double*, bool, double*, double*, double*) {
        throw std::runtime_error("MACEFoundation: node-feature export needs the CUDA device and a model file "
                                 "extracted with node-feature data");
    }
    virtual void cancel_features() {}
};

std::unique_ptr<Evaluator> mace_foundation_cpu(const std::string& file, const std::string& dtype, double skin);
std::unique_ptr<Evaluator> mace_foundation_cuda(const std::string& file, const std::string& dtype, double skin);

namespace mace_foundation {

struct NeighborList { std::vector<int> start, j, S; };
void neighbor_list(int n, const double* x, const double* cell, const bool* pbc, double cutoff, NeighborList& nl);

}  // namespace mace_foundation
