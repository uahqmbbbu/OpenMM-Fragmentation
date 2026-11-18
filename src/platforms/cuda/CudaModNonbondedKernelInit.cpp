#include "CudaModNonbondedKernel.h"

#include <algorithm>

auto Modify::CudaModNonbondedKernel::uploadPairs(const amber::Setup &setup)
    -> void {
    num_pairs = static_cast<int>(setup.pairs.size());
    const auto allocation_size =
        static_cast<std::size_t>(std::max(num_pairs, 1));
    std::vector<int> pair_indices(2 * allocation_size, 0);
    std::vector<double> qq_values(allocation_size, 0.0);
    std::vector<double> lj1_values(allocation_size, 0.0);
    std::vector<double> lj2_values(allocation_size, 0.0);
    std::vector<double> lj3_values(allocation_size, 0.0);
    std::vector<double> lj4_values(allocation_size, 0.0);
    for (std::size_t k = 0; k < setup.pairs.size(); ++k) {
        const auto &pair = setup.pairs[k];
        pair_indices[2 * k] = pair.i;
        pair_indices[2 * k + 1] = pair.j;
        qq_values[k] = pair.qq;
        lj1_values[k] = pair.lj1;
        lj2_values[k] = pair.lj2;
        lj3_values[k] = pair.lj3;
        lj4_values[k] = pair.lj4;
    }

    pairs.initialize<int>(*cu, 2 * allocation_size, "modNonbondedPairs");
    const int real_size =
        cu->getUseDoublePrecision() ? sizeof(double) : sizeof(float);
    qq.initialize(*cu, allocation_size, real_size, "modNonbondedQq");
    lj1.initialize(*cu, allocation_size, real_size, "modNonbondedLj1");
    lj2.initialize(*cu, allocation_size, real_size, "modNonbondedLj2");
    lj3.initialize(*cu, allocation_size, real_size, "modNonbondedLj3");
    lj4.initialize(*cu, allocation_size, real_size, "modNonbondedLj4");

    pairs.upload(pair_indices);
    qq.upload(qq_values, true);
    lj1.upload(lj1_values, true);
    lj2.upload(lj2_values, true);
    lj3.upload(lj3_values, true);
    lj4.upload(lj4_values, true);
}
