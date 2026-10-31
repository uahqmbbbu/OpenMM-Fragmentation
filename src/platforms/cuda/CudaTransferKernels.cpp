#include "CudaTransferKernels.h"

#include "CudaModifyCommon.h"

namespace {

constexpr int thread_block_size = 128;

} // namespace

auto Modify::CudaTransferKernels::initialize(OpenMM::CudaContext &context)
    -> void {
    context.setAsCurrent();
    module = context.createModule(GetCudaModifyCommonSource(),
                                  GetCudaPrecisionDefines(context));
    gather_kernel = context.getKernel(module, "modifyGatherPositions");
    scatter_kernel = context.getKernel(module, "modifyScatterForces");
}

auto Modify::CudaTransferKernels::gather(OpenMM::CudaContext &context,
                                         OpenMM::CudaArray &atom_map,
                                         OpenMM::CudaArray &positions,
                                         int num_atoms) -> void {
    if (num_atoms == 0) { return; }
    void *args[] = {&context.getPosq().getDevicePointer(),
                    &context.getPosqCorrection().getDevicePointer(),
                    &atom_map.getDevicePointer(), &positions.getDevicePointer(),
                    &num_atoms};
    context.executeKernel(gather_kernel, args, num_atoms, thread_block_size);
}

auto Modify::CudaTransferKernels::scatter(OpenMM::CudaContext &context,
                                          OpenMM::CudaArray &atom_map,
                                          OpenMM::CudaArray &forces,
                                          int num_atoms, double scale) -> void {
    if (num_atoms == 0) { return; }
    int padded_num_atoms = context.getPaddedNumAtoms();
    void *args[] = {&forces.getDevicePointer(),
                    &atom_map.getDevicePointer(),
                    &context.getForce().getDevicePointer(),
                    &num_atoms,
                    &padded_num_atoms,
                    &scale};
    context.executeKernel(scatter_kernel, args, num_atoms, thread_block_size);
}
