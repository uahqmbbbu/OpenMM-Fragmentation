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
                                         CudaAtomMapping &atom_map,
                                         OpenMM::CudaArray &positions,
                                         int num_atoms) -> void {
    if (num_atoms == 0) { return; }
    auto &cell_offsets = atom_map.updateCellOffsets();
    auto box = GetCudaBoxVectors(context);
    void *args[] = {&context.getPosq().getDevicePointer(),
                    &context.getPosqCorrection().getDevicePointer(),
                    &atom_map.getDeviceArray().getDevicePointer(),
                    &cell_offsets.getDevicePointer(),
                    &positions.getDevicePointer(),
                    &num_atoms,
                    &box.a,
                    &box.b,
                    &box.c};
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
