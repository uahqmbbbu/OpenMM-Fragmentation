#pragma once

// client 各入口共用的流程：按 inp 挂到 main 的共享内存通道，读入片段与原子
// 序数，构造推理器并 Prepare，之后逐个应答 main 的能量/力请求，直到 main 关闭
// 通道。入口只解析命令行并决定如何构造推理器（后端与模型）

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "fragment/serialize.h"
#include "infer/infer.h"
#include "infer/input_builder.h"
#include "inp.h"
#include "ipc/shm_channel.h"

namespace client_run {

namespace detail {

// 通道中依次存放序列化的片段与 num_atoms 个原子序数
inline auto ReadFragments(const MLPipc::Channel &ch,
                          std::vector<int> &atomic_numbers) {
    const std::size_t frags_size = ch.header->frags_size.load();
    std::vector<char> frags_blob(frags_size);
    std::memcpy(frags_blob.data(), ch.frags, frags_size);

    atomic_numbers.resize(ch.header->num_atoms);
    const auto *atomic_numbers_data =
        static_cast<const char *>(ch.frags) + frags_size;
    std::memcpy(atomic_numbers.data(), atomic_numbers_data,
                atomic_numbers.size() * sizeof(int));
    return frag_ser::Deserialize(frags_blob);
}

// 应答 main 的请求直到通道关闭；首次推理完成时输出一行
inline auto Serve(MLPipc::Channel &ch, ModelInputBuilder &builder,
                  Inferencer &inferencer) -> void {
    std::vector<double> positions(3 * builder.num_atoms);
    bool first_request = true;
    while (MLPipc::client::WaitRequest(ch)) {
        const bool want_energy = (ch.header->flags & MLPipc::kFlagEnergy) != 0;
        const bool want_forces = (ch.header->flags & MLPipc::kFlagForces) != 0;
        if (want_energy || want_forces) {
            std::copy_n(ch.data, positions.size(), positions.data());
            builder.Update(positions.data());
            const ModelOutput output = inferencer.Forward(builder.input);
            const double energy = CombineFragmentOutput(
                builder, output, positions.data(), want_forces, ch.data);
            if (want_energy) { ch.header->energy = energy; }
            if (first_request) {
                std::cout << "First inference completed";
                if (want_energy) {
                    std::cout << ", MLP energy " << energy << " kJ/mol";
                }
                std::cout << std::endl;
            }
        }
        first_request = false;
        MLPipc::client::Respond(ch);
    }
}

} // namespace detail

// make_inferencer() 在读入片段后调用，返回 std::unique_ptr<T>（T 派生自
// Inferencer）；describe(const T &) 在 Prepare 之后调用，输出模型信息。
// 挂上通道之后的错误都报告给 main，main 立即报错而不必等满超时；之前的错误
// （读 inp、等待通道）只能在本地输出
template <typename MakeInferencer, typename Describe>
auto Run(const std::string &input_file, MakeInferencer make_inferencer,
         Describe describe) -> int {
    std::unique_ptr<MLPipc::Channel> ch;
    try {
        const InpOptions inp = ParseInpFile(input_file);
        ch = MLPipc::client::Attach(inp.GetOne("shm", "mlp0"));
    } catch (const std::exception &error) {
        std::cerr << "MLP client error: " << error.what() << std::endl;
        return 1;
    }

    return MLPipc::client::RunReportingErrors(*ch, [&]() -> int {
        std::vector<int> atomic_numbers;
        const auto frags = detail::ReadFragments(*ch, atomic_numbers);
        ModelInputBuilder builder;
        builder.Build(frags, atomic_numbers);
        auto inferencer = make_inferencer();
        inferencer->Prepare(builder.input);
        ch->MarkReady();

        std::cout << "MLP client attached: /dev/shm" << ch->name << " ("
                  << ch->header->num_atoms << " atoms, " << frags.size()
                  << " fragments, " << builder.input.z.size()
                  << " model atoms)" << std::endl;
        describe(*inferencer);

        detail::Serve(*ch, builder, *inferencer);
        std::cout << "MLP client: server shutdown, exit." << std::endl;
        return 0;
    });
}

} // namespace client_run
