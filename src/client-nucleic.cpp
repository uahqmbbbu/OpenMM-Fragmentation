#include <algorithm>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "CLI11.hpp"
#include "fragment/serialize.h"
#include "inp.h"
#include "ipc/shm_channel.h"

auto main(int argc, char *argv[]) -> int {
    std::string input_file;
    CLI::App app{"MLP client: receive fragments and coordinates over shm"};
    app.add_option("-i,--input", input_file,
                   "inp file, the same one passed to main-nucleic")
        ->required();
    app.parse(argc, argv);

    const InpOptions inp = ParseInpFile(input_file);
    const std::string channel_name = inp.GetOne("shm", "mlp0");
    auto ch = MLPipc::client::Attach(channel_name);

    std::vector<char> frags_blob(ch->header->frags_size.load());
    std::memcpy(frags_blob.data(), ch->frags, frags_blob.size());
    const auto frags = frag_ser::Deserialize(frags_blob);
    ch->MarkReady();

    std::cout << "MLP client attached: /dev/shm" << ch->name << " ("
              << ch->header->num_atoms << " atoms, " << frags.size()
              << " fragments)" << std::endl;

    bool first_request = true;
    while (MLPipc::client::WaitRequest(*ch)) {
        auto &channel = *ch;
        const std::size_t n3 = 3 * static_cast<std::size_t>(
                                       channel.header->num_atoms);
        if (first_request) {
            std::cout << "Received " << n3 << " coordinate values";
            if (n3 >= 3) {
                std::cout << ", first atom (" << channel.data[0] << ", "
                          << channel.data[1] << ", " << channel.data[2] << ")";
            }
            std::cout << std::endl;
            first_request = false;
        }

        channel.header->energy = 0.0;
        if ((channel.header->flags & MLPipc::kFlagForces) != 0) {
            std::fill(channel.data, channel.data + n3, 0.0);
        }
        MLPipc::client::Respond(channel);
    }

    std::cout << "MLP client: server shutdown, exit." << std::endl;
    return 0;
}
