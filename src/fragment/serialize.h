#pragma once

#include <cstddef>
#include <cstring>
#include <utility>
#include <vector>

#include "fragment/types.h"

namespace frag_ser {

template <typename T>
auto FillBuffer(std::vector<char> &buffer, const T &value) -> void {
    const std::size_t offset = buffer.size();
    buffer.resize(offset + sizeof(T));
    std::memcpy(buffer.data() + offset, &value, sizeof(T));
}

template <typename T>
auto FillBuffer(std::vector<char> &buffer, const std::vector<T> &values)
    -> void {
    if (values.empty()) { return; }
    const std::size_t offset = buffer.size();
    const std::size_t bytes = values.size() * sizeof(T);
    buffer.resize(offset + bytes);
    std::memcpy(buffer.data() + offset, values.data(), bytes);
}

template <typename T> auto ExtractBuffer(const char *&ptr, T &value) -> void {
    std::memcpy(&value, ptr, sizeof(T));
    ptr += sizeof(T);
}

template <typename T>
auto ExtractBuffer(const char *&ptr, std::vector<T> &values, std::size_t count)
    -> void {
    values.resize(count);
    const std::size_t bytes = count * sizeof(T);
    if (bytes > 0) { std::memcpy(values.data(), ptr, bytes); }
    ptr += bytes;
}

inline auto Serialize(const std::vector<FragUnit> &frags) -> std::vector<char> {
    std::vector<char> buffer;
    FillBuffer(buffer, frags.size());
    for (const auto &frag : frags) {
        FillBuffer(buffer, frag.type);
        FillBuffer(buffer, frag.region);
        FillBuffer(buffer, frag.kind);
        FillBuffer(buffer, frag.atoms.size());
        FillBuffer(buffer, frag.atoms);
        FillBuffer(buffer, frag.addh.size());
        for (const auto &cap : frag.addh) {
            FillBuffer(buffer, cap.root);
            FillBuffer(buffer, cap.con.size());
            FillBuffer(buffer, cap.blength);
            FillBuffer(buffer, cap.con);
        }
    }
    return buffer;
}

inline auto Deserialize(const std::vector<char> &buffer)
    -> std::vector<FragUnit> {
    const char *ptr = buffer.data();
    std::size_t frag_count;
    ExtractBuffer(ptr, frag_count);

    std::vector<FragUnit> frags(frag_count);
    for (auto &frag : frags) {
        std::size_t atom_count;
        std::size_t cap_count;
        ExtractBuffer(ptr, frag.type);
        ExtractBuffer(ptr, frag.region);
        ExtractBuffer(ptr, frag.kind);
        ExtractBuffer(ptr, atom_count);
        ExtractBuffer(ptr, frag.atoms, atom_count);
        ExtractBuffer(ptr, cap_count);

        frag.addh.resize(cap_count);
        for (auto &cap : frag.addh) {
            std::size_t con_count;
            ExtractBuffer(ptr, cap.root);
            ExtractBuffer(ptr, con_count);
            ExtractBuffer(ptr, cap.blength);
            ExtractBuffer(ptr, cap.con, con_count);
        }
    }
    return frags;
}

} // namespace frag_ser
