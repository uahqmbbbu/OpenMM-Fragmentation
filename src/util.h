#ifndef UTIL_H_
#define UTIL_H_

// 通用小工具: 字符串处理、路径字符串操作与交错坐标读取.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

// 从交错的 xyz 数组里读一个原子的坐标.
inline auto Ptr2Vec3(const double *pos, int atom_idx) -> std::array<double, 3> {
    const auto base = 3 * static_cast<std::size_t>(atom_idx);
    return {pos[base], pos[base + 1], pos[base + 2]};
}

inline auto ToLower(std::string s) -> std::string {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return s;
}

inline auto IsInlineSpace(char c) -> bool {
    return c != '\n' && std::isspace(static_cast<unsigned char>(c));
}

inline auto IsBlankOrComment(const std::string &line) -> bool {
    auto first =
        std::find_if_not(line.begin(), line.end(),
                         [](unsigned char c) { return std::isspace(c); });
    return first == line.end() || *first == '#';
}

// 按分隔符切开字符串, 丢弃空片段.
inline auto Split(const std::string &s, char delim)
    -> std::vector<std::string> {
    std::vector<std::string> parts;
    std::string part;
    std::istringstream stream(s);
    while (std::getline(stream, part, delim)) {
        if (!part.empty()) { parts.push_back(part); }
    }
    return parts;
}

// 裁剪首尾空白.
inline auto TrimField(const std::string &s) -> std::string {
    auto begin = s.find_first_not_of(" \t\r\n");
    auto end = s.find_last_not_of(" \t\r\n");
    return begin == std::string::npos ? "" : s.substr(begin, end - begin + 1);
}

namespace path_util {

inline auto DirName(const std::string &path) -> std::string {
    const std::string::size_type pos = path.find_last_of('/');
    if (pos == std::string::npos) { return "."; }
    if (pos == 0) { return "/"; }
    return path.substr(0, pos);
}

inline auto BaseName(const std::string &path) -> std::string {
    const std::string::size_type pos = path.find_last_of('/');
    if (pos == std::string::npos) { return path; }
    return path.substr(pos + 1);
}

inline auto Extension(const std::string &path) -> std::string {
    const std::string::size_type slash = path.find_last_of('/');
    const std::string::size_type dot = path.find_last_of('.');
    if (dot == std::string::npos ||
        (slash != std::string::npos && dot < slash)) {
        return "";
    }
    return path.substr(dot);
}

} // namespace path_util

#endif // UTIL_H_
