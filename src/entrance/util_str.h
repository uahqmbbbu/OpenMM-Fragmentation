#ifndef ENTRANCE_UTIL_STR_H_
#define ENTRANCE_UTIL_STR_H_

// 通用字符串小工具.

#include <algorithm>
#include <cctype>
#include <sstream>
#include <string>
#include <vector>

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

#endif // ENTRANCE_UTIL_STR_H_
