#ifndef ENTRANCE_UTIL_PATH_H_
#define ENTRANCE_UTIL_PATH_H_

// 路径字符串小工具.

#include <string>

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

#endif // ENTRANCE_UTIL_PATH_H_
