#ifndef ENTRANCE_INP_H_
#define ENTRANCE_INP_H_

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// exp.inp 风格的选项文件解析:
//   首行整体作为注解行跳过, 以 '#' 开头的行视为注释;
//   逗号和换行分隔不同选项, 分号分隔同一选项内的多个取值, 空格全部忽略.
// 所有键统一存为小写, 取值保持原样.

inline std::string ToLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return s;
}

inline bool IsInlineSpace(char c) {
    return c != '\n' && std::isspace(static_cast<unsigned char>(c));
}

inline bool IsBlankOrComment(const std::string &line) {
    auto first =
        std::find_if_not(line.begin(), line.end(),
                         [](unsigned char c) { return std::isspace(c); });
    return first == line.end() || *first == '#';
}

// 按分隔符切开字符串, 丢弃空片段.
inline std::vector<std::string> Split(const std::string &s, char delim) {
    std::vector<std::string> parts;
    std::string part;
    std::istringstream stream(s);
    while (std::getline(stream, part, delim)) {
        if (!part.empty()) { parts.push_back(part); }
    }
    return parts;
}

struct InpOptions {
    std::map<std::string, std::vector<std::string>> items;

    bool Has(const std::string &key) const {
        return items.count(ToLower(key)) > 0;
    }

    std::vector<std::string> Get(const std::string &key) const {
        auto it = items.find(ToLower(key));
        if (it == items.end()) {
            throw std::runtime_error("ERROR: missing key in inp file: " + key);
        }
        return it->second;
    }

    std::string GetOne(const std::string &key,
                       const std::string &fallback = "") const {
        auto it = items.find(ToLower(key));
        if (it == items.end() || it->second.empty()) { return fallback; }
        return it->second.front();
    }

    int GetInt(const std::string &key, int fallback) const {
        return std::stoi(GetOne(key, std::to_string(fallback)));
    }

    double GetDouble(const std::string &key, double fallback) const {
        return std::stod(GetOne(key, std::to_string(fallback)));
    }
};

inline InpOptions ParseInpFile(const std::string &path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("ERROR: inp file not opened: " + path);
    }

    // 读入文件正文: 跳过首行注解, 跳过空行和注释行.
    std::string body;
    std::string line;
    bool first_line = true;
    while (std::getline(in, line)) {
        if (first_line) {
            first_line = false;
            continue;
        }
        if (IsBlankOrComment(line)) { continue; }
        body += line;
        body += '\n';
    }

    // 逗号与换行等价, 均为选项分隔符
    std::replace(body.begin(), body.end(), ',', '\n');
    // 空格和制表符忽略.
    body.erase(std::remove_if(body.begin(), body.end(), IsInlineSpace),
               body.end());

    InpOptions options;
    for (const std::string &entry : Split(body, '\n')) {
        auto eq = entry.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("ERROR: bad option line in inp file: " +
                                     line);
        }
        std::string key = ToLower(entry.substr(0, eq));
        options.items[key] = Split(entry.substr(eq + 1), ';');
    }
    return options;
}

#endif // ENTRANCE_INP_H_
