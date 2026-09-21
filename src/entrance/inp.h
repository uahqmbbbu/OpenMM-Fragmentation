#ifndef ENTRANCE_INP_H_
#define ENTRANCE_INP_H_

// exp.inp 风格的选项文件解析:
//   首行整体作为注解行跳过, 以 '#' 开头的行视为注释;
//   逗号和换行分隔不同选项, 分号分隔同一选项内的多个取值, 空格全部忽略.
// 所有键统一存为小写, 取值保持原样.

#include <algorithm>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "util_str.h"

struct InpOptions {
    std::map<std::string, std::vector<std::string>> items;

    [[nodiscard]] auto Has(const std::string &key) const -> bool {
        return items.count(ToLower(key)) > 0;
    }

    [[nodiscard]] auto Get(const std::string &key) const
        -> std::vector<std::string> {
        auto it = items.find(ToLower(key));
        if (it == items.end()) {
            throw std::runtime_error("ERROR: missing key in inp file: " + key);
        }
        return it->second;
    }

    [[nodiscard]] auto GetOne(const std::string &key,
                              const std::string &fallback = "") const
        -> std::string {
        auto it = items.find(ToLower(key));
        if (it == items.end() || it->second.empty()) { return fallback; }
        return it->second.front();
    }

    [[nodiscard]] auto GetInt(const std::string &key, int fallback) const
        -> int {
        return std::stoi(GetOne(key, std::to_string(fallback)));
    }

    [[nodiscard]] auto GetDouble(const std::string &key, double fallback) const
        -> double {
        return std::stod(GetOne(key, std::to_string(fallback)));
    }
};

inline auto ParseInpFile(const std::string &path) -> InpOptions {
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
                                     entry);
        }
        const std::string key = ToLower(entry.substr(0, eq));
        options.items[key] = Split(entry.substr(eq + 1), ';');
    }
    return options;
}

// 解析 inp 文件中的 regions 定义. 约定: inp 中 region<i> = begin;end 为
// 用户视角 1-based 残基序号 (闭区间, 不得超过 num_residues), 返回值转换为
// 内部 0-based [begin-1, end-1].
inline auto ParseRegions(const InpOptions &ini, int num_residues)
    -> std::vector<std::pair<int, int>> {
    // 严格解析十进制整数: 必须整体消费, 非法输入转为带上下文的错误信息.
    auto parse_index = [](const std::string &token,
                          const std::string &key) -> int {
        try {
            std::size_t pos = 0;
            const int value = std::stoi(token, &pos);
            if (pos == token.size()) { return value; }
        } catch (const std::exception &) {
            // 落到下方统一报错
        }
        throw std::runtime_error(
            "ERROR: region index is not an integer: " + key + " = " + token);
    };

    std::vector<std::pair<int, int>> regions;
    const auto nregions = ini.GetInt("regions", 0);
    if (nregions <= 0) {
        throw std::runtime_error("ERROR: no regions specified in inp file.");
    }

    for (int i = 1; i <= nregions; ++i) {
        const std::string key = "region" + std::to_string(i);
        if (!ini.Has(key)) {
            throw std::runtime_error("ERROR: missing region definition: " +
                                     key);
        }
        const auto tokens = ini.Get(key);
        if (tokens.size() != 2) {
            throw std::runtime_error(
                "ERROR: region definition must have two integers: " + key);
        }
        const int begin = parse_index(tokens[0], key);
        const int end = parse_index(tokens[1], key);
        if (begin < 1) {
            throw std::runtime_error("ERROR: region indices are 1-based: " +
                                     key);
        }
        if (begin > end) {
            throw std::runtime_error("ERROR: region begin must be <= end: " +
                                     key);
        }
        if (end > num_residues) {
            throw std::runtime_error(
                "ERROR: region end exceeds residue count (" +
                std::to_string(num_residues) + "): " + key);
        }
        // 1-based (外部) -> 0-based (内部)
        regions.emplace_back(begin - 1, end - 1);
    }

    return regions;
}

#endif // ENTRANCE_INP_H_
