#ifndef ENTRANCE_PRMTOP_H_
#define ENTRANCE_PRMTOP_H_

// Amber prmtop (parm7) 文件格式工具: %FLAG 段读取 + 按 %FORMAT 定宽切分.
// 支持单一说明符的 a/I/E/F/D 格式, 复合格式 (如 (8(F9.5))) 的段原样保留,
// 消费时报错.

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "util_str.h" // TrimField

namespace prmtop {

// %FLAG 段: 保留原始数据行, 按 %FORMAT 惰性解析.
struct Section {
    char kind{'\0'}; // 'A' / 'I' / 'E' / 'F' / 'D', '\0' 表示复合格式
    int width{0};
    std::vector<std::string> lines; // 原始数据行 (已去 \r)
};

// 解析 %FORMAT 描述, 如 (20a4) / (10I8) / (5E16.8).
// 单一说明符时填 kind/width, 否则 kind 保持 '\0'.
inline Section ParseFortranFormat(const std::string &format) {
    Section section;
    auto open = format.find('(');
    auto close = format.find(')');
    if (open == std::string::npos || close == std::string::npos ||
        close <= open + 1) {
        return section;
    }
    const std::string body = format.substr(open + 1, close - open - 1);
    std::size_t pos = 0;
    while (pos < body.size() &&
           std::isspace(static_cast<unsigned char>(body[pos]))) {
        ++pos;
    }
    while (pos < body.size() &&
           std::isdigit(static_cast<unsigned char>(body[pos]))) {
        ++pos; // 重复数, 按行切分时不需要
    }
    if (pos >= body.size()) { return section; }
    const char kind =
        static_cast<char>(std::toupper(static_cast<unsigned char>(body[pos])));
    if (kind != 'A' && kind != 'I' && kind != 'E' && kind != 'F' &&
        kind != 'D') {
        return section; // 复合格式如 (8(F9.5))
    }
    ++pos;
    int width = 0;
    while (pos < body.size() &&
           std::isdigit(static_cast<unsigned char>(body[pos]))) {
        width = width * 10 + (body[pos] - '0');
        ++pos;
    }
    if (width <= 0 || pos != body.size()) {
        return section; // 尾部有多余描述符, 视为复合格式
    }
    section.kind = kind;
    section.width = width;
    return section;
}

inline std::map<std::string, Section> Read(const std::string &parm7_file) {
    std::ifstream in(parm7_file);
    if (!in) {
        throw std::runtime_error("ERROR: parm7 file not opened: " +
                                 parm7_file);
    }

    std::map<std::string, Section> sections;
    bool has_pending = false;
    std::string pending;
    std::string line;
    while (has_pending || std::getline(in, line)) {
        if (has_pending) {
            line = pending;
            has_pending = false;
        }
        if (line.rfind("%FLAG", 0) != 0) { continue; }
        const std::string flag = TrimField(line.substr(5));

        // %COMMENT / 空行可出现在 %FLAG 与 %FORMAT 之间
        std::string format_line;
        while (true) {
            if (!std::getline(in, format_line)) {
                throw std::runtime_error("ERROR: prmtop section " + flag +
                                         " missing %FORMAT");
            }
            if (format_line.rfind("%COMMENT", 0) == 0 ||
                format_line.empty()) {
                continue;
            }
            break;
        }
        if (format_line.rfind("%FORMAT", 0) != 0) {
            throw std::runtime_error("ERROR: prmtop section " + flag +
                                     " missing %FORMAT");
        }
        Section section = ParseFortranFormat(format_line.substr(7));

        // 数据行到下一个 %FLAG / %EOF 为止, 保留原始行, 解析时按行定宽切分,
        // 字段不跨行 (Fortran 顺序格式每条记录重启格式描述).
        while (std::getline(in, line)) {
            if (line.rfind("%FLAG", 0) == 0 || line.rfind("%EOF", 0) == 0) {
                pending = line;
                has_pending = true;
                break;
            }
            if (!line.empty() && line.back() == '\r') { line.pop_back(); }
            section.lines.push_back(line);
        }
        sections.emplace(flag, std::move(section));
    }
    return sections;
}

inline const Section &Require(const std::map<std::string, Section> &sections,
                              const char *flag) {
    auto it = sections.find(flag);
    if (it == sections.end()) {
        throw std::runtime_error(std::string("ERROR: prmtop missing "
                                             "section: ") +
                                 flag);
    }
    return it->second;
}

// 按行定宽切分出全部字段.
inline std::vector<std::string> SectionFields(const Section &section,
                                              const std::string &flag) {
    if (section.kind == '\0') {
        throw std::runtime_error("ERROR: prmtop section " + flag +
                                 " has unsupported %FORMAT");
    }
    std::vector<std::string> fields;
    for (const auto &line : section.lines) {
        for (std::size_t pos = 0;
             pos + static_cast<std::size_t>(section.width) <= line.size();
             pos += static_cast<std::size_t>(section.width)) {
            fields.push_back(
                TrimField(line.substr(pos, static_cast<std::size_t>(
                                              section.width))));
        }
    }
    return fields;
}

inline std::vector<std::string> SectionStrings(const Section &section,
                                               const std::string &flag) {
    if (section.kind != 'A') {
        throw std::runtime_error("ERROR: prmtop section " + flag +
                                 " is not a string section");
    }
    return SectionFields(section, flag);
}

inline std::vector<long> SectionIntegers(const Section &section,
                                         const std::string &flag) {
    if (section.kind == 'A') {
        throw std::runtime_error("ERROR: prmtop section " + flag +
                                 " is not a number section");
    }
    std::vector<long> out;
    for (const auto &num : SectionFields(section, flag)) {
        if (num.empty()) {
            out.push_back(0);
        } else if (section.kind == 'I') {
            out.push_back(std::stol(num));
        } else {
            std::string value = num;
            std::replace(value.begin(), value.end(), 'D', 'E');
            std::replace(value.begin(), value.end(), 'd', 'e');
            out.push_back(static_cast<long>(std::stod(value)));
        }
    }
    return out;
}

} // namespace prmtop

#endif // ENTRANCE_PRMTOP_H_
