#ifndef ENTRANCE_PRMTOP_H_
#define ENTRANCE_PRMTOP_H_

// Amber prmtop (parm7) 文件读取工具.
// 顺序扫描到目标 %FLAG 段, 解析 %FORMAT 的单一说明符得到字段类型与宽度,
// 之后所有段统一按定宽切分读取 (数字 I/E/F/D 与字符串 a 同一通路),
// 因此对满宽无空格分隔的字段 (如 a4 的 "HD21HD22") 与各种宽度都兼容.
// 复合格式 (如 (8(F9.5))) 暂不支持, 消费时报错.
// 约定: 各段按 prmtop 标准顺序出现, 调用方按序读取.

#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "util_str.h" // TrimField

namespace prmtop {

// %FLAG 段的 %FORMAT 解析结果 (单一说明符).
struct Section {
    char kind{'\0'}; // 'A' / 'I' / 'E' / 'F' / 'D'
    int width{0};
};

// 解析 %FORMAT 描述, 如 (20a4) / (10I8) / (5E16.8).
inline auto ParseFortranFormat(const std::string &format,
                               const std::string &flag) -> Section {
    Section section;
    auto unsupported = [&flag, &format]() -> std::runtime_error {
        return std::runtime_error("ERROR: prmtop section " + flag +
                                  " has unsupported %FORMAT: " + format);
    };
    const auto open = format.find('(');
    const auto close = format.find(')');
    if (open == std::string::npos || close == std::string::npos ||
        close <= open + 1) {
        throw unsupported();
    }
    const std::string body = format.substr(open + 1, close - open - 1);
    std::size_t pos = 0;
    while (pos < body.size() &&
           std::isspace(static_cast<unsigned char>(body[pos]))) {
        ++pos;
    }
    while (pos < body.size() &&
           std::isdigit(static_cast<unsigned char>(body[pos]))) {
        ++pos; // 重复数, 定宽切分时不需要
    }
    if (pos >= body.size()) { throw unsupported(); }
    const char kind =
        static_cast<char>(std::toupper(static_cast<unsigned char>(body[pos])));
    if (kind != 'A' && kind != 'I' && kind != 'E' && kind != 'F' &&
        kind != 'D') {
        throw unsupported(); // 复合格式如 (8(F9.5))
    }
    ++pos;
    int width = 0;
    while (pos < body.size() &&
           std::isdigit(static_cast<unsigned char>(body[pos]))) {
        width = width * 10 + (body[pos] - '0');
        ++pos;
    }
    if (width <= 0 || pos != body.size()) {
        throw unsupported(); // 尾部有多余描述符, 视为复合格式
    }
    section.kind = kind;
    section.width = width;
    return section;
}

// 顺序扫描到 %FLAG <flag> 段, 解析其 %FORMAT 并定位于数据起点.
// 未找到或格式不支持时抛出异常.
inline auto SeekSection(std::ifstream &in, const std::string &flag) -> Section {
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("%FLAG " + flag, 0) != 0) { continue; }
        // %COMMENT / 空行可出现在 %FLAG 与 %FORMAT 之间
        while (std::getline(in, line)) {
            if (line.rfind("%COMMENT", 0) == 0 || line.empty()) { continue; }
            if (line.rfind("%FORMAT", 0) != 0) {
                throw std::runtime_error("ERROR: prmtop section " + flag +
                                         " missing %FORMAT");
            }
            return ParseFortranFormat(line.substr(7), flag);
        }
        break;
    }
    throw std::runtime_error(std::string("ERROR: prmtop missing section: ") +
                             flag);
}

// 从数据起点按定宽切分读取 count 个字段.
// T 为 std::string 时按 a 格式返回, 为数字时按 I/E/F/D 解析, 个数不足报错.
template <typename T>
inline auto ReadValues(std::ifstream &in, const Section &section,
                       std::size_t count) -> std::vector<T> {
    if constexpr (std::is_same_v<T, std::string>) {
        if (section.kind != 'A') {
            throw std::runtime_error("ERROR: prmtop section is not a string "
                                     "section");
        }
    } else {
        if (section.kind == 'A') {
            throw std::runtime_error("ERROR: prmtop section is not a number "
                                     "section");
        }
    }

    std::vector<T> values;
    values.reserve(count);
    const auto width = static_cast<std::size_t>(section.width);
    std::string line;
    while (values.size() < count && std::getline(in, line)) {
        for (std::size_t pos = 0;
             pos + width <= line.size() && values.size() < count;
             pos += width) {
            const std::string field = TrimField(line.substr(pos, width));
            if constexpr (std::is_same_v<T, std::string>) {
                values.push_back(field);
            } else {
                if (field.empty()) {
                    values.push_back(T{});
                } else if (section.kind == 'I') {
                    values.push_back(static_cast<T>(std::stol(field)));
                } else {
                    std::string value = field;
                    std::replace(value.begin(), value.end(), 'D', 'E');
                    std::replace(value.begin(), value.end(), 'd', 'e');
                    values.push_back(static_cast<T>(std::stod(value)));
                }
            }
        }
    }
    if (values.size() != count) {
        throw std::runtime_error("ERROR: prmtop section has fewer values "
                                 "than expected");
    }
    return values;
}

} // namespace prmtop

#endif // ENTRANCE_PRMTOP_H_
