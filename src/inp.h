#pragma once

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct InpOptions {
    std::map<std::string, std::vector<std::string>> items;

    [[nodiscard]] auto Has(const std::string &key) const -> bool {
        return items.count(Lower(key)) > 0;
    }

    [[nodiscard]] auto Get(const std::string &key) const
        -> const std::vector<std::string> & {
        const auto it = items.find(Lower(key));
        if (it == items.end()) {
            throw std::runtime_error("ERROR: missing key in inp file: " + key);
        }
        return it->second;
    }

    [[nodiscard]] auto GetOne(const std::string &key,
                              const std::string &fallback = "") const
        -> std::string {
        const auto it = items.find(Lower(key));
        return it == items.end() || it->second.empty() ? fallback
                                                       : it->second.front();
    }

    [[nodiscard]] auto GetInt(const std::string &key, int fallback) const
        -> int {
        return std::stoi(GetOne(key, std::to_string(fallback)));
    }

    [[nodiscard]] auto GetDouble(const std::string &key, double fallback) const
        -> double {
        return std::stod(GetOne(key, std::to_string(fallback)));
    }

    [[nodiscard]] static auto Lower(std::string value) -> std::string {
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        return value;
    }
};

inline auto Split(const std::string &text, char delimiter)
    -> std::vector<std::string> {
    std::vector<std::string> result;
    std::size_t begin = 0;
    while (begin <= text.size()) {
        const auto end = text.find(delimiter, begin);
        result.push_back(text.substr(begin, end - begin));
        if (end == std::string::npos) { break; }
        begin = end + 1;
    }
    return result;
}

inline auto ParseInpFile(const std::string &path) -> InpOptions {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("ERROR: inp file not opened: " + path);
    }

    std::string body;
    std::string line;
    bool first_line = true;
    while (std::getline(input, line)) {
        if (first_line) {
            first_line = false;
            continue;
        }
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') { continue; }
        body += line;
        body += '\n';
    }

    std::replace(body.begin(), body.end(), ',', '\n');
    body.erase(std::remove_if(
                   body.begin(), body.end(),
                   [](char c) { return c == ' ' || c == '\t' || c == '\r'; }),
               body.end());

    InpOptions options;
    for (const auto &entry : Split(body, '\n')) {
        if (entry.empty()) { continue; }

        const auto equal_pos = entry.find('=');
        if (equal_pos == std::string::npos) {
            throw std::runtime_error("ERROR: bad option in inp file: " + entry);
        }
        options.items[InpOptions::Lower(entry.substr(0, equal_pos))] =
            Split(entry.substr(equal_pos + 1), ';');
    }
    return options;
}

struct AtomRegionSelection {
    std::vector<int> solute_to_full;
    std::vector<std::pair<int, int>> solute_regions;
};

inline auto ParseAtomRegions(const InpOptions &inp, int full_atoms,
                             int solute_atoms) -> AtomRegionSelection {
    const int region_count = inp.GetInt("regions", 0);
    if (region_count <= 0) {
        throw std::runtime_error("ERROR: regions must be a positive integer");
    }

    AtomRegionSelection selection;
    std::set<int> selected;
    for (int region = 1; region <= region_count; ++region) {
        const std::string key = "region" + std::to_string(region);
        const auto &bounds = inp.Get(key);
        if (bounds.size() != 2) {
            throw std::runtime_error("ERROR: " + key +
                                     " must contain begin;end atom indices");
        }

        std::size_t begin_size = 0;
        std::size_t end_size = 0;
        int begin = 0;
        int end = 0;
        try {
            begin = std::stoi(bounds[0], &begin_size);
            end = std::stoi(bounds[1], &end_size);
        } catch (const std::exception &) {
            throw std::runtime_error("ERROR: invalid atom indices in " + key);
        }

        if (begin_size != bounds[0].size() || end_size != bounds[1].size() ||
            begin < 1 || end < begin || end > full_atoms) {
            throw std::runtime_error(
                "ERROR: " + key + " must be a 1-based inclusive range within " +
                std::to_string(full_atoms) + " atoms");
        }

        const int region_begin =
            selection.solute_to_full.empty()
                ? 0
                : static_cast<int>(selection.solute_to_full.size());
        for (int atom = begin - 1; atom < end; ++atom) {
            if (!selected.insert(atom).second) {
                throw std::runtime_error(
                    "ERROR: duplicate full atom in regions: " +
                    std::to_string(atom + 1));
            }
            selection.solute_to_full.push_back(atom);
        }
        selection.solute_regions.emplace_back(
            region_begin,
            static_cast<int>(selection.solute_to_full.size()) - 1);
    }

    if (static_cast<int>(selection.solute_to_full.size()) != solute_atoms) {
        throw std::runtime_error(
            "ERROR: regions select " +
            std::to_string(selection.solute_to_full.size()) +
            " atoms, but solute System has " + std::to_string(solute_atoms));
    }
    return selection;
}
